#[derive(Clone, Copy, Debug, Default)]
pub struct ObliqueSplit {
    pub features: [u16; 4],
    pub weights: [f32; 4],
    pub nnz: u8,
    pub threshold: f32,
}

impl ObliqueSplit {
    #[inline]
    pub fn eval(&self, z: &[f32]) -> bool {
        let mut dot = 0.0f32;
        for k in 0..(self.nnz as usize).min(4) {
            let idx = self.features[k] as usize;
            if idx < z.len() {
                dot += self.weights[k] * z[idx];
            }
        }
        dot <= self.threshold
    }
}

pub struct ObliqueTreeView<'a> {
    pub splits: &'a [ObliqueSplit],
    pub leaf_values: &'a [f32],
}

impl<'a> ObliqueTreeView<'a> {
    #[inline]
    pub fn leaf_index(&self, z: &[f32]) -> usize {
        let mut idx = 0usize;
        for (d, sp) in self.splits.iter().enumerate() {
            idx |= (sp.eval(z) as usize) << d;
        }
        idx
    }

    #[inline]
    pub fn predict_row(&self, z: &[f32]) -> f32 {
        let idx = self.leaf_index(z);
        self.leaf_values.get(idx).copied().unwrap_or(0.0)
    }
}

#[cfg(feature = "std")]
extern crate std;
#[cfg(feature = "std")]
use std::{vec, vec::Vec};

#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct ObliqueObliviousTree {
    pub splits: Vec<ObliqueSplit>,
    pub leaf_values: Vec<f32>,
}

#[cfg(feature = "std")]
impl ObliqueObliviousTree {
    pub fn fit_binned(
        x: &[Vec<f32>],
        g: &[f32],
        h: &[f32],
        depth: usize,
        max_nnz: usize,
        lambda: f32,
    ) -> Self {
        let n = x.len();
        let p = if n == 0 { 0 } else { x[0].len() };
        let d_max = depth.min(8);
        let nnz = max_nnz.clamp(1, 4).min(p.max(1));
        let inv_std: Vec<f32> = (0..p)
            .map(|j| {
                let m = x.iter().map(|r| r[j]).sum::<f32>() / (n.max(1) as f32);
                let v = x.iter().map(|r| (r[j] - m) * (r[j] - m)).sum::<f32>() / (n.max(1) as f32);
                1.0 / libm::sqrtf(v + 1e-6)
            })
            .collect();
        let mut splits = Vec::with_capacity(d_max);
        let mut buckets = vec![0usize; n];
        for d in 0..d_max {
            let n_b = 1usize << d;
            let mut b_cnt = vec![0.0f32; n_b];
            let mut b_sum = vec![0.0f32; n_b * p];
            for i in 0..n {
                b_cnt[buckets[i]] += 1.0;
                for j in 0..p {
                    b_sum[buckets[i] * p + j] += x[i][j];
                }
            }
            let mut scored: Vec<(f32, usize)> = (0..p)
                .map(|j| {
                    let mut acc = vec![0.0f32; n_b];
                    for i in 0..n {
                        let b = buckets[i];
                        let mu = b_sum[b * p + j] / b_cnt[b].max(1.0);
                        acc[b] += -g[i] * (x[i][j] - mu);
                    }
                    (
                        acc.iter().map(|v| v.abs()).sum::<f32>() + 1e-4 * inv_std[j],
                        j,
                    )
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let top: Vec<usize> = scored.iter().take(p.min(6)).map(|s| s.1).collect();
            let mut cands: Vec<ObliqueSplit> = top
                .iter()
                .map(|&j| ObliqueSplit {
                    features: [j as u16, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    nnz: 1,
                    threshold: 0.0,
                })
                .collect();
            if nnz >= 2 && top.len() >= 2 {
                let mut ridge = ObliqueSplit {
                    nnz: nnz as u8,
                    ..Default::default()
                };
                for (k, &j) in top.iter().take(nnz).enumerate() {
                    let (mut num, mut den) = (0.0f32, lambda);
                    for i in 0..n {
                        let dx = x[i][j] - b_sum[buckets[i] * p + j] / b_cnt[buckets[i]].max(1.0);
                        num += -g[i] * dx;
                        den += h[i] * dx * dx;
                    }
                    ridge.features[k] = j as u16;
                    ridge.weights[k] = num / den.max(1e-6);
                }
                cands.push(ridge);
                for a in 0..top.len().min(4) {
                    for b in (a + 1)..top.len().min(4) {
                        for sgn in [1.0f32, -1.0f32] {
                            cands.push(ObliqueSplit {
                                features: [top[a] as u16, top[b] as u16, 0, 0],
                                weights: [inv_std[top[a]], sgn * inv_std[top[b]], 0.0, 0.0],
                                nnz: 2,
                                threshold: 0.0,
                            });
                        }
                    }
                }
            }
            let (mut best_gain, mut best_sp) = (f32::NEG_INFINITY, cands[0]);
            for mut sp in cands {
                let proj: Vec<f32> = (0..n)
                    .map(|i| {
                        (0..sp.nnz as usize)
                            .map(|k| sp.weights[k] * x[i][sp.features[k] as usize])
                            .sum()
                    })
                    .collect();
                let mut sp_sort = proj.clone();
                sp_sort.sort_by(|a, b| a.total_cmp(b));
                for q in 1..16 {
                    let thr = sp_sort[(n * q) / 16];
                    let (mut gl, mut hl, mut gr, mut hr) = (
                        vec![0.0; n_b],
                        vec![0.0; n_b],
                        vec![0.0; n_b],
                        vec![0.0; n_b],
                    );
                    for i in 0..n {
                        let b = buckets[i];
                        if proj[i] <= thr {
                            gl[b] += g[i];
                            hl[b] += h[i];
                        } else {
                            gr[b] += g[i];
                            hr[b] += h[i];
                        }
                    }
                    let gain: f32 = (0..n_b)
                        .map(|b| {
                            let (gt, ht) = (gl[b] + gr[b], hl[b] + hr[b]);
                            0.5 * ((gl[b] * gl[b]) / (hl[b] + lambda)
                                + (gr[b] * gr[b]) / (hr[b] + lambda)
                                - (gt * gt) / (ht + lambda))
                        })
                        .sum();
                    if gain > best_gain {
                        best_gain = gain;
                        sp.threshold = thr;
                        best_sp = sp;
                    }
                }
            }
            for i in 0..n {
                buckets[i] |= (best_sp.eval(&x[i]) as usize) << d;
            }
            splits.push(best_sp);
        }
        let n_leaves = 1usize << d_max;
        let (mut gl, mut hl) = (vec![0.0f32; n_leaves], vec![0.0f32; n_leaves]);
        for i in 0..n {
            gl[buckets[i]] += g[i];
            hl[buckets[i]] += h[i];
        }
        let leaf_values: Vec<f32> = (0..n_leaves).map(|l| -gl[l] / (hl[l] + lambda)).collect();
        Self {
            splits,
            leaf_values,
        }
    }

    pub fn as_view(&self) -> ObliqueTreeView<'_> {
        ObliqueTreeView {
            splits: &self.splits,
            leaf_values: &self.leaf_values,
        }
    }
}
