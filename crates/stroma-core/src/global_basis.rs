#[inline]
pub fn eval_ispline_basis(z: f64, a: f64, b: f64, c: f64) -> f64 {
    if z <= a || c <= a {
        return 0.0;
    }
    if z >= c {
        return 1.0;
    }
    if z <= b {
        if b <= a {
            0.0
        } else {
            ((z - a) * (z - a)) / ((c - a) * (b - a))
        }
    } else if c <= b {
        1.0
    } else {
        1.0 - ((c - z) * (c - z)) / ((c - a) * (c - b))
    }
}

pub struct GlobalBasisView<'a> {
    pub intercept: f64,
    pub w_lin: &'a [f64],
    pub knots: &'a [f64],
    pub alphas: &'a [f64],
    pub n_knots: usize,
}

impl<'a> GlobalBasisView<'a> {
    pub fn predict_row(&self, z: &[f64]) -> f64 {
        let mut out = self.intercept;
        let r_cnt = self.n_knots.saturating_sub(2);
        for (j, &zj) in z.iter().enumerate() {
            out += self.w_lin[j] * zj;
            let k_off = j * self.n_knots;
            let a_off = j * r_cnt;
            for r in 0..r_cnt {
                let b = eval_ispline_basis(
                    zj,
                    self.knots[k_off + r],
                    self.knots[k_off + r + 1],
                    self.knots[k_off + r + 2],
                );
                out += self.alphas[a_off + r] * b;
            }
        }
        out
    }
}

#[cfg(feature = "std")]
extern crate std;
#[cfg(feature = "std")]
use std::{vec, vec::Vec};

#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct GlobalSplineBasis {
    pub intercept: f64,
    pub w_lin: Vec<f64>,
    pub knots: Vec<f64>,
    pub alphas: Vec<f64>,
    pub n_knots: usize,
}

#[cfg(feature = "std")]
impl GlobalSplineBasis {
    pub fn fit_newton(
        x: &[Vec<f64>],
        g: &[f64],
        h: &[f64],
        monotone: &[i8],
        n_knots: usize,
        lambda: f64,
    ) -> Self {
        let n = x.len();
        let p = if n == 0 { 0 } else { x[0].len() };
        let nk = n_knots.max(4);
        let rc = nk - 2;
        let mut knots = vec![0.0; p * nk];
        for j in 0..p {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for row in x {
                lo = lo.min(row[j]);
                hi = hi.max(row[j]);
            }
            if (hi - lo).abs() < 1e-12 {
                hi = lo + 1.0;
            }
            for k in 0..nk {
                knots[j * nk + k] = lo + (hi - lo) * (k as f64 / (nk - 1) as f64);
            }
        }
        let mut w_lin = vec![0.0; p];
        let mut alphas = vec![0.0; p * rc];
        let mut res_g = g.to_vec();
        let h_sum: f64 = h.iter().sum::<f64>().max(1e-9);
        let intercept = -res_g.iter().sum::<f64>() / h_sum;
        for (rg, &hi) in res_g.iter_mut().zip(h.iter()) {
            *rg += hi * intercept;
        }
        for j in 0..p {
            let m = monotone.get(j).copied().unwrap_or(0);
            let (mut num, mut den) = (0.0, lambda);
            for i in 0..n {
                num += res_g[i] * x[i][j];
                den += h[i] * x[i][j] * x[i][j];
            }
            let mut dw = -num / den.max(1e-9);
            if m > 0 {
                dw = dw.max(0.0);
            } else if m < 0 {
                dw = dw.min(0.0);
            }
            w_lin[j] = dw;
            for i in 0..n {
                res_g[i] += h[i] * dw * x[i][j];
            }
            for r in 0..rc {
                let (mut bn, mut bd) = (0.0, lambda);
                for i in 0..n {
                    let bv = eval_ispline_basis(
                        x[i][j],
                        knots[j * nk + r],
                        knots[j * nk + r + 1],
                        knots[j * nk + r + 2],
                    );
                    bn += res_g[i] * bv;
                    bd += h[i] * bv * bv;
                }
                let mut da = -bn / bd.max(1e-9);
                if m > 0 {
                    da = da.max(0.0);
                } else if m < 0 {
                    da = da.min(0.0);
                }
                alphas[j * rc + r] = da;
                for i in 0..n {
                    let bv = eval_ispline_basis(
                        x[i][j],
                        knots[j * nk + r],
                        knots[j * nk + r + 1],
                        knots[j * nk + r + 2],
                    );
                    res_g[i] += h[i] * da * bv;
                }
            }
        }
        Self {
            intercept,
            w_lin,
            knots,
            alphas,
            n_knots: nk,
        }
    }

    pub fn as_view(&self) -> GlobalBasisView<'_> {
        GlobalBasisView {
            intercept: self.intercept,
            w_lin: &self.w_lin,
            knots: &self.knots,
            alphas: &self.alphas,
            n_knots: self.n_knots,
        }
    }
}
