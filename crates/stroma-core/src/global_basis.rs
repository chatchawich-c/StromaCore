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
    #[inline]
    fn eval_feature_spline(&self, j: usize, zj: f64) -> f64 {
        let r_cnt = self.n_knots.saturating_sub(2);
        let k_off = j * self.n_knots;
        let a_off = j * r_cnt;
        let mut s = 0.0;
        for r in 0..r_cnt {
            let b = eval_ispline_basis(
                zj,
                self.knots[k_off + r],
                self.knots[k_off + r + 1],
                self.knots[k_off + r + 2],
            );
            s += self.alphas[a_off + r] * b;
        }
        s
    }

    pub fn predict_row(&self, z: &[f64]) -> f64 {
        let mut out = self.intercept;
        if self.n_knots < 2 {
            for (j, &zj) in z.iter().enumerate() {
                out += self.w_lin[j] * zj;
            }
            return out;
        }
        for (j, &zj) in z.iter().enumerate() {
            let k_off = j * self.n_knots;
            let k_lo = self.knots[k_off];
            let k_hi = self.knots[k_off + self.n_knots - 1];
            out += self.w_lin[j] * zj;
            if zj < k_lo {
                let k_next = self.knots[k_off + 1];
                let f_lo = self.eval_feature_spline(j, k_lo);
                let f_next = self.eval_feature_spline(j, k_next);
                let slope_lo = (f_next - f_lo) / (k_next - k_lo).max(1e-12);
                out += f_lo + slope_lo * (zj - k_lo);
            } else if zj > k_hi {
                let k_prev = self.knots[k_off + self.n_knots - 2];
                let f_hi = self.eval_feature_spline(j, k_hi);
                let f_prev = self.eval_feature_spline(j, k_prev);
                let slope_hi = (f_hi - f_prev) / (k_hi - k_prev).max(1e-12);
                out += f_hi + slope_hi * (zj - k_hi);
            } else {
                out += self.eval_feature_spline(j, zj);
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
        let mut x_mean = vec![0.0; p];
        let h_sum: f64 = h.iter().sum::<f64>().max(1e-9);
        for j in 0..p {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            let mut wsum = 0.0;
            for (i, row) in x.iter().enumerate() {
                lo = lo.min(row[j]);
                hi = hi.max(row[j]);
                wsum += h[i] * row[j];
            }
            x_mean[j] = wsum / h_sum;
            if (hi - lo).abs() < 1e-12 {
                hi = lo + 1.0;
            }
            for k in 0..nk {
                knots[j * nk + k] = lo + (hi - lo) * (k as f64 / (nk - 1) as f64);
            }
        }
        let mut intercept = 0.0;
        let mut w_lin = vec![0.0; p];
        let mut alphas = vec![0.0; p * rc];
        let mut res_g = g.to_vec();
        let lin_reg = (lambda * 1e-4).max(1e-9);

        for _pass in 0..4 {
            let d_int = -res_g.iter().sum::<f64>() / h_sum;
            intercept += d_int;
            for (rg, &hi) in res_g.iter_mut().zip(h.iter()) {
                *rg += hi * d_int;
            }
            for j in 0..p {
                let m = monotone.get(j).copied().unwrap_or(0);
                let xm = x_mean[j];
                let (mut num, mut den) = (lin_reg * w_lin[j], lin_reg);
                for i in 0..n {
                    let dx = x[i][j] - xm;
                    num += res_g[i] * dx;
                    den += h[i] * dx * dx;
                }
                let mut new_w = w_lin[j] - num / den.max(1e-9);
                if m > 0 {
                    new_w = new_w.max(0.0);
                } else if m < 0 {
                    new_w = new_w.min(0.0);
                }
                let dw = new_w - w_lin[j];
                w_lin[j] = new_w;
                intercept -= dw * xm;
                for i in 0..n {
                    res_g[i] += h[i] * dw * (x[i][j] - xm);
                }
                for r in 0..rc {
                    let idx = j * rc + r;
                    let (mut bn, mut bd) = (lambda * alphas[idx], lambda);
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
                    let mut new_a = alphas[idx] - bn / bd.max(1e-9);
                    if m > 0 {
                        new_a = new_a.max(0.0);
                    } else if m < 0 {
                        new_a = new_a.min(0.0);
                    }
                    let da = new_a - alphas[idx];
                    alphas[idx] = new_a;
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
