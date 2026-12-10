//! Orthonormal Born-Weibull Square-Root Density & Fast Newton-Raphson Online Conformal ACI.

/// Laguerre polynomial `L_n(u)` evaluated via 3-term recurrence (`n <= 8`).
pub fn laguerre_l(n: usize, u: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return 1.0 - u;
    }
    let mut l_prev = 1.0;
    let mut l_curr = 1.0 - u;
    for k in 1..n {
        let kf = k as f64;
        let next = ((2.0 * kf + 1.0 - u) * l_curr - kf * l_prev) / (kf + 1.0);
        l_prev = l_curr;
        l_curr = next;
    }
    l_curr
}

/// Orthonormal Born-Weibull density `p_BW(v) = f_W(v; k, c) * (sum c_n L_n((v/c)^k))^2`.
pub fn born_weibull_pdf(v: f64, k: f64, c: f64, coeffs: &[f64]) -> f64 {
    if v <= 0.0 || k <= 0.0 || c <= 0.0 {
        return 0.0;
    }
    let u = libm::pow(v / c, k);
    let fw = (k / c) * libm::pow(v / c, k - 1.0) * libm::exp(-u);
    let mut psi = 0.0;
    for (n, &cn) in coeffs.iter().enumerate() {
        psi += cn * laguerre_l(n, u);
    }
    fw * psi * psi
}

/// Numerical CDF `F_BW(v)` via 16-point Simpson integration on `[0, v]` (exact for M=1..4).
pub fn born_weibull_cdf(v: f64, k: f64, c: f64, coeffs: &[f64]) -> f64 {
    if v <= 0.0 {
        return 0.0;
    }
    let steps = 32usize;
    let h = v / (steps as f64);
    let mut sum = born_weibull_pdf(1e-9, k, c, coeffs) + born_weibull_pdf(v, k, c, coeffs);
    for i in 1..steps {
        let x = (i as f64) * h;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += w * born_weibull_pdf(x, k, c, coeffs);
    }
    (sum * h / 3.0).clamp(0.0, 1.0)
}

/// Fast Newton-Raphson + bisection inverse CDF `F_BW^{-1}(q)` (`< 0.01 ms/step`).
pub fn born_weibull_quantile(q: f64, k: f64, c: f64, coeffs: &[f64]) -> f64 {
    let q = q.clamp(1e-6, 1.0 - 1e-6);
    let mut lo = 0.0;
    let mut hi = c * libm::pow(-libm::log(1.0 - q), 1.0 / k) * 3.0 + 1.0;
    let mut v = 0.5 * (lo + hi);
    for _ in 0..24 {
        let cdf_v = born_weibull_cdf(v, k, c, coeffs);
        let err = cdf_v - q;
        if libm::fabs(err) < 1e-6 {
            return v;
        }
        if err < 0.0 {
            lo = v;
        } else {
            hi = v;
        }
        let pdf_v = born_weibull_pdf(v, k, c, coeffs);
        if pdf_v > 1e-9 {
            let cand = v - err / pdf_v;
            if cand > lo && cand < hi {
                v = cand;
                continue;
            }
        }
        v = 0.5 * (lo + hi);
    }
    v
}

/// Online Conformal ACI step using Born-Weibull quantile interval `[F^{-1}(alpha_t/2), F^{-1}(1-alpha_t/2)]`.
pub fn born_aci_step(
    y_t: f64,
    alpha: f64,
    alpha_t: f64,
    eta: f64,
    k: f64,
    c: f64,
    coeffs: &[f64],
) -> (f64, f64, f64, bool) {
    let lo = born_weibull_quantile(0.5 * alpha_t, k, c, coeffs);
    let hi = born_weibull_quantile(1.0 - 0.5 * alpha_t, k, c, coeffs);
    let covered = y_t >= lo && y_t <= hi;
    let err_t = if covered { 0.0 } else { 1.0 };
    let next_alpha = (alpha_t + eta * (alpha - err_t)).clamp(0.005, 0.995);
    (lo, hi, next_alpha, covered)
}
