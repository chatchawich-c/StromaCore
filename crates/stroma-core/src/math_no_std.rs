use core::f64::consts::{FRAC_1_SQRT_2, PI};

#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    libm::exp(-0.5 * z * z) / libm::sqrt(2.0 * PI)
}

#[inline]
pub fn norm_cdf(z: f64) -> f64 {
    0.5 * (1.0 + libm::erf(z * FRAC_1_SQRT_2))
}

#[inline]
pub fn crps_gaussian(mu: f64, sigma: f64, y: f64) -> f64 {
    let s = if sigma < 1e-12 { 1e-12 } else { sigma };
    let z = (y - mu) / s;
    s * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - 1.0 / libm::sqrt(PI))
}

#[inline]
pub fn nll_gaussian(mu: f64, sigma: f64, y: f64) -> f64 {
    let s = if sigma < 1e-12 { 1e-12 } else { sigma };
    let z = (y - mu) / s;
    0.5 * libm::log(2.0 * PI) + libm::log(s) + 0.5 * z * z
}
