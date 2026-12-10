use extendr_api::prelude::*;
#[extendr]
fn r_crps_gaussian(mu: f64, sigma: f64, y: f64) -> f64 { stroma_core::math_no_std::crps_gaussian(mu, sigma, y) }
#[extendr]
fn r_born_weibull_pdf(v: f64, k: f64, c: f64, coeffs: Vec<f64>) -> f64 { stroma_core::born_weibull::born_weibull_pdf(v, k, c, &coeffs) }
#[extendr]
fn r_born_weibull_cdf(v: f64, k: f64, c: f64, coeffs: Vec<f64>) -> f64 { stroma_core::born_weibull::born_weibull_cdf(v, k, c, &coeffs) }
#[extendr]
fn r_born_weibull_quantile(q: f64, k: f64, c: f64, coeffs: Vec<f64>) -> f64 { stroma_core::born_weibull::born_weibull_quantile(q, k, c, &coeffs) }
#[extendr]
fn r_fp_spectral_gap(mu_grid: Vec<f64>, dy: f64, diff_d: f64) -> Vec<f64> {
    let (g, t) = stroma_core::fp_spectral_gap::fp_spectral_gap(&mu_grid, dy, diff_d);
    vec![g, t]
}
#[extendr]
fn r_fast_theil_sen(x: Vec<f64>, y: Vec<f64>) -> Vec<f64> {
    let (s, b) = stroma_core::fast_theil_sen(&x, &y);
    vec![s, b]
}
extendr_module! {
    mod stromacorer;
    fn r_crps_gaussian;
    fn r_born_weibull_pdf;
    fn r_born_weibull_cdf;
    fn r_born_weibull_quantile;
    fn r_fp_spectral_gap;
    fn r_fast_theil_sen;
}
