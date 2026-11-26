use extendr_api::prelude::*;
#[extendr]
fn r_crps_gaussian(mu: f64, sigma: f64, y: f64) -> f64 { stroma_core::math_no_std::crps_gaussian(mu, sigma, y) }
extendr_module! { mod stromacorer; fn r_crps_gaussian; }
