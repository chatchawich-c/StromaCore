use crate::math_no_std::{crps_gaussian, nll_gaussian};

pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let s: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    libm::sqrt(s / y_true.len() as f64)
}

pub fn mae(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let s: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(&a, &b)| libm::fabs(a - b))
        .sum();
    s / y_true.len() as f64
}

pub fn mean_crps_gaussian(y_true: &[f64], mu: &[f64], sigma: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let s: f64 = y_true
        .iter()
        .zip(mu)
        .zip(sigma)
        .map(|((&y, &m), &sg)| crps_gaussian(m, sg, y))
        .sum();
    s / y_true.len() as f64
}

pub fn mean_nll_gaussian(y_true: &[f64], mu: &[f64], sigma: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let s: f64 = y_true
        .iter()
        .zip(mu)
        .zip(sigma)
        .map(|((&y, &m), &sg)| nll_gaussian(m, sg, y))
        .sum();
    s / y_true.len() as f64
}

pub fn empirical_coverage(y_true: &[f64], lower: &[f64], upper: &[f64]) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let hit = y_true
        .iter()
        .zip(lower)
        .zip(upper)
        .filter(|((&y, &lo), &hi)| y >= lo && y <= hi)
        .count();
    hit as f64 / y_true.len() as f64
}

pub fn winkler_score(y_true: &[f64], lower: &[f64], upper: &[f64], alpha: f64) -> f64 {
    if y_true.is_empty() {
        return 0.0;
    }
    let inv_a = 2.0 / alpha.max(1e-9);
    let s: f64 = y_true
        .iter()
        .zip(lower)
        .zip(upper)
        .map(|((&y, &lo), &hi)| {
            let w = hi - lo;
            if y < lo {
                w + inv_a * (lower_diff(lo, y))
            } else if y > hi {
                w + inv_a * (y - hi)
            } else {
                w
            }
        })
        .sum();
    s / y_true.len() as f64
}

#[inline]
fn lower_diff(lo: f64, y: f64) -> f64 {
    lo - y
}
