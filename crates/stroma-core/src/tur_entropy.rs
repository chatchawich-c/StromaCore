// SPDX-License-Identifier: MIT OR Apache-2.0
//! Finite-Time Thermodynamic Uncertainty Relation (TUR) `2 * mu^2 / V` &
//! `O(M)` Hoeffding–McDiarmid Entropy Production Lower Bound `Sigma_LB(alpha)` (Paper 107).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

use core_ops::CoreOpsError;

/// Finite-time Thermodynamic Uncertainty Relation (TUR): `Sigma >= 2 * mu_J^2 / Var(J)`.
#[inline]
pub fn tur_entropy_lower_bound(mean_current: f64, variance_current: f64) -> f64 {
    if variance_current <= 1e-15 || !mean_current.is_finite() || !variance_current.is_finite() {
        return 0.0;
    }
    (2.0 * mean_current * mean_current) / variance_current
}

/// Empirical `O(M)` finite-sample Hoeffding–McDiarmid `(1 - alpha)`-certified lower bound `Sigma_LB(alpha)`
/// on entropy production across `M` bounded trajectories `currents[i] in [a, a + range_bound]`:
/// lowers `|mu|` by `eps_mu = range * sqrt(ln(2 / alpha) / (2 M))` and pads variance by
/// Hoeffding-U-statistic variance slack `eps_var = range^2 * sqrt(ln(2 / alpha) / (2 M))` (`Zero-Heap`).
/// Returns `(point_tur, certified_sigma_lb_alpha)`.
pub fn sigma_lb_hoeffding_mcdiarmid(
    currents: &[f64],
    range_bound: f64,
    alpha: f64,
) -> Result<(f64, f64), CoreOpsError> {
    let m = currents.len();
    if m < 2 || range_bound <= 0.0 || alpha <= 0.0 || alpha >= 1.0 {
        return Err(CoreOpsError::InvalidConfig);
    }
    let mf = m as f64;
    let mut sum = 0.0;
    for &c in currents {
        if !c.is_finite() {
            return Err(CoreOpsError::NumericalInstability);
        }
        sum += c;
    }
    let mean = sum / mf;
    let mut sq = 0.0;
    for &c in currents {
        let d = c - mean;
        sq += d * d;
    }
    let var = (sq / (mf - 1.0)).max(1e-15);
    let point_tur = tur_entropy_lower_bound(mean, var);

    // Allocate confidence budget alpha/2 for mean concentration and alpha/2 for variance upper concentration
    let half_alpha = (0.5 * alpha).clamp(1e-15, 0.5);
    let rad = libm::sqrt(libm::log(2.0 / half_alpha) / (2.0 * mf));
    let eps_mu = range_bound * rad;
    let eps_var = range_bound * range_bound * rad;

    let abs_mu_lb = (libm::fabs(mean) - eps_mu).max(0.0);
    let var_ub = var + eps_var;
    let sigma_lb = tur_entropy_lower_bound(abs_mu_lb, var_ub);
    Ok((point_tur, sigma_lb))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn test_tur_and_hoeffding_mcdiarmid_sigma_lb_monotone_in_m() {
        assert!(libm::fabs(tur_entropy_lower_bound(3.0, 2.0) - 9.0) < 1e-12);
        assert_eq!(tur_entropy_lower_bound(3.0, 0.0), 0.0);

        let mut seed = 42u64;
        const M: usize = 256;
        let mut traj = [0.0f64; M];
        for slot in &mut traj {
            // Biased thermodynamic current in [1.0, 3.0], range = 2.0, true mean ~ 2.0, var ~ 0.333
            *slot = 1.0 + 2.0 * lcg_next(&mut seed);
        }

        let (tur_small, lb_small) = sigma_lb_hoeffding_mcdiarmid(&traj[..32], 2.0, 0.05).unwrap();
        let (tur_full, lb_full) = sigma_lb_hoeffding_mcdiarmid(&traj, 2.0, 0.05).unwrap();

        assert!(lb_small <= tur_small);
        assert!(lb_full <= tur_full && lb_full > 0.0);
        // Tighter alpha (0.001 vs 0.05) must produce strictly more conservative lower bound
        let (_, lb_strict) = sigma_lb_hoeffding_mcdiarmid(&traj, 2.0, 0.001).unwrap();
        assert!(lb_strict < lb_full);
        // True biased Langevin entropy production is ~24.0 > point TUR (~24) >= lb_full
        assert!(lb_full > lb_small);
    }
}
