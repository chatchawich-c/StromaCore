// SPDX-License-Identifier: MIT OR Apache-2.0
//! Curved Arrhenius Kinetics: Bell Tunneling + VFT Crossover,
//! Euler-Product Sub-Critical Enclosure (Thm 100.2), and Bisection `T_inf` Solver (Paper 100).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

use core_ops::CoreOpsError;

/// Bell quantum-tunneling + Vogel-Fulcher-Tammann (VFT) curved kinetic rate:
/// effective temperature `T_eff = sqrt(T^2 + t_tun^2)` shifts crossover via VFT floor `t_inf`:
/// `k(T) = a_pref * exp(-b_vft / (sqrt(T^2 + t_tun^2) - t_inf))` for `T_eff > t_inf`.
#[inline]
pub fn bell_tunneling_vft_rate(temp: f64, t_tun: f64, b_vft: f64, t_inf: f64, a_pref: f64) -> f64 {
    if b_vft < 0.0 || a_pref < 0.0 || !temp.is_finite() {
        return 0.0;
    }
    let t_eff = libm::sqrt(temp.max(0.0) * temp.max(0.0) + t_tun * t_tun);
    let dt = t_eff - t_inf;
    if dt <= 1e-12 {
        0.0
    } else {
        a_pref * libm::exp(-b_vft / dt)
    }
}

/// Theorem 100.2: Two-sided Euler-product multiplicative enclosure `(lower, exact, upper)`
/// on `M`-step thermal evolution `P = prod_{i=0}^{M-1} (1 + dt * k(T_i))` or `exp(sum dt * k(T_i))`
/// comparing exact product against lower `exp(sum ln(1 + dt*k))` / upper `exp(sum dt*k)` bounds.
/// Using `1 + x <= exp(x)` (`x >= 0`) and `ln(1 + x) >= x - 0.5 x^2`, yields strict certified enclosure.
pub fn euler_product_enclosure(rates: &[f64], dt: f64) -> Result<(f64, f64, f64), CoreOpsError> {
    if rates.is_empty() || dt < 0.0 || !dt.is_finite() {
        return Err(CoreOpsError::InvalidConfig);
    }
    let mut prod_exact = 1.0f64;
    let mut sum_x = 0.0f64;
    let mut sum_x_sq = 0.0f64;
    for &r in rates {
        if r < 0.0 || !r.is_finite() {
            return Err(CoreOpsError::NumericalInstability);
        }
        let x = dt * r;
        prod_exact *= 1.0 + x;
        sum_x += x;
        sum_x_sq += x * x;
    }
    let lower = libm::exp(sum_x - 0.5 * sum_x_sq);
    let upper = libm::exp(sum_x);
    Ok((lower, prod_exact, upper))
}

/// Pure `#![no_std]` monotone bisection locating the effective crossover/VFT singularity temperature `T_inf`
/// where `bell_tunneling_vft_rate(T, t_tun, b_vft, t_inf_guess, a_pref) == target_rate`
/// (solving for transition temperature `T` in `[t_lo, t_hi]`, or solving for VFT divergence parameter `t_inf`).
#[allow(clippy::too_many_arguments)]
pub fn bisect_t_inf_for_rate(
    temp_obs: f64,
    target_rate: f64,
    t_tun: f64,
    b_vft: f64,
    a_pref: f64,
    t_inf_lo: f64,
    t_inf_hi: f64,
    tol: f64,
) -> Result<f64, CoreOpsError> {
    if target_rate <= 0.0 || a_pref <= target_rate || t_inf_hi <= t_inf_lo {
        return Err(CoreOpsError::InvalidConfig);
    }
    let f_lo = bell_tunneling_vft_rate(temp_obs, t_tun, b_vft, t_inf_lo, a_pref) - target_rate;
    let f_hi = bell_tunneling_vft_rate(temp_obs, t_tun, b_vft, t_inf_hi, a_pref) - target_rate;
    if f_lo * f_hi > 0.0 {
        return Err(CoreOpsError::NonConvergence);
    }
    // Note rate strictly decreases as t_inf increases
    let mut lo = t_inf_lo;
    let mut hi = t_inf_hi;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if hi - lo <= tol {
            return Ok(mid);
        }
        let val = bell_tunneling_vft_rate(temp_obs, t_tun, b_vft, mid, a_pref) - target_rate;
        if val >= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thm100_bell_vft_euler_product_enclosure_and_bisection() {
        // 1) Bell tunneling gives non-zero Arrhenius floor as classical T -> 0+
        let r_cold = bell_tunneling_vft_rate(10.0, 120.0, 600.0, 50.0, 1e3);
        let r_hot = bell_tunneling_vft_rate(250.0, 120.0, 600.0, 50.0, 1e3);
        assert!(r_cold > 0.0 && r_hot > r_cold);

        // 2) Thm 100.2 Euler product two-sided enclosure
        let rates = [0.04, 0.08, 0.12, 0.05, 0.15, 0.02, 0.09, 0.07];
        let (lo, exact, hi) = euler_product_enclosure(&rates, 0.25).unwrap();
        assert!(
            lo <= exact + 1e-12 && exact <= hi + 1e-12,
            "Euler product enclosure failed: lo={lo}, exact={exact}, hi={hi}"
        );

        // 3) Exact bisection recovery of t_inf to < 1e-10
        let t_inf_true = 175.4321;
        let obs_rate = bell_tunneling_vft_rate(300.0, 40.0, 900.0, t_inf_true, 1e4);
        let recovered =
            bisect_t_inf_for_rate(300.0, obs_rate, 40.0, 900.0, 1e4, 50.0, 295.0, 1e-12).unwrap();
        assert!(
            libm::fabs(recovered - t_inf_true) < 1e-10,
            "Bisection T_inf failed: {recovered} vs {t_inf_true}"
        );
    }
}
