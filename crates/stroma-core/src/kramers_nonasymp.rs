// SPDX-License-Identifier: MIT OR Apache-2.0
//! Non-Asymptotic Kramers Escape Bounds:
//! Harmonic Barrier Resistance `R_bar` Upper Bound (Thm 98.1) & `O(N)` Muckenhoupt-Hardy
//! `(B_+, B_-)` Lower Bound (Thm 98.2) compared with Tridiagonal Eigensolver (Paper 98).
//! Pure `#![no_std]` Zero-Heap arithmetic reusing `core_nonparam::tridiag_ops` and `fp_spectral_gap`.

use core_nonparam::tridiag_ops::tridiag_kth_eigenvalue;
use core_ops::CoreOpsError;

use crate::fp_spectral_gap::log_partition_from_potential;

/// Two-sided non-asymptotic Kramers spectral-gap bounds & harmonic barrier diagnostics.
#[derive(Clone, Copy, Debug)]
pub struct KramersNonAsympBounds {
    pub r_bar_harmonic: f64,
    pub muckenhoupt_b_plus: f64,
    pub muckenhoupt_b_minus: f64,
    pub gap_lower_hardy: f64,
    pub gap_upper_harmonic: f64,
    pub median_idx: usize,
}

/// Compute non-asymptotic two-sided spectral gap bounds `(gap_lower_hardy <= lambda_1 <= gap_upper_harmonic)`
/// in `O(N)` Zero-Heap on 1D potential grid `pot_grid` (`n <= 128`, spacing `dy`, diffusivity `diff_d > 0`),
/// where invariant stationary probability is `pi_i ~ exp(-pot_grid[i]) * dy`.
pub fn kramers_nonasymp_bounds(
    pot_grid: &[f64],
    dy: f64,
    diff_d: f64,
    scratch_pi: &mut [f64],
) -> Result<KramersNonAsympBounds, CoreOpsError> {
    let n = pot_grid.len();
    if n < 4 || dy <= 0.0 || diff_d <= 0.0 {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch_pi.len() < n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let ln_z = log_partition_from_potential(pot_grid, dy);
    let mut sum_p = 0.0;
    for i in 0..n {
        let p = libm::exp(-pot_grid[i] - ln_z) * dy;
        scratch_pi[i] = p.max(1e-300);
        sum_p += scratch_pi[i];
    }
    for p in &mut scratch_pi[..n] {
        *p /= sum_p;
    }

    // Locate equilibrium median index m where cumulative mass crosses 0.5
    let mut cum = 0.0;
    let mut median_idx = n / 2;
    for (i, &p) in scratch_pi[..n].iter().enumerate() {
        cum += p;
        if cum >= 0.5 {
            median_idx = i.clamp(1, n - 2);
            break;
        }
    }

    // Symmetrized edge conductance c_i = (diff_d / dy^2) * sqrt(pi_i * pi_{i+1})
    let edge_coeff = diff_d / (dy * dy);

    // Thm 98.2 O(N) Muckenhoupt-Hardy constants B_+, B_- around median_idx
    let mut b_plus = 0.0f64;
    let mut r_acc = 0.0f64;
    let mut mass_tail: f64 = scratch_pi[(median_idx + 1)..n].iter().sum();
    for k in (median_idx + 1)..n {
        let c_prev = edge_coeff * libm::sqrt(scratch_pi[k - 1] * scratch_pi[k]);
        r_acc += 1.0 / c_prev.max(1e-300);
        let prod = r_acc * mass_tail;
        if prod > b_plus {
            b_plus = prod;
        }
        mass_tail = (mass_tail - scratch_pi[k]).max(0.0);
    }

    let mut b_minus = 0.0f64;
    let mut r_acc_l = 0.0f64;
    let mut mass_head: f64 = scratch_pi[..median_idx].iter().sum();
    for k in (0..median_idx).rev() {
        let c_edge = edge_coeff * libm::sqrt(scratch_pi[k] * scratch_pi[k + 1]);
        r_acc_l += 1.0 / c_edge.max(1e-300);
        let prod = r_acc_l * mass_head;
        if prod > b_minus {
            b_minus = prod;
        }
        mass_head = (mass_head - scratch_pi[k]).max(0.0);
    }

    let b_max = b_plus.max(b_minus).max(1e-300);
    let gap_lower_hardy = 1.0 / (4.0 * b_max);

    // Thm 98.1 Harmonic barrier resistance R_bar = sum_{i=0}^{n-2} (1 / c_i) & Rayleigh upper bound
    // Optimal monotone test profile f_i = sum_{j=0}^{i-1} 1 / c_j satisfies exact Rayleigh identity
    // lambda_1 <= E(f, f) / Var_pi(f) with numerator = R_bar (since E(f, f) = sum c_i * (1/c_i)^2 = R_bar)
    let mut r_bar = 0.0f64;
    let mut mean_f = 0.0f64;
    let mut f_cur = 0.0f64;
    // Pass 1: compute mean_f = E_pi[f] and R_bar simultaneously
    for i in 0..n {
        mean_f += scratch_pi[i] * f_cur;
        if i + 1 < n {
            let c_i = edge_coeff * libm::sqrt(scratch_pi[i] * scratch_pi[i + 1]);
            let dr = 1.0 / c_i.max(1e-300);
            r_bar += dr;
            f_cur += dr;
        }
    }
    // Pass 2: compute Var_pi(f) without allocating an extra array
    let mut var_f = 0.0f64;
    let mut f_walk = 0.0f64;
    for i in 0..n {
        let df = f_walk - mean_f;
        var_f += scratch_pi[i] * df * df;
        if i + 1 < n {
            let c_i = edge_coeff * libm::sqrt(scratch_pi[i] * scratch_pi[i + 1]);
            f_walk += 1.0 / c_i.max(1e-300);
        }
    }
    let gap_upper_harmonic = if var_f > 1e-300 {
        r_bar / var_f
    } else {
        f64::INFINITY
    };

    Ok(KramersNonAsympBounds {
        r_bar_harmonic: r_bar,
        muckenhoupt_b_plus: b_plus,
        muckenhoupt_b_minus: b_minus,
        gap_lower_hardy,
        gap_upper_harmonic,
        median_idx,
    })
}

/// Exact reversible tridiagonal Markov-chain spectral gap `lambda_1 = E_1 - E_0` (`E_0 == 0`)
/// for the same detailed-balance conductance chain `c_i = (diff_d / dy^2) * sqrt(pi_i * pi_{i+1})`
/// using `core_nonparam::tridiag_ops::tridiag_kth_eigenvalue` (`n <= 64`).
pub fn reversible_tridiag_gap(
    pot_grid: &[f64],
    dy: f64,
    diff_d: f64,
    scratch_pi: &mut [f64],
) -> Result<f64, CoreOpsError> {
    let n = pot_grid.len().min(64);
    if n < 4 || dy <= 0.0 || diff_d <= 0.0 {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch_pi.len() < n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let ln_z = log_partition_from_potential(&pot_grid[..n], dy);
    let mut sum_p = 0.0;
    for i in 0..n {
        let p = libm::exp(-pot_grid[i] - ln_z) * dy;
        scratch_pi[i] = p.max(1e-300);
        sum_p += scratch_pi[i];
    }
    for p in &mut scratch_pi[..n] {
        *p /= sum_p;
    }

    let edge_coeff = diff_d / (dy * dy);
    let mut diag = [0.0f64; 64];
    let mut off = [0.0f64; 63];
    for i in 0..(n - 1) {
        let c_i = edge_coeff * libm::sqrt(scratch_pi[i] * scratch_pi[i + 1]);
        diag[i] += c_i / scratch_pi[i];
        diag[i + 1] += c_i / scratch_pi[i + 1];
        off[i] = -c_i / libm::sqrt(scratch_pi[i] * scratch_pi[i + 1]);
    }
    let e0 = tridiag_kth_eigenvalue(&diag[..n], &off[..(n - 1)], 0, 1e-10);
    let e1 = tridiag_kth_eigenvalue(&diag[..n], &off[..(n - 1)], 1, 1e-10);
    Ok((e1 - e0).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp_spectral_gap::{drift_to_potential, fp_spectral_gap};

    #[test]
    fn test_thm98_kramers_sandwich_vs_tridiag_eigensolver() {
        // Bistable double-well V(y) = 0.5 * (y^2 - 1)^2 on [-2.0, 2.0], drift mu(y) = -V'(y) = -2 y (y^2 - 1)
        const N: usize = 49;
        let y_lo = -2.0;
        let y_hi = 2.0;
        let dy = (y_hi - y_lo) / ((N - 1) as f64);
        let mut mu_grid = [0.0f64; N];
        for (i, m) in mu_grid.iter_mut().enumerate() {
            let y = y_lo + (i as f64) * dy;
            *m = -2.0 * y * (y * y - 1.0);
        }

        let mut pot = [0.0f64; N];
        let mut pi_sc = [0.0f64; N];
        for diff_d in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0] {
            let written = drift_to_potential(&mu_grid, dy, diff_d, &mut pot);
            assert_eq!(written, N);
            let bounds = kramers_nonasymp_bounds(&pot, dy, diff_d, &mut pi_sc).unwrap();
            let exact_gap = reversible_tridiag_gap(&pot, dy, diff_d, &mut pi_sc).unwrap();
            let (witten_gap, _) = fp_spectral_gap(&mu_grid, dy, diff_d);

            assert!(bounds.r_bar_harmonic > 0.0);
            assert!(bounds.muckenhoupt_b_plus > 0.0 && bounds.muckenhoupt_b_minus > 0.0);
            // Universal Thm 98.1–98.2 Hardy-Harmonic sandwich on reversible chain gap
            assert!(
                bounds.gap_lower_hardy <= exact_gap + 1e-12
                    && exact_gap <= bounds.gap_upper_harmonic + 1e-12,
                "Sandwich violated at D={diff_d}: lo={}, gap={}, hi={}",
                bounds.gap_lower_hardy,
                exact_gap,
                bounds.gap_upper_harmonic
            );
            // Witten tridiagonal gap also tracked strictly within O(1) factor inside sandwich
            assert!(
                bounds.gap_lower_hardy <= witten_gap + 1e-12
                    && witten_gap <= bounds.gap_upper_harmonic * 1.15,
                "Witten gap outside sandwich at D={diff_d}: lo={}, witten={witten_gap}, hi={}",
                bounds.gap_lower_hardy,
                bounds.gap_upper_harmonic
            );
        }
    }
}
