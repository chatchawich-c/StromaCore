//! Fokker-Planck to Self-Adjoint Schrodinger Spectral Gap Early Warning (#![no_std]).

use core_nonparam::tridiag_ops::tridiag_kth_eigenvalue;

/// Compute Witten-factorized Schrodinger spectral gap `Delta_E = E_1 - E_0` on a 1D grid `<= 64` points.
/// Input `mu_grid` is the estimated drift `mu(y_i)` at uniform spacing `dy` with diffusion `diff_d > 0`.
/// Returns `(spectral_gap_delta_e, relaxation_time_tau)`.
pub fn fp_spectral_gap(mu_grid: &[f64], dy: f64, diff_d: f64) -> (f64, f64) {
    let n = mu_grid.len().min(64);
    if n < 4 || dy <= 0.0 || diff_d <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let inv_dy2 = diff_d / (dy * dy);
    let mut diag = [0.0f64; 64];
    let mut off = [0.0f64; 63];

    for i in 0..n {
        let mu_p = if i + 1 < n && i > 0 {
            (mu_grid[i + 1] - mu_grid[i - 1]) / (2.0 * dy)
        } else if i == 0 {
            (mu_grid[1] - mu_grid[0]) / dy
        } else {
            (mu_grid[n - 1] - mu_grid[n - 2]) / dy
        };
        let v_eff = (mu_grid[i] * mu_grid[i]) / (4.0 * diff_d) + 0.5 * mu_p;
        diag[i] = 2.0 * inv_dy2 + v_eff;
        if i + 1 < n {
            off[i] = -inv_dy2;
        }
    }

    let e0 = tridiag_kth_eigenvalue(&diag[..n], &off[..(n - 1)], 0, 1e-9);
    let e1 = tridiag_kth_eigenvalue(&diag[..n], &off[..(n - 1)], 1, 1e-9);
    let gap = (e1 - e0).max(1e-12);
    (gap, 1.0 / gap)
}
