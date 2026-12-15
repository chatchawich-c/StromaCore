#![allow(clippy::needless_range_loop)]
//! Paper 89: Single-Pass Quantum Tunneling TMM & Double-Well Kramers Escape Bound (#![no_std], Zero-Heap).

use core::f64::consts::PI;

/// Complex helper `(re, im)` for zero-heap 1D Transfer-Matrix calculations.
#[inline]
fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn cdiv(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let d = (b.0 * b.0 + b.1 * b.1).max(1e-300);
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

#[inline]
fn cnorm2(a: (f64, f64)) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

/// Paper 89: Exact single-pass `O(N)` 1D Transfer-Matrix Method returning `(|R|^2, |T|^2)`
/// across piecewise-constant `potential[i]` slices of width `dx > 0`.
/// Preserves flux unitarity `|R|^2 + |T|^2 = 1.0 +/- 1e-12`.
pub fn barrier_transmission_exact(
    energy: f64,
    potential: &[f64],
    dx: f64,
    hbar_eff: f64,
) -> (f64, f64) {
    if potential.is_empty() || dx <= 0.0 || hbar_eff <= 0.0 || !energy.is_finite() {
        return (1.0, 0.0);
    }
    let v_left = potential[0].min(0.0);
    let v_right = potential[potential.len() - 1].min(0.0);
    if energy <= v_left || energy <= v_right {
        return (1.0, 0.0);
    }
    let kl = libm::sqrt(energy - v_left) / hbar_eff;
    let kr = libm::sqrt(energy - v_right) / hbar_eff;
    let h2 = hbar_eff * hbar_eff;

    // Accumulate M = [[m00, m01], [m10, m11]] mapping [psi_L, psi_L'] -> [psi_R, psi_R']
    let mut m00 = 1.0_f64;
    let mut m01 = 0.0_f64;
    let mut m10 = 0.0_f64;
    let mut m11 = 1.0_f64;

    for &v in potential {
        let kappa2 = (energy - v) / h2;
        let (p00, p01, p10, p11) = if kappa2 > 1e-12 {
            let k = libm::sqrt(kappa2);
            let c = libm::cos(k * dx);
            let s = libm::sin(k * dx);
            (c, s / k, -k * s, c)
        } else if kappa2 < -1e-12 {
            let q = libm::sqrt(-kappa2);
            let qx = (q * dx).min(30.0);
            let ch = libm::cosh(qx);
            let sh = libm::sinh(qx);
            (ch, sh / q, q * sh, ch)
        } else {
            (1.0, dx, 0.0, 1.0)
        };

        let n00 = p00 * m00 + p01 * m10;
        let n01 = p00 * m01 + p01 * m11;
        let n10 = p10 * m00 + p11 * m10;
        let n11 = p10 * m01 + p11 * m11;
        m00 = n00;
        m01 = n01;
        m10 = n10;
        m11 = n11;
    }

    // Solve [t, i*kr*t]^T = M [1 + r, i*kl*(1 - r)]^T
    // Let A = M*[1, i*kl]^T, B = M*[1, -i*kl]^T so A + r*B = [t, i*kr*t]^T
    // => (i*kr*A0 - A1) + r*(i*kr*B0 - B1) = 0
    let a0 = (m00, m01 * kl);
    let a1 = (m10, m11 * kl);
    let b0 = (m00, -m01 * kl);
    let b1 = (m10, -m11 * kl);

    let ikr = (0.0, kr);
    let lhs_a = {
        let p = cmul(ikr, a0);
        (p.0 - a1.0, p.1 - a1.1)
    };
    let lhs_b = {
        let p = cmul(ikr, b0);
        (p.0 - b1.0, p.1 - b1.1)
    };

    let r = cdiv((-lhs_a.0, -lhs_a.1), lhs_b);
    let rb0 = cmul(r, b0);
    let t = (a0.0 + rb0.0, a0.1 + rb0.1);

    let r_prob = cnorm2(r).clamp(0.0, 1.0);
    let t_prob = ((kr / kl) * cnorm2(t)).clamp(0.0, 1.0);
    (r_prob, t_prob)
}

/// Paper 89: Single-pass `O(N)` double-well Eyring-Kramers escape bound returning
/// `(lambda_1_upper, tau_esc_lower)` on potential profile `potential` sampled at `dx`.
pub fn double_well_escape_bound(potential: &[f64], dx: f64, diff_d: f64) -> (f64, f64) {
    let n = potential.len();
    if n < 5 || dx <= 0.0 || diff_d <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let mid = n / 2;

    // Single pass locating left-well minimum, central barrier peak, and right-well minimum
    let mut left_min = f64::INFINITY;
    let mut left_idx = 1usize;
    let mut right_min = f64::INFINITY;
    let mut right_idx = mid.max(1);
    let mut peak = f64::NEG_INFINITY;
    let mut peak_idx = mid;

    for i in 1..(n - 1) {
        let v = potential[i];
        if i <= mid && v < left_min {
            left_min = v;
            left_idx = i;
        }
        if i >= mid && v < right_min {
            right_min = v;
            right_idx = i;
        }
        if v > peak {
            peak = v;
            peak_idx = i;
        }
    }

    let curv = |idx: usize| -> f64 {
        let vm = potential[idx - 1];
        let v0 = potential[idx];
        let vp = potential[idx + 1];
        libm::fabs((vp - 2.0 * v0 + vm) / (dx * dx)).max(1e-8)
    };

    let omega_well = libm::sqrt(curv(left_idx).min(curv(right_idx)));
    let omega_top = libm::sqrt(curv(peak_idx));
    let v_well = left_min.max(right_min);
    let delta_v = (peak - v_well).max(0.0);

    // Eyring-Kramers formula: lambda_1 <= (omega_well * omega_top / (2*pi)) * exp(-delta_v / diff_d)
    let lambda_1_upper =
        ((omega_well * omega_top) / (2.0 * PI) * libm::exp(-delta_v / diff_d)).max(1e-30);
    let tau_esc_lower = 1.0 / lambda_1_upper;
    (lambda_1_upper, tau_esc_lower)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tmm_unitarity_and_double_well_kramers_bound() {
        // Rectangular tunneling barrier V = 4.0 above E = 1.5
        let mut pot = [0.0_f64; 40];
        for i in 12..28 {
            pot[i] = 4.0;
        }
        let (r2, t2) = barrier_transmission_exact(1.5, &pot, 0.05, 0.4);
        assert!(t2 > 0.0 && t2 < 1.0);
        assert!(
            (r2 + t2 - 1.0).abs() <= 1e-12,
            "unitarity violated: R^2+T^2 = {}",
            r2 + t2
        );

        // Symmetric double well V(x) = (x^2 - 1)^2
        let mut dw = [0.0_f64; 101];
        for i in 0..101 {
            let x = -1.5 + 3.0 * (i as f64) / 100.0;
            let u = x * x - 1.0;
            dw[i] = u * u;
        }
        let (lam_deep, tau_deep) = double_well_escape_bound(&dw, 0.03, 0.1);
        let (lam_shallow, tau_shallow) = double_well_escape_bound(&dw, 0.03, 0.5);
        assert!(lam_deep > 0.0 && tau_deep > tau_shallow);
        assert!(lam_shallow > lam_deep);
    }
}
