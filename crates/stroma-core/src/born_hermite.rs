#![allow(clippy::needless_range_loop)]
//! Paper 80b: Orthonormal Born-Hermite Wavefunction Density (#![no_std], Zero-Heap, const M).
//!
//! Evaluates normalized Hermite functions `phi_m(z)` via stable 3-term recurrence:
//! `phi_0(z) = pi^{-1/4} exp(-z^2 / 2)`,
//! `phi_{m+1}(z) = sqrt(2/(m+1)) z phi_m(z) - sqrt(m/(m+1)) phi_{m-1}(z)`.

use core::f64::consts::PI;

/// Born-Hermite wavefunction density `p_x(y) = (1/sigma) * |sum_{m=0}^{M-1} c_m phi_m((y-mu)/sigma)|^2`.
#[derive(Clone, Copy, Debug)]
pub struct BornHermiteDensity<const M: usize> {
    pub coeffs: [f64; M],
    pub mu: f64,
    pub sigma: f64,
}

impl<const M: usize> BornHermiteDensity<M> {
    /// Construct a normalized Born-Hermite density with `sum c_m^2 == 1.0`.
    pub fn new(mut coeffs: [f64; M], mu: f64, sigma: f64) -> Self {
        let mut norm2 = 0.0_f64;
        for &c in coeffs.iter() {
            norm2 += c * c;
        }
        if M > 0 {
            if norm2 <= 1e-30 || !norm2.is_finite() {
                coeffs = [0.0; M];
                coeffs[0] = 1.0;
            } else {
                let inv = 1.0 / libm::sqrt(norm2);
                for c in coeffs.iter_mut() {
                    *c *= inv;
                }
            }
        }
        Self {
            coeffs,
            mu,
            sigma: sigma.max(1e-12),
        }
    }

    /// Evaluate normalized Hermite functions `phi_0..phi_{M-1}` at `z` into stack array.
    #[inline]
    pub fn eval_basis(z: f64, phi_out: &mut [f64; M]) {
        if M == 0 {
            return;
        }
        let pi_m14 = 1.0 / libm::pow(PI, 0.25);
        let p0 = pi_m14 * libm::exp(-0.5 * z * z);
        phi_out[0] = p0;
        if M == 1 {
            return;
        }
        let p1 = libm::sqrt(2.0) * z * p0;
        phi_out[1] = p1;
        for m in 1..(M - 1) {
            let mf = m as f64;
            let a = libm::sqrt(2.0 / (mf + 1.0));
            let b = libm::sqrt(mf / (mf + 1.0));
            phi_out[m + 1] = a * z * phi_out[m] - b * phi_out[m - 1];
        }
    }

    /// Evaluate exact probability density `p_x(y) >= 0`.
    pub fn pdf(&self, y: f64) -> f64 {
        if M == 0 {
            return 0.0;
        }
        let z = (y - self.mu) / self.sigma;
        let mut phi = [0.0_f64; M];
        Self::eval_basis(z, &mut phi);
        let mut psi = 0.0_f64;
        for m in 0..M {
            psi += self.coeffs[m] * phi[m];
        }
        (psi * psi) / self.sigma
    }

    /// Compute exact dimensionless `(E[Z], E[Z^2], N_bar)` in `O(M)` via ladder operators.
    pub fn standardized_moments(&self) -> (f64, f64, f64) {
        let mut ez = 0.0_f64;
        let mut n_bar = 0.0_f64;
        for m in 0..M {
            n_bar += (m as f64) * self.coeffs[m] * self.coeffs[m];
            if m + 1 < M {
                ez += libm::sqrt(2.0 * ((m + 1) as f64)) * self.coeffs[m] * self.coeffs[m + 1];
            }
        }
        // E[Z^2] = sum_{k=0}^M (sqrt((k+1)/2) c_{k+1} + sqrt(k/2) c_{k-1})^2
        let mut ez2 = 0.0_f64;
        for k in 0..=M {
            let up = if k + 1 < M {
                libm::sqrt(0.5 * ((k + 1) as f64)) * self.coeffs[k + 1]
            } else {
                0.0
            };
            let dn = if k > 0 && k - 1 < M {
                libm::sqrt(0.5 * (k as f64)) * self.coeffs[k - 1]
            } else {
                0.0
            };
            let dk = up + dn;
            ez2 += dk * dk;
        }
        (ez, ez2, n_bar)
    }

    /// Analytical `(mean_y, var_y)` in `O(M)` without numerical quadrature.
    pub fn moments_om(&self) -> (f64, f64) {
        let (ez, ez2, _) = self.standardized_moments();
        let mean_y = self.mu + self.sigma * ez;
        let var_y = self.sigma * self.sigma * (ez2 - ez * ez).max(0.0);
        (mean_y, var_y)
    }

    /// Exact kinetic / gradient smoothness energy `R_smooth = integral (psi'(z))^2 dz` in `O(M)`.
    pub fn smoothness_energy(&self) -> f64 {
        let mut rs = 0.0_f64;
        for k in 0..=M {
            let up = if k + 1 < M {
                libm::sqrt(0.5 * ((k + 1) as f64)) * self.coeffs[k + 1]
            } else {
                0.0
            };
            let dn = if k > 0 && k - 1 < M {
                libm::sqrt(0.5 * (k as f64)) * self.coeffs[k - 1]
            } else {
                0.0
            };
            let gk = up - dn;
            rs += gk * gk;
        }
        rs
    }
}

impl<const M: usize> crate::born_weibull::BornDensity for BornHermiteDensity<M> {
    #[inline]
    fn pdf(&self, x: f64) -> f64 {
        BornHermiteDensity::pdf(self, x)
    }

    #[inline]
    fn cdf(&self, x: f64) -> f64 {
        let lo = self.mu - 10.0 * self.sigma;
        if x <= lo {
            return 0.0;
        }
        crate::born_weibull::simpson_integrate(|v| BornHermiteDensity::pdf(self, v), lo, x, 64)
            .clamp(0.0, 1.0)
    }

    #[inline]
    fn quantile(&self, q: f64) -> f64 {
        crate::born_weibull::quantile_newton_bisect(
            self,
            q,
            self.mu - 10.0 * self.sigma,
            self.mu + 10.0 * self.sigma,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn born_hermite_normalization_and_oscillator_identity() {
        let d = BornHermiteDensity::<6>::new([0.8, -0.45, 0.3, 0.2, -0.1, 0.08], 1.5, 2.2);

        // 1. Verify integral p_x(y) dy = 1 +/- 1e-12 via composite Simpson quadrature
        let a = d.mu - 12.0 * d.sigma;
        let b = d.mu + 12.0 * d.sigma;
        let steps = 4000usize;
        let h = (b - a) / (steps as f64);
        let mut integral = d.pdf(a) + d.pdf(b);
        for i in 1..steps {
            let y = a + (i as f64) * h;
            let w = if i % 2 == 0 { 2.0 } else { 4.0 };
            integral += w * d.pdf(y);
        }
        integral *= h / 3.0;
        assert!(
            (integral - 1.0).abs() <= 1e-12,
            "integral deviated from 1.0: {integral}"
        );

        // 2. Verify oscillator virial/energy identity: E[Z^2] + R_smooth == 2*N_bar + 1
        let (ez, ez2, n_bar) = d.standardized_moments();
        let r_smooth = d.smoothness_energy();
        assert!(
            (ez2 + r_smooth - (2.0 * n_bar + 1.0)).abs() <= 1e-12,
            "identity failed: ez2={ez2}, r_smooth={r_smooth}, rhs={}",
            2.0 * n_bar + 1.0
        );

        // Cross-check moments_om against numerical mean/variance
        let (mean_om, var_om) = d.moments_om();
        assert!((mean_om - (d.mu + d.sigma * ez)).abs() < 1e-12);
        let mut num_mean = 0.0_f64;
        let mut num_m2 = 0.0_f64;
        for i in 0..=steps {
            let y = a + (i as f64) * h;
            let w = if i == 0 || i == steps {
                1.0
            } else if i % 2 == 0 {
                2.0
            } else {
                4.0
            };
            let p = d.pdf(y) * w * h / 3.0;
            num_mean += y * p;
            num_m2 += y * y * p;
        }
        assert!((mean_om - num_mean).abs() < 1e-10);
        assert!((var_om - (num_m2 - num_mean * num_mean)).abs() < 1e-10);
    }
}
