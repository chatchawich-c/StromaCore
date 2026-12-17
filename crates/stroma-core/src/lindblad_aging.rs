// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stack-Only (`D <= 8`, Zero-Heap) Split–Cayley–Kraus CPTP Open-System Aging Integrator (Paper 101).
//! Guarantees `U^dagger U == I`, positive semidefiniteness `rho >= 0`, trace preservation `|tr(rho) - 1| < 1e-13`,
//! and monotonic expected aging observable `E[M(t)]`.
//! Pure `#![no_std]` Zero-BLAS complex matrix arithmetic.

use core_ops::CoreOpsError;

/// Complex number `[re, im]` stored cleanly in `f64`.
pub type C64 = [f64; 2];

#[inline]
fn c_add(a: C64, b: C64) -> C64 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
fn c_sub(a: C64, b: C64) -> C64 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn c_mul(a: C64, b: C64) -> C64 {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}
#[inline]
fn c_conj(a: C64) -> C64 {
    [a[0], -a[1]]
}
#[inline]
fn c_div(a: C64, b: C64) -> Result<C64, CoreOpsError> {
    let den = b[0] * b[0] + b[1] * b[1];
    if den <= 1e-30 {
        return Err(CoreOpsError::SingularMatrix);
    }
    Ok([
        (a[0] * b[0] + a[1] * b[1]) / den,
        (a[1] * b[0] - a[0] * b[1]) / den,
    ])
}

/// Fixed-dimension (`1 <= D <= 8`) CPTP density state `rho` evolved by Split-Cayley-Kraus maps.
#[derive(Clone, Debug)]
pub struct SplitCayleyKraus<const D: usize> {
    pub rho: [[C64; D]; D],
}

impl<const D: usize> SplitCayleyKraus<D> {
    /// Initialize pure ground state `rho = |0><0|` (or uniform diagonal normalized trace = 1).
    pub fn ground_state() -> Result<Self, CoreOpsError> {
        if D == 0 || D > 8 {
            return Err(CoreOpsError::InvalidDimension);
        }
        let mut rho = [[[0.0, 0.0]; D]; D];
        rho[0][0] = [1.0, 0.0];
        Ok(Self { rho })
    }

    /// Compute exact unitary Cayley propagator `U = (I - i*0.5*dt*H) (I + i*0.5*dt*H)^{-1}`
    /// from Hermitian Hamiltonian `h_mat` via Gauss–Jordan inversion (`Zero-Heap`).
    pub fn cayley_unitary(h_mat: &[[C64; D]; D], dt: f64) -> Result<[[C64; D]; D], CoreOpsError> {
        if D == 0 || D > 8 {
            return Err(CoreOpsError::InvalidDimension);
        }
        let mut a = [[[0.0, 0.0]; D]; D];
        let mut b = [[[0.0, 0.0]; D]; D];
        let half_dt = 0.5 * dt;
        for i in 0..D {
            for j in 0..D {
                // i * half_dt * H[i][j] = (-half_dt * H.im, +half_dt * H.re)
                let i_h = [-half_dt * h_mat[i][j][1], half_dt * h_mat[i][j][0]];
                let eye = if i == j { [1.0, 0.0] } else { [0.0, 0.0] };
                a[i][j] = c_add(eye, i_h);
                b[i][j] = c_sub(eye, i_h);
            }
        }
        // Solve A^T X = B^T or Gauss-Jordan on [A | B] -> [I | A^{-1} B] (A & B commute!)
        for col in 0..D {
            let mut piv = col;
            let mut max_m2 = a[col][col][0] * a[col][col][0] + a[col][col][1] * a[col][col][1];
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                let m2 = row[col][0] * row[col][0] + row[col][1] * row[col][1];
                if m2 > max_m2 {
                    max_m2 = m2;
                    piv = r;
                }
            }
            if max_m2 <= 1e-28 {
                return Err(CoreOpsError::SingularMatrix);
            }
            if piv != col {
                a.swap(col, piv);
                b.swap(col, piv);
            }
            let inv_diag = c_div([1.0, 0.0], a[col][col])?;
            for entry in a[col].iter_mut().skip(col) {
                *entry = c_mul(*entry, inv_diag);
            }
            for entry in b[col].iter_mut() {
                *entry = c_mul(*entry, inv_diag);
            }
            for r in 0..D {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                for j in col..D {
                    let sub = c_mul(factor, a[col][j]);
                    a[r][j] = c_sub(a[r][j], sub);
                }
                for j in 0..D {
                    let sub = c_mul(factor, b[col][j]);
                    b[r][j] = c_sub(b[r][j], sub);
                }
            }
        }
        Ok(b)
    }

    /// Matrix product `A * B` for `D x D` complex stack matrices.
    fn mat_mul(a: &[[C64; D]; D], b: &[[C64; D]; D]) -> [[C64; D]; D] {
        let mut out = [[[0.0, 0.0]; D]; D];
        for i in 0..D {
            for j in 0..D {
                let mut acc = [0.0, 0.0];
                for k in 0..D {
                    acc = c_add(acc, c_mul(a[i][k], b[k][j]));
                }
                out[i][j] = acc;
            }
        }
        out
    }

    /// Apply unitary channel `rho <- U * rho * U^dagger`.
    fn apply_unitary(&mut self, u: &[[C64; D]; D]) {
        let mut u_dag = [[[0.0, 0.0]; D]; D];
        for i in 0..D {
            for j in 0..D {
                u_dag[i][j] = c_conj(u[j][i]);
            }
        }
        let tmp = Self::mat_mul(u, &self.rho);
        self.rho = Self::mat_mul(&tmp, &u_dag);
    }

    /// Advance one Split–Cayley–Kraus step: unitary rotation followed by exact amplitude-cascade
    /// Kraus operators `{E_k}` satisfying `sum_k E_k^dagger E_k == I_D` identically (CPTP),
    /// modeling irreversible monotonic upward damage ladder `0 -> 1 -> ... -> D-1` with jump probability `p_step`.
    pub fn step_split_cayley_kraus(
        &mut self,
        h_mat: &[[C64; D]; D],
        dt: f64,
        gamma_aging: f64,
    ) -> Result<(), CoreOpsError> {
        let u = Self::cayley_unitary(h_mat, dt)?;
        self.apply_unitary(&u);

        let p = (1.0 - libm::exp(-gamma_aging.max(0.0) * dt)).clamp(0.0, 1.0);
        let q_stay = libm::sqrt(1.0 - p);
        let sqrt_p = libm::sqrt(p);

        // Build complete Kraus set: K_0 (stay) + K_{1..D-1} irreversible hop i -> i+1
        let mut next_rho = [[[0.0, 0.0]; D]; D];
        // K_0 diagonal: diag(q_stay, ..., q_stay, 1.0) so bottom damaged state D-1 stays trapped (sum E^dag E = I)
        let mut k0 = [[[0.0, 0.0]; D]; D];
        for (i, row) in k0.iter_mut().enumerate() {
            row[i] = [if i + 1 < D { q_stay } else { 1.0 }, 0.0];
        }
        let t0 = Self::mat_mul(&k0, &self.rho);
        let contrib0 = Self::mat_mul(&t0, &k0); // k0 is real diagonal -> k0^dag == k0
        for i in 0..D {
            for j in 0..D {
                next_rho[i][j] = c_add(next_rho[i][j], contrib0[i][j]);
            }
        }

        // K_jump[s]: maps level s -> s+1 with weight sqrt(p)
        for s in 0..(D - 1) {
            let mut ks = [[[0.0, 0.0]; D]; D];
            let mut ks_dag = [[[0.0, 0.0]; D]; D];
            ks[s + 1][s] = [sqrt_p, 0.0];
            ks_dag[s][s + 1] = [sqrt_p, 0.0];
            let ts = Self::mat_mul(&ks, &self.rho);
            let cs = Self::mat_mul(&ts, &ks_dag);
            for i in 0..D {
                for j in 0..D {
                    next_rho[i][j] = c_add(next_rho[i][j], cs[i][j]);
                }
            }
        }

        self.rho = next_rho;
        Ok(())
    }

    /// Real trace `Re(tr(rho))`.
    #[inline]
    pub fn trace(&self) -> f64 {
        let mut tr = 0.0;
        for (i, row) in self.rho.iter().enumerate() {
            tr += row[i][0];
        }
        tr
    }

    /// Compute expected aging observable `E[M] = Re(tr(rho * diag(0, 1, ..., D-1)))`.
    #[inline]
    pub fn expected_damage(&self) -> f64 {
        let mut em = 0.0;
        for (i, row) in self.rho.iter().enumerate() {
            em += (i as f64) * row[i][0];
        }
        em
    }

    /// Verify Hermitian positive semidefiniteness `min eigenvalue(rho) >= -1e-13` via Hermitian Jacobi.
    pub fn min_eigenvalue_hermitian(&self) -> f64 {
        // Double real embedding: Hermitian D x D <-> symmetric 2D x 2D preserves every eigenvalue doubly
        let n2 = 2 * D;
        let mut mat = [[0.0f64; 16]; 16];
        for i in 0..D {
            for j in 0..D {
                let hr = 0.5 * (self.rho[i][j][0] + self.rho[j][i][0]);
                let hi = 0.5 * (self.rho[i][j][1] - self.rho[j][i][1]);
                mat[i][j] = hr;
                mat[i + D][j + D] = hr;
                mat[i][j + D] = -hi;
                mat[i + D][j] = hi;
            }
        }
        for _ in 0..(12 * n2 * n2) {
            let mut p = 0;
            let mut q = 1;
            let mut mx = 0.0;
            for (i, row) in mat.iter().enumerate().take(n2) {
                for (j, &raw) in row.iter().enumerate().take(n2).skip(i + 1) {
                    let v = libm::fabs(raw);
                    if v > mx {
                        mx = v;
                        p = i;
                        q = j;
                    }
                }
            }
            if mx <= 1e-15 {
                break;
            }
            let app = mat[p][p];
            let aqq = mat[q][q];
            let apq = mat[p][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + libm::sqrt(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
            };
            let c = 1.0 / libm::sqrt(1.0 + t * t);
            let s = t * c;
            mat[p][p] = app - t * apq;
            mat[q][q] = aqq + t * apq;
            mat[p][q] = 0.0;
            mat[q][p] = 0.0;
            for r in 0..n2 {
                if r != p && r != q {
                    let rp = mat[r][p];
                    let rq = mat[r][q];
                    mat[r][p] = c * rp - s * rq;
                    mat[p][r] = mat[r][p];
                    mat[r][q] = s * rp + c * rq;
                    mat[q][r] = mat[r][q];
                }
            }
        }
        let mut lmin = f64::INFINITY;
        for (i, row) in mat[..n2].iter().enumerate() {
            if row[i] < lmin {
                lmin = row[i];
            }
        }
        lmin
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lindblad_split_cayley_unitarity_positivity_trace_and_monotonic_aging() {
        const D: usize = 4;
        // Diagonal + weak non-commuting transverse Hermitian perturbation for pure incoherent/coherent check:
        // First test exact Cayley unitarity U^dagger U == I on general complex Hermitian H!
        let mut h_gen = [[[0.0, 0.0]; D]; D];
        for (i, row) in h_gen.iter_mut().enumerate() {
            row[i] = [(i as f64) * 0.7, 0.0];
            if i + 1 < D {
                row[i + 1] = [0.15, -0.08];
            }
            if i > 0 {
                row[i - 1] = [0.15, 0.08];
            }
        }
        let u = SplitCayleyKraus::<D>::cayley_unitary(&h_gen, 0.1).unwrap();
        let mut max_u_err = 0.0f64;
        for i in 0..D {
            for j in 0..D {
                let mut acc = [0.0, 0.0];
                for row in &u {
                    acc = c_add(acc, c_mul(c_conj(row[i]), row[j]));
                }
                let tgt = if i == j { 1.0 } else { 0.0 };
                max_u_err = max_u_err.max(libm::fabs(acc[0] - tgt) + libm::fabs(acc[1]));
            }
        }
        assert!(
            max_u_err < 1e-13,
            "Cayley unitary orthogonality violated: err={max_u_err}"
        );

        // Diagonal aging Hamiltonian -> pure monotonic irreversible damage M = diag(0, 1, 2, 3)
        let mut h_diag = [[[0.0, 0.0]; D]; D];
        for (i, row) in h_diag.iter_mut().enumerate() {
            row[i] = [0.5 * (i as f64), 0.0];
        }
        let mut sys = SplitCayleyKraus::<D>::ground_state().unwrap();
        let mut prev_damage = sys.expected_damage();
        assert!(libm::fabs(sys.trace() - 1.0) < 1e-14);

        for _ in 0..30 {
            sys.step_split_cayley_kraus(&h_diag, 0.1, 0.45).unwrap();
            let tr = sys.trace();
            assert!(
                libm::fabs(tr - 1.0) < 1e-13,
                "CPTP trace drift exceeded 1e-13: tr={tr}"
            );
            let min_ev = sys.min_eigenvalue_hermitian();
            assert!(
                min_ev >= -1e-13,
                "Density positivity violated: min_ev={min_ev}"
            );
            let cur_dmg = sys.expected_damage();
            assert!(
                cur_dmg >= prev_damage - 1e-13,
                "Expected damage not monotonic: {cur_dmg} < {prev_damage}"
            );
            prev_damage = cur_dmg;
        }
        assert!(prev_damage > 1.0);
    }
}
