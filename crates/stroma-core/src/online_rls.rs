#[derive(Clone, Debug)]
pub struct RlsLeaf<const P: usize> {
    pub theta: [f32; P],
    pub p_mat: [[f32; P]; P],
    pub rho: f32,
    pub eps_min: f32,
    pub p_max: f32,
}

impl<const P: usize> RlsLeaf<P> {
    pub fn new(rho: f32, p0: f32) -> Self {
        let mut p_mat = [[0.0f32; P]; P];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = p0;
        }
        Self {
            theta: [0.0; P],
            p_mat,
            rho: rho.clamp(0.9, 1.0),
            eps_min: 1e-5,
            p_max: 1e4,
        }
    }

    #[inline]
    pub fn predict(&self, phi: &[f32; P]) -> f32 {
        self.theta
            .iter()
            .zip(phi.iter())
            .map(|(&t, &x)| t * x)
            .sum()
    }

    pub fn update(&mut self, phi: &[f32; P], residual: f32) {
        let mut p_phi = [0.0f32; P];
        for (i, row) in self.p_mat.iter().enumerate() {
            p_phi[i] = row.iter().zip(phi.iter()).map(|(&pij, &xj)| pij * xj).sum();
        }
        let denom = self.rho
            + phi
                .iter()
                .zip(p_phi.iter())
                .map(|(&xi, &pi)| xi * pi)
                .sum::<f32>();
        if denom <= 1e-12 {
            return;
        }
        let mut k = [0.0f32; P];
        for i in 0..P {
            k[i] = p_phi[i] / denom;
        }
        let err = residual - self.predict(phi);
        for i in 0..P {
            self.theta[i] += k[i] * err;
        }
        let inv_rho = 1.0 / self.rho;
        for i in 0..P {
            for j in 0..P {
                self.p_mat[i][j] = inv_rho * (self.p_mat[i][j] - k[i] * p_phi[j]);
            }
        }
        self.stabilize();
    }

    fn stabilize(&mut self) {
        let mut trace = 0.0f32;
        for i in 0..P {
            for j in (i + 1)..P {
                let sym = 0.5 * (self.p_mat[i][j] + self.p_mat[j][i]);
                self.p_mat[i][j] = sym;
                self.p_mat[j][i] = sym;
            }
            self.p_mat[i][i] = self.p_mat[i][i].clamp(self.eps_min, self.p_max);
            trace += self.p_mat[i][i];
        }
        let max_trace = self.p_max * (P as f32);
        if trace > max_trace && trace > 0.0 {
            let scale = max_trace / trace;
            for row in self.p_mat.iter_mut() {
                for v in row.iter_mut() {
                    *v *= scale;
                }
            }
        }
    }
}
