#[derive(Clone, Debug)]
pub struct MultiScaleSsm<const K: usize> {
    pub lambdas: [f32; K],
    pub h: [f32; K],
    pub v: [f32; K],
}

impl<const K: usize> MultiScaleSsm<K> {
    pub fn from_log_scales(tau_min: f32, tau_max: f32, dt: f32) -> Self {
        let mut lambdas = [0.0f32; K];
        let lo = libm::logf(tau_min.max(1e-5));
        let hi = libm::logf(tau_max.max(tau_min + 1e-5));
        for (k, lam) in lambdas.iter_mut().enumerate() {
            let frac = if K <= 1 {
                0.0
            } else {
                k as f32 / (K - 1) as f32
            };
            let tau = libm::expf(lo + frac * (hi - lo));
            *lam = libm::expf(-dt / tau);
        }
        Self {
            lambdas,
            h: [0.0; K],
            v: [0.0; K],
        }
    }

    #[inline]
    pub fn step(&mut self, x: f32) -> ([f32; K], [f32; K]) {
        for ((lam, hk), vk) in self
            .lambdas
            .iter()
            .zip(self.h.iter_mut())
            .zip(self.v.iter_mut())
        {
            let one_m = 1.0 - *lam;
            *hk = *lam * *hk + one_m * x;
            let diff = x - *hk;
            *vk = *lam * *vk + one_m * diff * diff;
        }
        (self.h, self.v)
    }

    pub fn reset(&mut self) {
        self.h = [0.0; K];
        self.v = [0.0; K];
    }
}
