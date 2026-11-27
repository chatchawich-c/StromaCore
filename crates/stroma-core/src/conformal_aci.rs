#[derive(Clone, Debug)]
pub struct OnlineAci<const W: usize> {
    pub alpha_target: f64,
    pub alpha_t: f64,
    pub gamma: f64,
    pub scores: [f64; W],
    pub len: usize,
    pub head: usize,
}

impl<const W: usize> OnlineAci<W> {
    pub fn new(alpha: f64, gamma: f64) -> Self {
        let a = alpha.clamp(0.005, 0.5);
        Self {
            alpha_target: a,
            alpha_t: a,
            gamma: gamma.max(0.0),
            scores: [0.0; W],
            len: 0,
            head: 0,
        }
    }

    pub fn quantile(&self) -> f64 {
        if self.len == 0 {
            return 1.96;
        }
        let mut buf = [0.0f64; W];
        buf[..self.len].copy_from_slice(&self.scores[..self.len]);
        for i in 1..self.len {
            let key = buf[i];
            let mut j = i;
            while j > 0 && buf[j - 1] > key {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = key;
        }
        let q_level = (1.0 - self.alpha_t).clamp(0.0, 1.0);
        let idx = (libm::ceil(q_level * ((self.len + 1) as f64)) as usize)
            .saturating_sub(1)
            .min(self.len - 1);
        buf[idx]
    }

    #[inline]
    pub fn interval(&self, mu: f64, sigma: f64) -> (f64, f64) {
        let s = sigma.max(1e-6);
        let hw = self.quantile() * s;
        (mu - hw, mu + hw)
    }

    pub fn update(&mut self, y_true: f64, mu: f64, sigma: f64) {
        let s = sigma.max(1e-6);
        let (lo, hi) = self.interval(mu, s);
        let err_t = if y_true < lo || y_true > hi { 1.0 } else { 0.0 };
        let e_t = libm::fabs(y_true - mu) / s;
        if W > 0 {
            self.scores[self.head] = e_t;
            self.head = (self.head + 1) % W;
            if self.len < W {
                self.len += 1;
            }
        }
        self.alpha_t =
            (self.alpha_t + self.gamma * (self.alpha_target - err_t)).clamp(0.001, 0.999);
    }
}
