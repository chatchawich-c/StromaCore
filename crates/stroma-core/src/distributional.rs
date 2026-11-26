#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LossKind {
    Mse,
    Huber {
        delta: f64,
    },
    LogLoss,
    GaussianNll,
    StudentTNll {
        nu: f64,
    },
    #[cfg(feature = "survival")]
    CoxHazard,
}

#[inline]
pub fn natural_grad_hess(loss: LossKind, y: f64, mu: f64, log_sigma: f64) -> (f64, f64, f64, f64) {
    match loss {
        LossKind::Mse => (mu - y, 1.0, 0.0, 1.0),
        LossKind::Huber { delta } => {
            let r = mu - y;
            let d = delta.max(1e-6);
            if libm::fabs(r) <= d {
                (r, 1.0, 0.0, 1.0)
            } else {
                (d * libm::copysign(1.0, r), 1e-6, 0.0, 1.0)
            }
        }
        LossKind::LogLoss => {
            let z = mu.clamp(-30.0, 30.0);
            let p = 1.0 / (1.0 + libm::exp(-z));
            (p - y, (p * (1.0 - p)).max(1e-6), 0.0, 1.0)
        }
        LossKind::GaussianNll => {
            let s = log_sigma.clamp(-10.0, 10.0);
            let inv_var = libm::exp(-2.0 * s);
            let diff = y - mu;
            let g_s = 0.5 * (1.0 - diff * diff * inv_var);
            (-diff, 1.0, g_s, 1.0)
        }
        LossKind::StudentTNll { nu } => {
            let v = nu.max(2.1);
            let s = log_sigma.clamp(-10.0, 10.0);
            let z2 = (y - mu) * (y - mu) * libm::exp(-2.0 * s);
            let w = (v + 1.0) / (v + z2);
            (
                w * (mu - y),
                (v + 1.0) / (v + 3.0),
                0.5 * (1.0 - w * z2),
                1.0,
            )
        }
        #[cfg(feature = "survival")]
        LossKind::CoxHazard => {
            let hz = libm::exp(mu.clamp(-20.0, 20.0));
            (hz - y, hz.max(1e-6), 0.0, 1.0)
        }
    }
}
