#![cfg_attr(not(feature = "std"), no_std)]

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod born_hermite;
pub mod born_weibull;
pub mod conformal_aci;
pub mod curved_arrhenius;
pub mod dilated_conv;
pub mod distributional;
pub mod engine;
pub mod fp_spectral_gap;
pub mod gating;
pub mod global_basis;
pub mod kramers_nonasymp;
pub mod lindblad_aging;
pub mod math_no_std;
pub mod metrics;
pub mod oblique_tree;
pub mod online_rls;
pub mod ssm;
pub mod tunneling_escape;
pub mod tur_entropy;

#[cfg(feature = "std")]
pub mod cert;
#[cfg(feature = "std")]
pub use core_nonparam::theil_sen::fast_theil_sen;

#[cfg(test)]
mod tests {
    use crate::conformal_aci::OnlineAci;
    use crate::distributional::LossKind;
    use crate::engine::{StromaConfig, StromaModel};
    use crate::metrics::empirical_coverage;

    #[test]
    fn test_stroma4_and_unified_engine() {
        let x: Vec<Vec<f64>> = (0..60)
            .map(|i| vec![i as f64 * 0.1, (i % 5) as f64])
            .collect();
        let y: Vec<f64> = x.iter().map(|r| 3.0 * r[0] + 0.5 * r[1] + 1.0).collect();
        let cfg = StromaConfig {
            n_estimators: 25,
            loss: LossKind::GaussianNll,
            alpha: 0.1,
            ..Default::default()
        };
        let mut model = StromaModel::fit(&x, &y, cfg);
        let (mu, sigma) = model.predict_dist(&x);
        assert!(sigma.iter().all(|&s| s > 0.0));
        let (lo, hi) = model.predict_interval(&x);
        assert!(empirical_coverage(&y, &lo, &hi) >= 0.7);
        assert!(model.predict_row(&[8.0, 1.0]) > mu[59]);
        for _ in 0..80 {
            model.update_online(&[1.0, 2.0], 12.0);
        }
        assert!((model.predict_row(&[1.0, 2.0]) - 12.0).abs() < 0.5);
        let mut aci = OnlineAci::<32>::new(0.1, 0.02);
        for i in 0..30 {
            aci.update((i % 3) as f64 * 0.1, 0.0, 1.0);
        }
        let (l, h) = aci.interval(0.0, 1.0);
        assert!(h > l);
    }
}
