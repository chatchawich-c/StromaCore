#![cfg(feature = "std")]
extern crate std;
use std::{vec, vec::Vec};

use crate::conformal_aci::OnlineAci;
use crate::distributional::{natural_grad_hess, LossKind};
use crate::gating::{apply_gate, sparse_gate_weights};
use crate::global_basis::GlobalSplineBasis;
use crate::oblique_tree::ObliqueObliviousTree;
use crate::online_rls::RlsLeaf;

#[derive(Clone, Debug)]
pub struct StromaConfig {
    pub n_estimators: usize,
    pub depth: usize,
    pub max_oblique_nnz: usize,
    pub lr: f64,
    pub lambda: f64,
    pub use_global_basis: bool,
    pub monotone_constraints: Vec<i8>,
    pub loss: LossKind,
    pub online_rls: bool,
    pub rho: f32,
    pub alpha: f64,
    pub aci_gamma: f64,
    pub gate_lambda: f64,
}

impl Default for StromaConfig {
    fn default() -> Self {
        Self {
            n_estimators: 60,
            depth: 4,
            max_oblique_nnz: 3,
            lr: 0.1,
            lambda: 1.0,
            use_global_basis: true,
            monotone_constraints: Vec::new(),
            loss: LossKind::Mse,
            online_rls: true,
            rho: 0.995,
            alpha: 0.1,
            aci_gamma: 0.01,
            gate_lambda: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StromaModel {
    pub config: StromaConfig,
    pub n_features: usize,
    pub gate_mask: Vec<f64>,
    pub feature_importances: Vec<f64>,
    pub feature_bounds: Vec<(f64, f64)>,
    pub global_mu: Option<GlobalSplineBasis>,
    pub mu_trees: Vec<ObliqueObliviousTree>,
    pub sigma_trees: Vec<ObliqueObliviousTree>,
    pub base_log_sigma: f64,
    pub rls_leaves: Vec<RlsLeaf<4>>,
    pub top_rls_cols: [usize; 3],
    pub aci: OnlineAci<128>,
}

impl StromaModel {
    pub fn fit(x: &[Vec<f64>], y: &[f64], config: StromaConfig) -> Self {
        Self::fit_with_oof(x, y, config, true)
    }

    fn fit_with_oof(x: &[Vec<f64>], y: &[f64], config: StromaConfig, calibrate_oof: bool) -> Self {
        let n = x.len();
        let p = if n == 0 { 0 } else { x[0].len() };
        let mut mu = vec![0.0; n];
        let mut log_s = vec![0.0; n];
        let mut gains = vec![0.0; p];
        let mut feature_bounds = vec![(0.0, 1.0); p];
        if n > 0 {
            for (j, bound) in feature_bounds.iter_mut().enumerate() {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for row in x {
                    lo = lo.min(row[j]);
                    hi = hi.max(row[j]);
                }
                if (hi - lo).abs() < 1e-12 {
                    hi = lo + 1.0;
                }
                *bound = (lo, hi);
            }
        }
        let global_mu = if config.use_global_basis && n > 0 && p > 0 {
            let (mut g0, mut h0) = (vec![0.0; n], vec![0.0; n]);
            for i in 0..n {
                let (gm, hm, _, _) = natural_grad_hess(config.loss, y[i], 0.0, 0.0);
                g0[i] = gm;
                h0[i] = hm;
            }
            let gb = GlobalSplineBasis::fit_newton(
                x,
                &g0,
                &h0,
                &config.monotone_constraints,
                6,
                config.lambda,
            );
            let rc = gb.n_knots.saturating_sub(2);
            for (j, (lo, hi)) in feature_bounds.iter().enumerate() {
                let span = (hi - lo).max(1e-6);
                let mut sp_norm = gb.w_lin[j].abs() * span;
                for r in 0..rc {
                    sp_norm += gb.alphas[j * rc + r].abs();
                }
                gains[j] += sp_norm;
            }
            let view = gb.as_view();
            for i in 0..n {
                mu[i] = view.predict_row(&x[i]);
            }
            Some(gb)
        } else {
            None
        };
        let is_dist = matches!(
            config.loss,
            LossKind::GaussianNll | LossKind::StudentTNll { .. }
        );
        let mut mu_trees = Vec::with_capacity(config.n_estimators);
        let mut sigma_trees = Vec::with_capacity(if is_dist { config.n_estimators } else { 0 });
        let x32: Vec<Vec<f32>> = x
            .iter()
            .map(|r| r.iter().map(|&v| v as f32).collect())
            .collect();
        for _ in 0..config.n_estimators {
            let (mut gm, mut hm, mut gs, mut hs) = (
                vec![0.0f32; n],
                vec![0.0f32; n],
                vec![0.0f32; n],
                vec![0.0f32; n],
            );
            for i in 0..n {
                let (g1, h1, g2, h2) = natural_grad_hess(config.loss, y[i], mu[i], log_s[i]);
                gm[i] = g1 as f32;
                hm[i] = h1 as f32;
                gs[i] = g2 as f32;
                hs[i] = h2 as f32;
            }
            let tm = ObliqueObliviousTree::fit_binned(
                &x32,
                &gm,
                &hm,
                config.depth,
                config.max_oblique_nnz,
                config.lambda as f32,
            );
            for sp in &tm.splits {
                for k in 0..(sp.nnz as usize).min(4) {
                    let j = sp.features[k] as usize;
                    if j < p {
                        gains[j] += sp.weights[k].abs() as f64;
                    }
                }
            }
            let vm = tm.as_view();
            for i in 0..n {
                mu[i] += config.lr * vm.predict_row(&x32[i]) as f64;
            }
            mu_trees.push(tm);
            if is_dist {
                let ts = ObliqueObliviousTree::fit_binned(
                    &x32,
                    &gs,
                    &hs,
                    config.depth.min(4),
                    config.max_oblique_nnz,
                    config.lambda as f32,
                );
                let vs = ts.as_view();
                for i in 0..n {
                    log_s[i] =
                        (log_s[i] + config.lr * vs.predict_row(&x32[i]) as f64).clamp(-8.0, 8.0);
                }
                sigma_trees.push(ts);
            }
        }
        let mut gate_mask = vec![1.0; p];
        if config.gate_lambda > 0.0 && p > 0 {
            sparse_gate_weights(&gains, config.gate_lambda, &mut gate_mask);
            for m in &mut gate_mask {
                *m *= p as f64;
            }
        }
        let total_gain: f64 = gains.iter().sum();
        let feature_importances = if total_gain > 1e-12 {
            gains.iter().map(|&g| g / total_gain).collect()
        } else if p > 0 {
            vec![1.0 / p as f64; p]
        } else {
            Vec::new()
        };
        let mut order: Vec<(f64, usize)> = gains
            .iter()
            .copied()
            .enumerate()
            .map(|(j, g)| (g, j))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_rls_cols = [
            order.first().map(|x| x.1).unwrap_or(0),
            order.get(1).map(|x| x.1).unwrap_or(0),
            order.get(2).map(|x| x.1).unwrap_or(0),
        ];
        let n_leaves = 1usize << config.depth.min(8);
        let rls_leaves = if config.online_rls {
            vec![RlsLeaf::<4>::new(config.rho, 1.0); n_leaves]
        } else {
            Vec::new()
        };
        let base_log_sigma = if !is_dist && n > 0 {
            let mse = y
                .iter()
                .zip(mu.iter())
                .map(|(&yi, &mi)| (yi - mi) * (yi - mi))
                .sum::<f64>()
                / n as f64;
            0.5 * libm::log(mse.max(1e-12))
        } else {
            0.0
        };
        let mut aci = OnlineAci::<128>::new(config.alpha, config.aci_gamma);
        if calibrate_oof && is_dist && n >= 40 {
            let k_folds = 5usize;
            for fold in 0..k_folds {
                let mut tr_x = Vec::with_capacity(n);
                let mut tr_y = Vec::with_capacity(n);
                let mut va_x = Vec::with_capacity(n / k_folds + 1);
                let mut va_y = Vec::with_capacity(n / k_folds + 1);
                for i in 0..n {
                    if i % k_folds == fold {
                        va_x.push(x[i].clone());
                        va_y.push(y[i]);
                    } else {
                        tr_x.push(x[i].clone());
                        tr_y.push(y[i]);
                    }
                }
                let cal_model = Self::fit_with_oof(&tr_x, &tr_y, config.clone(), false);
                let (mu_val, sig_val) = cal_model.predict_dist(&va_x);
                for i in 0..mu_val.len() {
                    aci.update(va_y[i], mu_val[i], sig_val[i]);
                }
            }
        } else {
            for i in 0..n {
                aci.update(
                    y[i],
                    mu[i],
                    libm::exp(if is_dist { log_s[i] } else { base_log_sigma }),
                );
            }
        }
        Self {
            config,
            n_features: p,
            gate_mask,
            feature_importances,
            feature_bounds,
            global_mu,
            mu_trees,
            sigma_trees,
            base_log_sigma,
            rls_leaves,
            top_rls_cols,
            aci,
        }
    }
}

impl StromaModel {
    fn rls_phi(&self, x: &[f64]) -> [f32; 4] {
        [
            1.0,
            x.get(self.top_rls_cols[0]).copied().unwrap_or(0.0) as f32,
            x.get(self.top_rls_cols[1]).copied().unwrap_or(0.0) as f32,
            x.get(self.top_rls_cols[2]).copied().unwrap_or(0.0) as f32,
        ]
    }

    pub fn ood_score_row(&self, x: &[f64]) -> f64 {
        let len = x.len().min(self.feature_bounds.len());
        let mut sq = 0.0;
        for (j, &xj) in x[..len].iter().enumerate() {
            let (lo, hi) = self.feature_bounds[j];
            let span = (hi - lo).max(1e-6);
            if xj < lo {
                let d = (lo - xj) / span;
                sq += d * d;
            } else if xj > hi {
                let d = (xj - hi) / span;
                sq += d * d;
            }
        }
        libm::sqrt(sq)
    }

    fn base_components_row(&self, x: &[f64]) -> (f64, f64, f64, usize) {
        let mut z = vec![0.0; self.n_features];
        let len = x.len().min(self.n_features);
        apply_gate(&x[..len], &self.gate_mask[..len], &mut z[..len]);
        let g_mu = self
            .global_mu
            .as_ref()
            .map(|g| g.as_view().predict_row(&z))
            .unwrap_or(0.0);
        let z32: Vec<f32> = z.iter().map(|&v| v as f32).collect();
        let mut last_leaf = 0usize;
        let mut t_mu = 0.0;
        for t in &self.mu_trees {
            let v = t.as_view();
            last_leaf = v.leaf_index(&z32);
            t_mu += self.config.lr * v.predict_row(&z32) as f64;
        }
        let d_ood = self.ood_score_row(x);
        if self.global_mu.is_some() && d_ood > 0.0 {
            t_mu /= 1.0 + 16.0 * d_ood * d_ood;
        }
        let mut log_s = self.base_log_sigma;
        if !self.sigma_trees.is_empty() {
            log_s = 0.0;
            for t in &self.sigma_trees {
                log_s += self.config.lr * t.as_view().predict_row(&z32) as f64;
            }
        }
        let sigma = libm::exp(log_s.clamp(-8.0, 8.0)) * (1.0 + 0.5 * d_ood);
        (g_mu, t_mu, sigma, last_leaf)
    }

    pub fn predict_decomposed_row(&self, x: &[f64]) -> (f64, f64, f64) {
        let (g_mu, t_mu, _, leaf) = self.base_components_row(x);
        let mut r_mu = if self.config.online_rls && leaf < self.rls_leaves.len() {
            self.rls_leaves[leaf].predict(&self.rls_phi(x)) as f64
        } else {
            0.0
        };
        let d_ood = self.ood_score_row(x);
        if self.global_mu.is_some() && d_ood > 0.0 {
            r_mu /= 1.0 + 16.0 * d_ood * d_ood;
        }
        (g_mu, t_mu, r_mu)
    }

    pub fn predict_dist_row(&self, x: &[f64]) -> (f64, f64) {
        let (g_mu, t_mu, sigma, leaf) = self.base_components_row(x);
        let mut r_mu = if self.config.online_rls && leaf < self.rls_leaves.len() {
            self.rls_leaves[leaf].predict(&self.rls_phi(x)) as f64
        } else {
            0.0
        };
        let d_ood = self.ood_score_row(x);
        if self.global_mu.is_some() && d_ood > 0.0 {
            r_mu /= 1.0 + 16.0 * d_ood * d_ood;
        }
        (g_mu + t_mu + r_mu, sigma)
    }

    pub fn predict_row(&self, x: &[f64]) -> f64 {
        let (mu, _) = self.predict_dist_row(x);
        if matches!(self.config.loss, LossKind::LogLoss) {
            1.0 / (1.0 + libm::exp(-mu.clamp(-30.0, 30.0)))
        } else {
            mu
        }
    }

    pub fn predict_interval_row(&self, x: &[f64]) -> (f64, f64) {
        let (mu, sigma) = self.predict_dist_row(x);
        self.aci.interval(mu, sigma)
    }

    pub fn update_online(&mut self, x: &[f64], y_true: f64) -> (f64, f64) {
        let (g_mu, t_mu, sigma, leaf) = self.base_components_row(x);
        let base_mu = g_mu + t_mu;
        let mut mu = base_mu;
        if self.config.online_rls && leaf < self.rls_leaves.len() {
            let phi = self.rls_phi(x);
            mu += self.rls_leaves[leaf].predict(&phi) as f64;
            self.rls_leaves[leaf].update(&phi, (y_true - base_mu) as f32);
        }
        self.aci.update(y_true, mu, sigma);
        (mu, sigma)
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Vec<f64> {
        x.iter().map(|r| self.predict_row(r)).collect()
    }

    pub fn ood_score(&self, x: &[Vec<f64>]) -> Vec<f64> {
        x.iter().map(|r| self.ood_score_row(r)).collect()
    }

    pub fn predict_decomposed(&self, x: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut gv, mut tv, mut rv) = (
            Vec::with_capacity(x.len()),
            Vec::with_capacity(x.len()),
            Vec::with_capacity(x.len()),
        );
        for r in x {
            let (g, t, rl) = self.predict_decomposed_row(r);
            gv.push(g);
            tv.push(t);
            rv.push(rl);
        }
        (gv, tv, rv)
    }

    pub fn predict_dist(&self, x: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let (mut m, mut s) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
        for r in x {
            let (mi, si) = self.predict_dist_row(r);
            m.push(mi);
            s.push(si);
        }
        (m, s)
    }

    pub fn predict_interval(&self, x: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let (mut lo, mut hi) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
        for r in x {
            let (l, h) = self.predict_interval_row(r);
            lo.push(l);
            hi.push(h);
        }
        (lo, hi)
    }
}
