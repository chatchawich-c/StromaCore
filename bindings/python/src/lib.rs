use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use stroma_core::conformal_aci::OnlineAci;
use stroma_core::dilated_conv::{DilatedKernelBank, NUM_KERNELS};
use stroma_core::distributional::LossKind;
use stroma_core::engine::{StromaConfig, StromaModel};
use stroma_core::math_no_std;
use stroma_core::ssm::MultiScaleSsm;

fn parse_loss(name: &str, nu: f64) -> PyResult<LossKind> {
    match name {
        "mse" => Ok(LossKind::Mse),
        "huber" => Ok(LossKind::Huber { delta: 1.0 }),
        "logloss" => Ok(LossKind::LogLoss),
        "gaussian" => Ok(LossKind::GaussianNll),
        "student_t" => Ok(LossKind::StudentTNll { nu }),
        _ => Err(PyValueError::new_err(format!("Unknown loss: {name}"))),
    }
}

#[pyclass(name = "StromaModelCore")]
pub struct PyStromaModel {
    inner: StromaModel,
}

#[pymethods]
impl PyStromaModel {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, y, n_estimators=60, depth=4, max_oblique_nnz=3, lr=0.1, lambda=1.0, use_global_basis=true, monotone_constraints=None, loss="mse", nu=4.0, online_rls=true, rho=0.995, alpha=0.1, aci_gamma=0.01, gate_lambda=0.0))]
    fn fit(
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        n_estimators: usize,
        depth: usize,
        max_oblique_nnz: usize,
        lr: f64,
        lambda: f64,
        use_global_basis: bool,
        monotone_constraints: Option<Vec<i8>>,
        loss: &str,
        nu: f64,
        online_rls: bool,
        rho: f32,
        alpha: f64,
        aci_gamma: f64,
        gate_lambda: f64,
    ) -> PyResult<Self> {
        let loss_kind = parse_loss(loss, nu)?;
        let xv: Vec<Vec<f64>> = x
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let yv: Vec<f64> = y.as_slice()?.to_vec();
        let cfg = StromaConfig {
            n_estimators,
            depth,
            max_oblique_nnz,
            lr,
            lambda,
            use_global_basis,
            monotone_constraints: monotone_constraints.unwrap_or_default(),
            loss: loss_kind,
            online_rls,
            rho,
            alpha,
            aci_gamma,
            gate_lambda,
        };
        let inner = py.allow_threads(move || StromaModel::fit(&xv, &yv, cfg));
        Ok(Self { inner })
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .feature_importances
            .clone()
            .into_pyarray_bound(py)
    }

    #[getter]
    fn gate_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.gate_mask.clone().into_pyarray_bound(py)
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let xv: Vec<Vec<f64>> = x
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let preds = py.allow_threads(|| self.inner.predict(&xv));
        preds.into_pyarray_bound(py)
    }

    fn ood_score<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let xv: Vec<Vec<f64>> = x
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let scores = py.allow_threads(|| self.inner.ood_score(&xv));
        scores.into_pyarray_bound(py)
    }

    #[allow(clippy::type_complexity)]
    fn predict_decomposed<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ) {
        let xv: Vec<Vec<f64>> = x
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let (g, t, r) = py.allow_threads(|| self.inner.predict_decomposed(&xv));
        (
            g.into_pyarray_bound(py),
            t.into_pyarray_bound(py),
            r.into_pyarray_bound(py),
        )
    }

    fn predict_dist<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let xv: Vec<Vec<f64>> = x
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let (m, s) = py.allow_threads(|| self.inner.predict_dist(&xv));
        (m.into_pyarray_bound(py), s.into_pyarray_bound(py))
    }

    fn predict_interval<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let xv: Vec<Vec<f64>> = x
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        let (lo, hi) = py.allow_threads(|| self.inner.predict_interval(&xv));
        (lo.into_pyarray_bound(py), hi.into_pyarray_bound(py))
    }

    fn update_online(
        &mut self,
        py: Python<'_>,
        x_row: PyReadonlyArray1<'_, f64>,
        y_true: f64,
    ) -> PyResult<(f64, f64)> {
        let xr: Vec<f64> = x_row.as_slice()?.to_vec();
        Ok(py.allow_threads(|| self.inner.update_online(&xr, y_true)))
    }
}

#[pyfunction]
#[pyo3(signature = (series, tau_min=1.0, tau_max=64.0, dt=1.0))]
fn ssm_transform(
    py: Python<'_>,
    series: PyReadonlyArray1<'_, f32>,
    tau_min: f32,
    tau_max: f32,
    dt: f32,
) -> PyResult<Vec<Vec<f32>>> {
    let s = series.as_slice()?.to_vec();
    Ok(py.allow_threads(move || {
        let mut ssm = MultiScaleSsm::<8>::from_log_scales(tau_min, tau_max, dt);
        s.into_iter()
            .map(|x| {
                let (h, v) = ssm.step(x);
                let mut row = Vec::with_capacity(16);
                row.extend_from_slice(&h);
                row.extend_from_slice(&v);
                row
            })
            .collect()
    }))
}

#[pyfunction]
#[pyo3(signature = (series, dilation=1, window=16))]
fn dilated_ppv_features(
    py: Python<'_>,
    series: PyReadonlyArray1<'_, f32>,
    dilation: usize,
    window: usize,
) -> PyResult<Vec<Vec<f32>>> {
    let s = series.as_slice()?.to_vec();
    Ok(py.allow_threads(move || {
        let bank = DilatedKernelBank::default_84();
        (0..s.len())
            .map(|t| {
                let mut out = [0.0f32; NUM_KERNELS];
                bank.ppv_at(&s, t, dilation, window, &mut out);
                out.to_vec()
            })
            .collect()
    }))
}

#[pyfunction]
fn crps_gaussian(mu: f64, sigma: f64, y: f64) -> f64 {
    math_no_std::crps_gaussian(mu, sigma, y)
}

#[pyfunction]
#[pyo3(signature = (y_true, mu, sigma, alpha=0.1, gamma=0.01))]
fn online_aci_calibrate(
    py: Python<'_>,
    y_true: PyReadonlyArray1<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    sigma: PyReadonlyArray1<'_, f64>,
    alpha: f64,
    gamma: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let (yv, mv, sv) = (
        y_true.as_slice()?.to_vec(),
        mu.as_slice()?.to_vec(),
        sigma.as_slice()?.to_vec(),
    );
    Ok(py.allow_threads(move || {
        let mut aci = OnlineAci::<128>::new(alpha, gamma);
        let (mut lo, mut hi) = (Vec::with_capacity(yv.len()), Vec::with_capacity(yv.len()));
        for i in 0..yv.len() {
            let (l, h) = aci.interval(mv[i], sv[i]);
            lo.push(l);
            hi.push(h);
            aci.update(yv[i], mv[i], sv[i]);
        }
        (lo, hi)
    }))
}

#[pyfunction]
#[pyo3(signature = (monotone_slope=1.0, lipschitz_bound=2.5, alpha=0.1))]
fn emit_smt2(monotone_slope: f64, lipschitz_bound: f64, alpha: f64) -> String {
    use stroma_core::cert::{CertificateEmitter, StromaCertificate};
    StromaCertificate {
        monotone_slope,
        lipschitz_bound,
        alpha,
    }
    .emit_smt2()
}

#[pyfunction]
#[pyo3(signature = (monotone_slope=1.0, lipschitz_bound=2.5, alpha=0.1))]
fn emit_lean4(monotone_slope: f64, lipschitz_bound: f64, alpha: f64) -> String {
    use stroma_core::cert::{CertificateEmitter, StromaCertificate};
    StromaCertificate {
        monotone_slope,
        lipschitz_bound,
        alpha,
    }
    .emit_lean4()
}

#[pyfunction]
fn born_weibull_pdf(py: Python<'_>, v: f64, k: f64, c: f64, coeffs: Vec<f64>) -> f64 {
    py.allow_threads(|| stroma_core::born_weibull::born_weibull_pdf(v, k, c, &coeffs))
}

#[pyfunction]
fn born_weibull_cdf(py: Python<'_>, v: f64, k: f64, c: f64, coeffs: Vec<f64>) -> f64 {
    py.allow_threads(|| stroma_core::born_weibull::born_weibull_cdf(v, k, c, &coeffs))
}

#[pyfunction]
fn born_weibull_quantile(py: Python<'_>, q: f64, k: f64, c: f64, coeffs: Vec<f64>) -> f64 {
    py.allow_threads(|| stroma_core::born_weibull::born_weibull_quantile(q, k, c, &coeffs))
}

#[pyfunction]
fn born_aci_step(
    py: Python<'_>,
    y_t: f64,
    alpha: f64,
    alpha_t: f64,
    eta: f64,
    k: f64,
    c: f64,
    coeffs: Vec<f64>,
) -> (f64, f64, f64, bool) {
    py.allow_threads(|| {
        stroma_core::born_weibull::born_aci_step(y_t, alpha, alpha_t, eta, k, c, &coeffs)
    })
}

#[pyfunction]
fn fp_spectral_gap(py: Python<'_>, mu_grid: Vec<f64>, dy: f64, diff_d: f64) -> (f64, f64) {
    py.allow_threads(|| stroma_core::fp_spectral_gap::fp_spectral_gap(&mu_grid, dy, diff_d))
}

#[pyfunction]
fn fast_theil_sen(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> (f64, f64) {
    py.allow_threads(|| stroma_core::fast_theil_sen(&x, &y))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", stroma_core::VERSION)?;
    m.add_class::<PyStromaModel>()?;
    m.add_function(wrap_pyfunction!(ssm_transform, m)?)?;
    m.add_function(wrap_pyfunction!(dilated_ppv_features, m)?)?;
    m.add_function(wrap_pyfunction!(crps_gaussian, m)?)?;
    m.add_function(wrap_pyfunction!(online_aci_calibrate, m)?)?;
    m.add_function(wrap_pyfunction!(emit_smt2, m)?)?;
    m.add_function(wrap_pyfunction!(emit_lean4, m)?)?;
    m.add_function(wrap_pyfunction!(born_weibull_pdf, m)?)?;
    m.add_function(wrap_pyfunction!(born_weibull_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(born_weibull_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(born_aci_step, m)?)?;
    m.add_function(wrap_pyfunction!(fp_spectral_gap, m)?)?;
    m.add_function(wrap_pyfunction!(fast_theil_sen, m)?)?;
    Ok(())
}
