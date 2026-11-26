import numpy as np
from ._core import StromaModelCore, dilated_ppv_features, ssm_transform

def fit_stroma(X, y, **kwargs):
    return StromaModelCore.fit(np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64), **kwargs)

class StromaRegressor:
    def __init__(self, depth=4, n_estimators=60, max_oblique_nnz=3, global_basis=True, monotone_constraints=None, online_rls=True, rho=0.995, lr=0.1, gate_lambda=0.0):
        self.params = dict(depth=depth, n_estimators=n_estimators, max_oblique_nnz=max_oblique_nnz, use_global_basis=global_basis, monotone_constraints=monotone_constraints, online_rls=online_rls, rho=rho, lr=lr, gate_lambda=gate_lambda, loss="mse")
    def fit(self, X, y):
        self.model_ = fit_stroma(X, y, **self.params); return self
    def predict(self, X):
        return self.model_.predict(np.ascontiguousarray(X, dtype=np.float64))
    def partial_fit_online(self, x_t, y_t):
        return self.model_.update_online(np.ascontiguousarray(x_t, dtype=np.float64), float(y_t))

class StromaDistributional(StromaRegressor):
    def __init__(self, dist="gaussian", alpha=0.1, aci_gamma=0.01, nu=4.0, **kwargs):
        super().__init__(**kwargs)
        self.params.update(loss=dist, alpha=alpha, aci_gamma=aci_gamma, nu=nu)
    def predict_dist(self, X):
        return self.model_.predict_dist(np.ascontiguousarray(X, dtype=np.float64))
    def predict_interval(self, X):
        return self.model_.predict_interval(np.ascontiguousarray(X, dtype=np.float64))

class StromaClassifier(StromaRegressor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs); self.params["loss"] = "logloss"
    def predict_proba(self, X):
        p1 = self.predict(X); return np.column_stack([1.0 - p1, p1])

class StromaForecaster(StromaRegressor):
    def __init__(self, use_dilated_kernels=True, **kwargs):
        super().__init__(**kwargs); self.use_dilated_kernels = use_dilated_kernels
    def _featurize(self, series):
        s = np.ascontiguousarray(series, dtype=np.float32)
        f = np.asarray(ssm_transform(s), dtype=np.float64)
        return np.hstack([f, np.asarray(dilated_ppv_features(s), dtype=np.float64)]) if self.use_dilated_kernels else f
    def fit_series(self, series, y):
        return self.fit(self._featurize(series), y)
    def predict_series(self, series):
        return self.predict(self._featurize(series))
