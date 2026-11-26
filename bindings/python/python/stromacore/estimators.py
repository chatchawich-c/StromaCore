import numpy as np
from ._core import StromaModelCore, dilated_ppv_features, ssm_transform


def fit_stroma(X, y, **kwargs):
    return StromaModelCore.fit(
        np.ascontiguousarray(X, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        **kwargs,
    )


class StromaRegressor:
    def __init__(
        self,
        depth=4,
        n_estimators=60,
        max_oblique_nnz=3,
        global_basis=True,
        monotone_constraints=None,
        online_rls=True,
        rho=0.995,
        lr=0.1,
        lambda_=1.0,
        gate_lambda=0.0,
    ):
        self.depth = depth
        self.n_estimators = n_estimators
        self.max_oblique_nnz = max_oblique_nnz
        self.global_basis = global_basis
        self.monotone_constraints = monotone_constraints
        self.online_rls = online_rls
        self.rho = rho
        self.lr = lr
        self.lambda_ = lambda_
        self.gate_lambda = gate_lambda
        self._loss = "mse"
        self._extra_fit_kwargs = {}

    def _fit_kwargs(self):
        kw = dict(
            depth=self.depth,
            n_estimators=self.n_estimators,
            max_oblique_nnz=self.max_oblique_nnz,
            use_global_basis=self.global_basis,
            monotone_constraints=self.monotone_constraints,
            online_rls=self.online_rls,
            rho=self.rho,
            lr=self.lr,
            gate_lambda=self.gate_lambda,
            loss=self._loss,
        )
        kw["lambda"] = self.lambda_
        kw.update(self._extra_fit_kwargs)
        return kw

    def get_params(self, deep=True):
        return {
            "depth": self.depth,
            "n_estimators": self.n_estimators,
            "max_oblique_nnz": self.max_oblique_nnz,
            "global_basis": self.global_basis,
            "monotone_constraints": self.monotone_constraints,
            "online_rls": self.online_rls,
            "rho": self.rho,
            "lr": self.lr,
            "lambda_": self.lambda_,
            "gate_lambda": self.gate_lambda,
        }

    def set_params(self, **params):
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Invalid parameter {k!r} for {self.__class__.__name__}")
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        self.model_ = fit_stroma(X, y, **self._fit_kwargs())
        self.n_features_in_ = self.model_.n_features
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(np.ascontiguousarray(X, dtype=np.float64)))

    def predict_decomposed(self, X):
        g, t, r = self.model_.predict_decomposed(np.ascontiguousarray(X, dtype=np.float64))
        return np.asarray(g), np.asarray(t), np.asarray(r)

    def ood_score(self, X):
        return np.asarray(self.model_.ood_score(np.ascontiguousarray(X, dtype=np.float64)))

    @property
    def feature_importances_(self):
        return np.asarray(self.model_.feature_importances)

    @property
    def gate_mask_(self):
        return np.asarray(self.model_.gate_mask)

    def score(self, X, y):
        yt = np.asarray(y, dtype=np.float64)
        yp = self.predict(X)
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot <= 1e-15:
            return 1.0 if ss_res <= 1e-15 else 0.0
        return 1.0 - (ss_res / ss_tot)

    def partial_fit_online(self, x_t, y_t):
        return self.model_.update_online(np.ascontiguousarray(x_t, dtype=np.float64), float(y_t))


class StromaDistributional(StromaRegressor):
    def __init__(self, dist="gaussian", alpha=0.1, aci_gamma=0.01, nu=4.0, **kwargs):
        super().__init__(**kwargs)
        self.dist = dist
        self.alpha = alpha
        self.aci_gamma = aci_gamma
        self.nu = nu
        self._loss = dist
        self._extra_fit_kwargs = {"alpha": alpha, "aci_gamma": aci_gamma, "nu": nu}

    def get_params(self, deep=True):
        p = super().get_params(deep=deep)
        p.update({"dist": self.dist, "alpha": self.alpha, "aci_gamma": self.aci_gamma, "nu": self.nu})
        return p

    def _fit_kwargs(self):
        self._loss = self.dist
        self._extra_fit_kwargs = {"alpha": self.alpha, "aci_gamma": self.aci_gamma, "nu": self.nu}
        return super()._fit_kwargs()

    def predict_dist(self, X):
        m, s = self.model_.predict_dist(np.ascontiguousarray(X, dtype=np.float64))
        return np.asarray(m), np.asarray(s)

    def predict_interval(self, X):
        lo, hi = self.model_.predict_interval(np.ascontiguousarray(X, dtype=np.float64))
        return np.asarray(lo), np.asarray(hi)


class StromaClassifier(StromaRegressor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._loss = "logloss"

    def _fit_kwargs(self):
        self._loss = "logloss"
        return super()._fit_kwargs()

    def predict_proba(self, X):
        p1 = self.predict(X)
        return np.column_stack([1.0 - p1, p1])

    def predict_classes(self, X):
        return (self.predict(X) >= 0.5).astype(np.int64)

    def score(self, X, y):
        yt = np.asarray(y, dtype=np.float64) >= 0.5
        yp = self.predict(X) >= 0.5
        return float(np.mean(yt == yp))


class StromaForecaster(StromaRegressor):
    def __init__(self, use_dilated_kernels=True, **kwargs):
        super().__init__(**kwargs)
        self.use_dilated_kernels = use_dilated_kernels

    def get_params(self, deep=True):
        p = super().get_params(deep=deep)
        p["use_dilated_kernels"] = self.use_dilated_kernels
        return p

    def _featurize(self, series):
        s = np.ascontiguousarray(series, dtype=np.float32)
        f = np.asarray(ssm_transform(s), dtype=np.float64)
        return (
            np.hstack([f, np.asarray(dilated_ppv_features(s), dtype=np.float64)])
            if self.use_dilated_kernels
            else f
        )

    def fit_series(self, series, y):
        return self.fit(self._featurize(series), y)

    def predict_series(self, series):
        return self.predict(self._featurize(series))

    def score_series(self, series, y):
        return self.score(self._featurize(series), y)
