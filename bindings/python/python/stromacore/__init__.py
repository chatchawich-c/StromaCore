from importlib.metadata import PackageNotFoundError, version
from . import _core
from ._core import (
    StromaModelCore,
    crps_gaussian,
    dilated_ppv_features,
    emit_lean4,
    emit_smt2,
    online_aci_calibrate,
    ssm_transform,
    born_weibull_pdf,
    born_weibull_cdf,
    born_weibull_quantile,
    born_aci_step,
    fp_spectral_gap,
    fast_theil_sen,
)
from .estimators import StromaClassifier, StromaDistributional, StromaForecaster, StromaRegressor, fit_stroma
from .metrics import empirical_coverage, rmse

try:
    __version__ = version("stromacore")
except PackageNotFoundError:
    __version__ = _core.__version__

__all__ = [
    "__version__", "StromaModelCore", "StromaRegressor", "StromaDistributional",
    "StromaForecaster", "StromaClassifier", "fit_stroma", "ssm_transform",
    "dilated_ppv_features", "crps_gaussian", "online_aci_calibrate", "rmse", "empirical_coverage",
    "emit_smt2", "emit_lean4",
    "born_weibull_pdf", "born_weibull_cdf", "born_weibull_quantile",
    "born_aci_step", "fp_spectral_gap", "fast_theil_sen",
]
