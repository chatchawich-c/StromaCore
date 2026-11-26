import numpy as np
from ._core import crps_gaussian

def rmse(y_true, y_pred) -> float:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))

def empirical_coverage(y_true, lower, upper) -> float:
    yt, lo, hi = np.asarray(y_true, dtype=float), np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))
