# StromaCore `v0.1.2` Benchmark Summary

- **Zenodo DOI:** [`10.5281/zenodo.24572199`](https://doi.org/10.5281/zenodo.24572199)
- **Comparative Harness Peak RSS:** `241.7 MiB` (includes co-loaded Python baselines: `pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`)
- **Standalone Pure-Rust Engine Footprint:** `28.86 – 30.13 MiB` (~5x below the `150.0 MiB` budget)

## 1. Breakdown by Dataset

### [Tier I: Synthetic] Oblique+OOD+ACI

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `StromaCore` | `577.526` | `0.443` | `0.511` | `RMSE=0.264, OOD_RMSE=1.049, SeqRMSE=0.264, Cov=0.89, CRPS=0.150, ACI=21.97ms (98.0%)` |
| `XGBoost` | `94.883` | `0.355` | `0.387` | `RMSE=0.901, OOD_RMSE=1.412, SeqRMSE=0.901, Cov=0.90, CRPS=0.514, ACI=29.57ms (98.8%)` |
| `LightGBM` | `136.580` | `2.051` | `4.328` | `RMSE=1.001, OOD_RMSE=1.521, SeqRMSE=1.001, Cov=0.89, CRPS=0.558, ACI=23.32ms (91.9%)` |
| `CatBoost` | `154.424` | `0.706` | `1.236` | `RMSE=0.703, OOD_RMSE=1.151, SeqRMSE=0.703, Cov=0.90, CRPS=0.412, ACI=20.28ms (96.6%)` |
| `NGBoost` | `548.984` | `18.156` | `172.767` | `RMSE=2.568, OOD_RMSE=2.646, SeqRMSE=2.568, Cov=0.89, CRPS=1.556, ACI=20.55ms (53.1%)` |

### [Tier I: Synthetic] Born-ACI-Step

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `StromaCore (Born-ACI)` | `0.000` | `2.778` | `4.329` | `Cov=1.00, PerStep=0.0556ms (vs 817.349ms)` |

### [Tier II: Real-World] ENTSO-E-SpectralGap

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `StromaCore (FP-Gap)` | `0.000` | `0.028` | `0.059` | `DeltaE=3.3620, Tau=0.30` |

## 2. Breakdown by Model / Engine

### `StromaCore`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `577.526` | `0.443` | `0.511` | `RMSE=0.264, OOD_RMSE=1.049, SeqRMSE=0.264, Cov=0.89, CRPS=0.150, ACI=21.97ms (98.0%)` |

### `XGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `94.883` | `0.355` | `0.387` | `RMSE=0.901, OOD_RMSE=1.412, SeqRMSE=0.901, Cov=0.90, CRPS=0.514, ACI=29.57ms (98.8%)` |

### `LightGBM`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `136.580` | `2.051` | `4.328` | `RMSE=1.001, OOD_RMSE=1.521, SeqRMSE=1.001, Cov=0.89, CRPS=0.558, ACI=23.32ms (91.9%)` |

### `CatBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `154.424` | `0.706` | `1.236` | `RMSE=0.703, OOD_RMSE=1.151, SeqRMSE=0.703, Cov=0.90, CRPS=0.412, ACI=20.28ms (96.6%)` |

### `NGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `548.984` | `18.156` | `172.767` | `RMSE=2.568, OOD_RMSE=2.646, SeqRMSE=2.568, Cov=0.89, CRPS=1.556, ACI=20.55ms (53.1%)` |

### `StromaCore (Born-ACI)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Born-ACI-Step | `0.000` | `2.778` | `4.329` | `Cov=1.00, PerStep=0.0556ms (vs 817.349ms)` |

### `StromaCore (FP-Gap)`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier II: Real-World] ENTSO-E-SpectralGap | `0.000` | `0.028` | `0.059` | `DeltaE=3.3620, Tau=0.30` |

