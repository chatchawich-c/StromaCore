# StromaCore `v0.1.2` Benchmark Summary

- **Zenodo DOI:** [`10.5281/zenodo.24572199`](https://doi.org/10.5281/zenodo.24572199)
- **Comparative Harness Peak RSS:** `241.8 MiB` (includes co-loaded Python baselines: `pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`)
- **Standalone Pure-Rust Engine Footprint:** `28.86 – 30.13 MiB` (~5x below the `150.0 MiB` budget)

## 1. Breakdown by Dataset

### [Tier I: Synthetic] Oblique+OOD+ACI

| Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| `StromaCore` | `587.245` | `0.411` | `0.440` | `RMSE=0.264, OOD_RMSE=1.049, SeqRMSE=0.264, Cov=0.89, CRPS=0.150, ACI=30.21ms (98.7%)` |
| `XGBoost` | `59.007` | `0.448` | `15.342` | `RMSE=0.901, OOD_RMSE=1.412, SeqRMSE=0.901, Cov=0.90, CRPS=0.514, ACI=29.03ms (98.5%)` |
| `LightGBM` | `188.485` | `1.422` | `13.765` | `RMSE=1.001, OOD_RMSE=1.521, SeqRMSE=1.001, Cov=0.89, CRPS=0.558, ACI=22.53ms (94.1%)` |
| `CatBoost` | `178.527` | `0.515` | `0.859` | `RMSE=0.703, OOD_RMSE=1.151, SeqRMSE=0.703, Cov=0.90, CRPS=0.412, ACI=20.52ms (97.6%)` |
| `NGBoost` | `860.883` | `17.784` | `21.345` | `RMSE=2.568, OOD_RMSE=2.646, SeqRMSE=2.568, Cov=0.89, CRPS=1.556, ACI=25.19ms (58.6%)` |

## 2. Breakdown by Model / Engine

### `StromaCore`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `587.245` | `0.411` | `0.440` | `RMSE=0.264, OOD_RMSE=1.049, SeqRMSE=0.264, Cov=0.89, CRPS=0.150, ACI=30.21ms (98.7%)` |

### `XGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `59.007` | `0.448` | `15.342` | `RMSE=0.901, OOD_RMSE=1.412, SeqRMSE=0.901, Cov=0.90, CRPS=0.514, ACI=29.03ms (98.5%)` |

### `LightGBM`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `188.485` | `1.422` | `13.765` | `RMSE=1.001, OOD_RMSE=1.521, SeqRMSE=1.001, Cov=0.89, CRPS=0.558, ACI=22.53ms (94.1%)` |

### `CatBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `178.527` | `0.515` | `0.859` | `RMSE=0.703, OOD_RMSE=1.151, SeqRMSE=0.703, Cov=0.90, CRPS=0.412, ACI=20.52ms (97.6%)` |

### `NGBoost`

| Dataset / Suite | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `860.883` | `17.784` | `21.345` | `RMSE=2.568, OOD_RMSE=2.646, SeqRMSE=2.568, Cov=0.89, CRPS=1.556, ACI=25.19ms (58.6%)` |

