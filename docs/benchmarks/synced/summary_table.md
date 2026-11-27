# StromaCore `v0.1.2` Benchmark Summary

- **Peak RSS:** `241.8 MiB` (Budget `<= 150.0 MiB`)

| Suite | Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| [Tier I: Synthetic] Oblique+OOD+ACI | `StromaCore` | `587.245` | `0.411` | `0.440` | `RMSE=0.264, OOD_RMSE=1.049, SeqRMSE=0.264, Cov=0.89, CRPS=0.150, ACI=30.21ms (98.7%)` |
| [Tier I: Synthetic] Oblique+OOD+ACI | `XGBoost` | `59.007` | `0.448` | `15.342` | `RMSE=0.901, OOD_RMSE=1.412, SeqRMSE=0.901, Cov=0.90, CRPS=0.514, ACI=29.03ms (98.5%)` |
| [Tier I: Synthetic] Oblique+OOD+ACI | `LightGBM` | `188.485` | `1.422` | `13.765` | `RMSE=1.001, OOD_RMSE=1.521, SeqRMSE=1.001, Cov=0.89, CRPS=0.558, ACI=22.53ms (94.1%)` |
| [Tier I: Synthetic] Oblique+OOD+ACI | `CatBoost` | `178.527` | `0.515` | `0.859` | `RMSE=0.703, OOD_RMSE=1.151, SeqRMSE=0.703, Cov=0.90, CRPS=0.412, ACI=20.52ms (97.6%)` |
| [Tier I: Synthetic] Oblique+OOD+ACI | `NGBoost` | `860.883` | `17.784` | `21.345` | `RMSE=2.568, OOD_RMSE=2.646, SeqRMSE=2.568, Cov=0.89, CRPS=1.556, ACI=25.19ms (58.6%)` |
