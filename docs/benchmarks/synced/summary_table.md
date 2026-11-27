# StromaCore `v0.1.2` Benchmark Summary

- **Peak RSS:** `188.8 MiB` (Budget `<= 150.0 MiB`)

| Suite | Engine | Fit (ms) | Infer p50 (ms) | Infer p99 (ms) | Metric (Accuracy / Error / Guarantee) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Oblique+OOD+ACI | `StromaCore (Solver-Proxy)` | `30.233` | `0.141` | `0.155` | `RMSE=0.517, OOD_RMSE=1.340, SeqRMSE=0.517, Cov=0.89, CRPS=0.283, ACI=30.05ms (99.5%)` |
| Oblique+OOD+ACI | `XGBoost` | `42.201` | `0.375` | `0.423` | `RMSE=0.901, OOD_RMSE=1.412, SeqRMSE=0.901, Cov=0.90, CRPS=0.514, ACI=40.69ms (99.1%)` |
| Oblique+OOD+ACI | `LightGBM` | `60.266` | `1.436` | `2.122` | `RMSE=1.001, OOD_RMSE=1.521, SeqRMSE=1.001, Cov=0.89, CRPS=0.558, ACI=32.89ms (95.8%)` |
| Oblique+OOD+ACI | `CatBoost` | `421.426` | `1.007` | `2.516` | `RMSE=0.703, OOD_RMSE=1.151, SeqRMSE=0.703, Cov=0.90, CRPS=0.412, ACI=43.05ms (97.7%)` |
