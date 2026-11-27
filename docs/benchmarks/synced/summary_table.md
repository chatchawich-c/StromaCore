# StromaCore `v0.1.2` Benchmark Summary

- **Peak RSS:** `30.13 MiB` (Budget `<= 150.0 MiB`)

| Suite | Engine | p50 (ms) | p99 (ms) | Metric |
| :--- | :--- | :--- | :--- | :--- |
| Oblique Tabular | `StromaCore` | `94.045` | `96.155` | `RMSE=0.131` |
| OOD Extrapolation | `StromaCore` | `94.045` | `96.155` | `OOD_RMSE=0.000` |
| Distributional + ACI (alpha=0.1) | `StromaCore` | `817.349` | `867.458` | `Cov=1.00, CRPS=0.089` |
| 1D Sensor Sequence | `StromaCore` | `51.228` | `52.796` | `SeqRMSE=0.002` |
| Oblique Tabular | `XGBoost` | `36.658` | `38.341` | `RMSE=1.245` |
| Oblique Tabular | `LightGBM` | `71.724` | `135.241` | `RMSE=1.684` |
| Oblique Tabular | `CatBoost` | `58.358` | `91.711` | `RMSE=1.029` |
| Oblique Tabular | `NGBoost` | `406.680` | `426.380` | `RMSE=3.826` |
