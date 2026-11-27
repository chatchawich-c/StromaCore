# Benchmark Suites

Run `python3 benchmarks/run_benchmarks.py` to verify all 5 suites (`StromaCore v0.1.2`, macOS x86_64):

| Suite | Metric | StromaCore v0.1.2 | Baseline (`NumPy-Ridge`) |
| :--- | :--- | :--- | :--- |
| 1. **Correlated / Oblique Tabular** | `ObliqueRMSE` ($R^2$) | `0.352` (`0.993`) | `5.182` |
| 2. **OOD / Temporal Extrapolation** | `OOD_RMSE` | `0.000` | `0.000` |
| 3. **Streaming Concept Drift** | `Online` ($\mathcal{O}(1)$ RLS) | `5.4 µs/step` | — |
| 4. **Probabilistic Uncertainty** | `Cov` ($\alpha=0.1$) / `CRPS` | `0.96` / `0.193` | — |
| 5. **1D Sensor / Time-Series** | `SeqRMSE` (SSM + PPV) | `0.002` | — |
| **Footprint** | Peak RSS / Stripped Wheel | `28.2 MiB` / `278.8 KiB` | — |

Supported by **EU Erasmus+ CBHE ECO-WIND** (Grant No. `ERASMUS-EDU-2025-CBHE-101177220`).
