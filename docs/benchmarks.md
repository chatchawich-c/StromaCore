# Benchmark Suites

Run `python3 benchmarks/run_benchmarks.py` to verify all 5 suites:

1. **Correlated / Oblique Tabular** (diagonal & XOR boundaries)
2. **OOD / Temporal Extrapolation** (continuous linear extrapolation beyond knots)
3. **Streaming Concept Drift** ($\mathcal{O}(1)$ microsecond `partial_fit_online`)
4. **Probabilistic Uncertainty** (closed-form CRPS & Online ACI coverage)
5. **1D Sensor / Time-Series** (backprop-free SSM + dilated PPV pooling)

Supported by **EU Erasmus+ CBHE ECO-WIND** (Grant No. `ERASMUS-EDU-2025-CBHE-101177220`).
