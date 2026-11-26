import time, resource
import numpy as np
import stromacore as sc

def main():
    rng = np.random.default_rng(123)
    # 1. Oblique / Correlated Tabular
    X = rng.normal(size=(300, 6))
    y = 3.0 * (X[:, 0] - X[:, 1]) + 1.5 * (X[:, 2] * X[:, 3] > 0) - 0.8 * X[:, 4]
    m1 = sc.StromaRegressor(n_estimators=40, depth=4, max_oblique_nnz=3).fit(X[:220], y[:220])
    rmse_obl = sc.rmse(y[220:], m1.predict(X[220:]))

    # 2. OOD / Temporal Extrapolation (train x in [0, 5], test x in [6, 10])
    x_tr = np.linspace(0.0, 5.0, 120).reshape(-1, 1)
    x_te = np.linspace(6.0, 10.0, 40).reshape(-1, 1)
    m2 = sc.StromaRegressor(n_estimators=30, global_basis=True, monotone_constraints=[1]).fit(x_tr, 2.5 * x_tr[:, 0] + 1.0)
    p_ood = m2.predict(x_te)
    rmse_ood = sc.rmse(2.5 * x_te[:, 0] + 1.0, p_ood)

    # 3. Streaming Concept Drift (O(1) Online RLS latency)
    t0 = time.perf_counter()
    for i in range(200):
        m1.partial_fit_online(X[i % 220], float(y[i % 220] + 2.0))
    us_per_step = ((time.perf_counter() - t0) / 200.0) * 1e6

    # 4. Probabilistic Uncertainty (CRPS & Coverage)
    md = sc.StromaDistributional(n_estimators=35, alpha=0.1).fit(X[:220], y[:220])
    mu, sd = md.predict_dist(X[220:])
    lo, hi = md.predict_interval(X[220:])
    cov = sc.empirical_coverage(y[220:], lo, hi)
    crps = float(np.mean([sc.crps_gaussian(m, s, yt) for m, s, yt in zip(mu, sd, y[220:])]))

    # 5. 1D Sensor / Time-Series
    sig = np.cos(np.linspace(0, 20, 200), dtype=np.float32)
    mf = sc.StromaForecaster(n_estimators=20, use_dilated_kernels=True).fit_series(sig, sig.astype(float))
    rmse_seq = sc.rmse(sig.astype(float), mf.predict_series(sig))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"BENCH_OK | ObliqueRMSE={rmse_obl:.3f} | OOD_RMSE={rmse_ood:.3f} | Online={us_per_step:.1f}us/step | Cov={cov:.2f} | CRPS={crps:.3f} | SeqRMSE={rmse_seq:.3f} | RSS={rss:.1f}MiB")

if __name__ == "__main__":
    main()
