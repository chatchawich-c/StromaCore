import resource, time
import numpy as np
import stromacore as sc


def _try_baselines(X_tr, y_tr, X_te, x_ood_tr, y_ood_tr, x_ood_te):
    rows = []
    X1_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    X1_te = np.column_stack([np.ones(len(X_te)), X_te])
    w_id = np.linalg.solve(X1_tr.T @ X1_tr + 1e-3 * np.eye(X1_tr.shape[1]), X1_tr.T @ y_tr)
    xo_tr = np.column_stack([np.ones(len(x_ood_tr)), x_ood_tr])
    xo_te = np.column_stack([np.ones(len(x_ood_te)), x_ood_te])
    w_od = np.linalg.solve(xo_tr.T @ xo_tr + 1e-3 * np.eye(xo_tr.shape[1]), xo_tr.T @ y_ood_tr)
    rows.append(("NumPy-Ridge", sc.rmse(y_tr[: len(X_te)], X1_te @ w_id), sc.rmse(2.5 * x_ood_te[:, 0] + 1.0, xo_te @ w_od)))

    for name, mod_name in [("XGBoost", "xgboost"), ("LightGBM", "lightgbm")]:
        try:
            mod = __import__(mod_name)
            cls = mod.XGBRegressor if mod_name == "xgboost" else mod.LGBMRegressor
            kw = {"n_estimators": 60, "max_depth": 4, "learning_rate": 0.1, "verbosity": 0} if mod_name == "xgboost" else {"n_estimators": 60, "max_depth": 4, "learning_rate": 0.1, "verbose": -1}
            m_id = cls(**kw).fit(X_tr, y_tr)
            m_od = cls(**kw).fit(x_ood_tr, y_ood_tr)
            rows.append((name, sc.rmse(y_tr[: len(X_te)], m_id.predict(X_te)), sc.rmse(2.5 * x_ood_te[:, 0] + 1.0, m_od.predict(x_ood_te))))
        except Exception:
            pass
    return rows


def main():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(300, 6))
    y = 3.0 * (X[:, 0] - X[:, 1]) + 1.5 * (X[:, 2] * X[:, 3] > 0) - 0.8 * X[:, 4]
    m1 = sc.StromaRegressor(n_estimators=40, depth=4, max_oblique_nnz=3).fit(X[:220], y[:220])
    rmse_obl = sc.rmse(y[220:], m1.predict(X[220:]))
    r2_obl = m1.score(X[220:], y[220:])

    x_tr = np.linspace(0.0, 5.0, 120).reshape(-1, 1)
    x_te = np.linspace(6.0, 10.0, 40).reshape(-1, 1)
    y_tr_ood = 2.5 * x_tr[:, 0] + 1.0
    y_te_ood = 2.5 * x_te[:, 0] + 1.0
    m2 = sc.StromaRegressor(n_estimators=30, global_basis=True, monotone_constraints=[1]).fit(x_tr, y_tr_ood)
    rmse_ood = sc.rmse(y_te_ood, m2.predict(x_te))

    t0 = time.perf_counter()
    for i in range(200):
        m1.partial_fit_online(X[i % 220], float(y[i % 220] + 2.0))
    us_per_step = ((time.perf_counter() - t0) / 200.0) * 1e6

    md = sc.StromaDistributional(n_estimators=35, alpha=0.1).fit(X[:220], y[:220])
    mu, sd = md.predict_dist(X[220:])
    lo, hi = md.predict_interval(X[220:])
    cov = sc.empirical_coverage(y[220:], lo, hi)
    crps = float(np.mean([sc.crps_gaussian(m, s, yt) for m, s, yt in zip(mu, sd, y[220:])]))

    sig = np.cos(np.linspace(0, 20, 200), dtype=np.float32)
    mf = sc.StromaForecaster(n_estimators=20, use_dilated_kernels=True).fit_series(sig, sig.astype(float))
    rmse_seq = sc.rmse(sig.astype(float), mf.predict_series(sig))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    print(
        f"BENCH_OK | ObliqueRMSE={rmse_obl:.3f} (R2={r2_obl:.3f}) | OOD_RMSE={rmse_ood:.3f} | "
        f"Online={us_per_step:.1f}us/step | Cov={cov:.2f} | CRPS={crps:.3f} | "
        f"SeqRMSE={rmse_seq:.3f} | RSS={rss:.1f}MiB"
    )
    for name, b_id, b_ood in _try_baselines(X[:220], y[:220], X[220:], x_tr, y_tr_ood, x_te):
        print(f"BASELINE | {name:<12} | ObliqueRMSE={b_id:.3f} | OOD_RMSE={b_ood:.3f}")


if __name__ == "__main__":
    main()
