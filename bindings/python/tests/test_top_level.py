import numpy as np
import stromacore as sc


def test_top_level_api_end_to_end():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(90, 4))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.3 * X[:, 2] + 1.0

    reg = sc.StromaRegressor(n_estimators=25, monotone_constraints=[1, 0, 0, 0]).fit(X, y)
    pred = reg.predict(X)
    assert sc.rmse(y, pred) < 0.6
    assert reg.score(X, y) > 0.92
    assert reg.feature_importances_.shape == (4,)
    assert np.isclose(reg.feature_importances_.sum(), 1.0)
    g_part, t_part, r_part = reg.predict_decomposed(X)
    assert np.allclose(g_part + t_part + r_part, pred, atol=1e-6)
    assert "n_estimators" in reg.get_params()

    x_tr = np.linspace(0.0, 5.0, 80).reshape(-1, 1)
    x_te = np.linspace(6.0, 10.0, 25).reshape(-1, 1)
    m_ood = sc.StromaRegressor(n_estimators=25, global_basis=True, monotone_constraints=[1]).fit(
        x_tr, 2.5 * x_tr[:, 0] + 1.0
    )
    assert sc.rmse(2.5 * x_te[:, 0] + 1.0, m_ood.predict(x_te)) < 0.25
    assert np.all(m_ood.ood_score(x_te) > 0.0)

    dist = sc.StromaDistributional(dist="gaussian", n_estimators=25, alpha=0.1).fit(X, y)
    mu, sd = dist.predict_dist(X)
    lo, hi = dist.predict_interval(X)
    assert np.all(sd > 0.0) and sc.empirical_coverage(y, lo, hi) >= 0.75

    y_bin = (X[:, 0] + X[:, 1] > 0).astype(float)
    clf = sc.StromaClassifier(n_estimators=20).fit(X, y_bin)
    proba = clf.predict_proba(X)
    assert proba.shape == (90, 2) and np.allclose(proba.sum(axis=1), 1.0)
    assert clf.score(X, y_bin) >= 0.85
    assert clf.predict_classes(X).dtype == np.int64

    sig = np.sin(np.linspace(0, 12, 80), dtype=np.float32)
    ssm_feat = np.asarray(sc.ssm_transform(sig))
    ppv_feat = np.asarray(sc.dilated_ppv_features(sig, dilation=1, window=16))
    assert ssm_feat.shape == (80, 16) and ppv_feat.shape == (80, 84)

    fc = sc.StromaForecaster(n_estimators=15, use_dilated_kernels=False).fit_series(sig, sig.astype(float))
    assert fc.predict_series(sig).shape == (80,)
    assert fc.score_series(sig, sig.astype(float)) > 0.90
    assert sc.crps_gaussian(0.0, 1.0, 0.0) > 0.0
    cal_lo, cal_hi = sc.online_aci_calibrate(y, mu, sd, alpha=0.1, gamma=0.02)
    assert len(cal_lo) == len(y) == len(cal_hi)
