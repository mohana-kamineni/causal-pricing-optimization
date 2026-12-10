import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.sparse as sp
import statsmodels.api as sm
import doubleml as dml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


def test_numpy_and_pandas_smoke():
    rng = np.random.default_rng(123)
    arr = rng.normal(0.0, 1.0, size=(50, 3))
    df = pd.DataFrame(arr, columns=["a", "b", "c"])
    assert df.shape == (50, 3)
    assert np.isfinite(arr.mean())


def test_sklearn_regression_and_group_kfold_smoke():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 4))
    groups = np.repeat(np.arange(10), 6)
    y = 2.0 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.1, size=60)
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X, y, groups=groups))
    assert len(splits) == 5
    for tr, te in splits:
        assert set(groups[tr]).isdisjoint(set(groups[te]))
    ridge = Ridge(alpha=1.0).fit(X[splits[0][0]], y[splits[0][0]])
    hgb = HistGradientBoostingRegressor(max_depth=3, max_iter=20, random_state=42).fit(X, y)
    assert ridge.predict(X[splits[0][1]]).shape == (len(splits[0][1]),)
    assert hgb.predict(X).shape == (60,)


def test_statsmodels_cluster_ols_smoke():
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(12), 10)
    x = rng.normal(size=120)
    y = 1.5 + 2.0 * x + rng.normal(scale=0.3, size=120)
    X_mat = sm.add_constant(x)
    fit = sm.OLS(y, X_mat).fit(cov_type="cluster", cov_kwds={"groups": groups})
    assert np.isfinite(fit.params[1])
    assert fit.bse[1] > 0.0


def test_doubleml_plr_and_external_splits_smoke():
    rng = np.random.default_rng(99)
    n_clusters = 10
    per_cluster = 12
    n = n_clusters * per_cluster
    cluster_id = np.repeat(np.arange(n_clusters), per_cluster)
    X1 = rng.normal(size=n)
    X2 = rng.normal(size=n)
    d = 0.5 * X1 + rng.normal(scale=0.5, size=n)
    y = -1.5 * d + 0.8 * X2 + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"y": y, "d": d, "x1": X1, "x2": X2, "cluster": cluster_id})

    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=["x1", "x2"], cluster_cols="cluster")
    plr_default = dml.DoubleMLPLR(
        dml_data, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=5, n_rep=1
    )
    plr_default.fit()
    assert np.isfinite(plr_default.coef[0])
    assert plr_default.se[0] > 0.0

    gkf = GroupKFold(n_splits=5)
    obs_splits = []
    cluster_splits = []
    for tr_idx, te_idx in gkf.split(df[["x1", "x2"]], df["y"], groups=df["cluster"]):
        obs_splits.append((tr_idx, te_idx))
        tr_clusters = np.unique(df["cluster"].to_numpy()[tr_idx])
        te_clusters = np.unique(df["cluster"].to_numpy()[te_idx])
        cluster_splits.append(([tr_clusters], [te_clusters]))

    plr_ext = dml.DoubleMLPLR(
        dml_data, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0),
        n_folds=5, n_rep=1, draw_sample_splitting=False,
    )
    plr_ext.set_sample_splitting(all_smpls=[obs_splits], all_smpls_cluster=[cluster_splits])
    plr_ext.fit()
    assert np.isfinite(plr_ext.coef[0])
    assert plr_ext.se[0] > 0.0


def test_scipy_milp_highs_binary_sparse_smoke():
    c = -np.array([10.0, 14.0, 12.0])
    A = sp.csc_matrix([[2.0, 4.0, 3.0]])
    constraints = opt.LinearConstraint(A, lb=-np.inf, ub=[5.0])
    bounds = opt.Bounds(lb=0.0, ub=1.0)
    integrality = np.ones(3, dtype=int)
    res = opt.milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": 5.0, "mip_rel_gap": 1e-4, "presolve": True},
    )
    assert res.status == 0
    assert res.success is True
    assert np.allclose(res.x, [1.0, 0.0, 1.0])
    assert np.isclose(-res.fun, 22.0)
    assert res.mip_gap <= 1e-4
    assert np.isfinite(res.mip_dual_bound)
