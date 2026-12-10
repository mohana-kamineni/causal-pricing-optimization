"""Deterministic verification tests for Stage 2A causal elasticity estimators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from causal_pricing.config import load_dgp_config, load_estimators_config
from causal_pricing.dgp import HistoricalAccessiblePanel, simulate_replication
from causal_pricing.estimation import (
    DML_CONTINUOUS_FEATURES,
    FORBIDDEN_ESTIMATOR_COLUMNS,
    OLS_ADJUSTED_CONTINUOUS_FEATURES,
    SegmentEstimationFrame,
    aggregate_repeated_dml_inference,
    cluster_robust_variance_partialling_out,
    compute_marginal_t_ci,
    fit_adjusted_ols,
    fit_doubleml_plr,
    fit_manual_dml,
    fit_naive_ols,
    generate_repeated_market_splits,
    prepare_segment_estimation_frame,
    restrict_to_economic_range,
    select_full_rank_nuisance_matrix,
)
from causal_pricing.estimation.boundaries import PRODUCT_COL
from causal_pricing.estimation.dml_fallback import build_hgb_nuisance_pipeline


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dev_cfg():
    return load_dgp_config(REPO_ROOT / "configs" / "dgp_dev.yaml")


@pytest.fixture(scope="module")
def est_cfg():
    return load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")


@pytest.fixture(scope="module")
def dev_s3_bundle(dev_cfg):
    return simulate_replication(dev_cfg, "S3", 0)


def test_feature_allowlist_and_boundary_exclusions(dev_s3_bundle):
    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="hist")
    expected_cols = {
        "product_id",
        "market_id",
        "segment_id",
        "week",
        "log_sales",
        "log_discount_treat",
        *DML_CONTINUOUS_FEATURES,
    }
    assert set(frame.df.columns) == expected_cols
    assert FORBIDDEN_ESTIMATOR_COLUMNS.isdisjoint(frame.df.columns)
    # No unseen market_id dummy columns in DML continuous feature list
    assert not any(col.startswith("market_") or col == "market_id" for col in DML_CONTINUOUS_FEATURES)


def test_estimation_window_enforcement(dev_s3_bundle, dev_cfg):
    f_hist = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="hist")
    f_train = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="train")
    assert f_hist.df["week"].max() == dev_cfg.panel.t_hist
    assert f_train.df["week"].max() == dev_cfg.panel.t_train

    with pytest.raises(ValueError, match="Unsupported estimation_window"):
        prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="future")


def test_market_disjoint_oof_coverage_and_distinct_splits(dev_s3_bundle):
    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="hist")
    splits = generate_repeated_market_splits(frame.clusters, n_folds=5, n_rep=3, seed=20261206)
    splits_again = generate_repeated_market_splits(frame.clusters, n_folds=5, n_rep=3, seed=20261206)
    assert splits.manifest_hash == splits_again.manifest_hash

    signatures = []
    for r in range(3):
        seen_test_obs = []
        held_out_clusters_rep = []
        for (tr_obs, te_obs), (tr_clu, te_clu) in zip(splits.all_smpls[r], splits.all_smpls_cluster[r]):
            tr_c_set = set(int(x) for x in tr_clu[0])
            te_c_set = set(int(x) for x in te_clu[0])
            assert tr_c_set.isdisjoint(te_c_set)
            assert set(frame.clusters[tr_obs]) == tr_c_set
            assert set(frame.clusters[te_obs]) == te_c_set
            seen_test_obs.extend(te_obs.tolist())
            held_out_clusters_rep.append(tuple(sorted(te_c_set)))
        # Complete exact OOF coverage per repetition
        assert sorted(seen_test_obs) == list(range(len(frame.df)))
        signatures.append(tuple(sorted(held_out_clusters_rep)))

    # Repeated splits must be genuinely distinct
    assert len(set(signatures)) == 3


def test_fold_local_preprocessing_excludes_heldout_categories(est_cfg):
    pipe = build_hgb_nuisance_pipeline(
        n_continuous=len(DML_CONTINUOUS_FEATURES),
        product_col_idx=len(DML_CONTINUOUS_FEATURES),
        cfg=est_cfg,
        random_state=42,
    )
    rng = np.random.default_rng(1)
    # Training fold sees only product_id in {0, 1}; held-out fold has product_id=2
    X_train = np.column_stack([rng.normal(size=(80, len(DML_CONTINUOUS_FEATURES))), np.repeat([0, 1], 40)])
    y_train = rng.normal(size=80)
    X_test = np.column_stack([rng.normal(size=(10, len(DML_CONTINUOUS_FEATURES))), np.full(10, 2)])
    pipe.fit(X_train, y_train)
    ohe = pipe.named_steps["prep"].named_transformers_["prod_ohe"]
    assert list(ohe.categories_[0]) == [0, 1]
    preds = pipe.predict(X_test)
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))


def test_ols_exact_recovery_against_statsmodels_analytical_toy(est_cfg):
    rng = np.random.default_rng(77)
    n_clusters = 10
    per_cluster = 25
    n = n_clusters * per_cluster
    clusters = np.repeat(np.arange(n_clusters), per_cluster)
    prod = np.tile(np.arange(5), n // 5)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    d = -0.08 + 0.03 * x1 + rng.normal(scale=0.04, size=n)
    y = 3.0 - 2.4 * d + 0.5 * x1 - 0.3 * x2 + 0.2 * (prod == 1) + rng.normal(scale=0.05, size=n)

    df = pd.DataFrame(
        {
            "product_id": prod,
            "market_id": clusters,
            "segment_id": 1,
            "week": np.arange(1, n + 1),
            "log_sales": y,
            "log_discount_treat": d,
            **{c: (x1 if i == 0 else (x2 if i == 1 else rng.normal(size=n))) for i, c in enumerate(DML_CONTINUOUS_FEATURES)},
        }
    )
    frame = SegmentEstimationFrame(segment_id=1, df=df, max_week=n, n_clusters=n_clusters)

    naive_est = fit_naive_ols(frame, est_cfg)
    sm_naive = sm.OLS(y, sm.add_constant(d)).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    assert abs(naive_est.theta_hat - float(sm_naive.params[1])) < 1e-12
    assert abs(naive_est.se_cr - float(sm_naive.bse[1])) < 1e-12

    adj_est = fit_adjusted_ols(frame, est_cfg)
    X_sm = pd.concat(
        [
            pd.Series(d, name="d"),
            df[[c for c in DML_CONTINUOUS_FEATURES if not c.startswith("prod_")]],
            pd.get_dummies(df["product_id"], prefix="prod", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    sm_adj = sm.OLS(y, sm.add_constant(X_sm)).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    assert abs(adj_est.theta_hat - float(sm_adj.params["d"])) < 1e-11
    assert abs(adj_est.se_cr - float(sm_adj.bse["d"])) < 1e-11
    assert abs(adj_est.theta_hat - (-2.4)) < 0.25


def test_dml_residualisation_score_and_doubleml_manual_equivalence(dev_s3_bundle, est_cfg):
    # 1. Hand-calculable 4-cluster Robinson score check
    y_toy = np.array([1.0, 3.0, 2.0, 4.0])
    d_toy = np.array([0.0, 2.0, 1.0, 3.0])
    l_hat = np.array([1.0, 1.0, 2.0, 2.0])
    m_hat = np.array([0.0, 1.0, 1.0, 2.0])
    # v = [0, 1, 0, 1], u = [0, 2, 0, 2] -> exact slope = 2.0
    from causal_pricing.estimation.dml_fallback import _solve_clustered_partialling_out_fold_weighted

    obs_folds = [(np.array([2, 3]), np.array([0, 1])), (np.array([0, 1]), np.array([2, 3]))]
    clu_folds = [([np.array([2, 3])], [np.array([0, 1])]), ([np.array([0, 1])], [np.array([2, 3])])]
    theta_toy = _solve_clustered_partialling_out_fold_weighted(y_toy, d_toy, l_hat, m_hat, obs_folds, clu_folds)
    assert abs(theta_toy - 2.0) < 1e-14

    # 2. Full DoubleML vs Manual DML equivalence under identical splits & nuisance predictions
    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="hist")
    splits = generate_repeated_market_splits(frame.clusters, n_folds=5, n_rep=3, seed=20261206)

    est_dml, l_preds, m_preds, rep_thetas_dml = fit_doubleml_plr(
        frame, est_cfg, seed=20261206, splits=splits
    )
    est_manual_ext, _, _, rep_thetas_manual = fit_manual_dml(
        frame,
        est_cfg,
        seed=20261206,
        splits=splits,
        external_l_preds=l_preds,
        external_m_preds=m_preds,
    )
    assert est_dml.status == "ok" and est_manual_ext.status == "ok"
    assert abs(est_dml.theta_hat - est_manual_ext.theta_hat) <= 1e-8
    assert abs(est_dml.se_cr - est_manual_ext.se_cr) <= 1e-8
    assert np.max(np.abs(np.array(rep_thetas_dml) - np.array(rep_thetas_manual))) <= 1e-8

    # Also test standalone manual fit with identical HGB seed & splits
    est_manual_own, _, _, _ = fit_manual_dml(frame, est_cfg, seed=20261206, splits=splits)
    assert abs(est_dml.theta_hat - est_manual_own.theta_hat) <= 1e-8


def test_cluster_inference_df_and_unmodified_ci_preservation(est_cfg):
    # Analytical cluster sandwich variance check (G=4 equal clusters, score residuals)
    v = np.array([1.0, -1.0, 2.0, -2.0, 1.0, 1.0, -1.0, -1.0])
    psi = np.array([0.2, -0.2, 0.1, -0.1, 0.3, -0.1, 0.1, -0.3])
    clu = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    # Cluster sums S_g: g0=0.4, g1=0.4, g2=0.2, g3=0.2 => sum S^2 = 0.40; J = sum v^2 = 14
    # Var = (4/3) * 0.40 / 196
    expected_var = (4.0 / 3.0) * 0.40 / (14.0**2)
    got_var = cluster_robust_variance_partialling_out(v, psi, clu, df_adjustment=1.0)
    assert abs(got_var - expected_var) < 1e-14

    # Repeated Def. 3.3 aggregation check
    med_theta, med_se = aggregate_repeated_dml_inference([-2.0, -2.2, -2.1], [0.04, 0.09, 0.01])
    # median theta = -2.1; vars + (theta - med)^2 = [0.05, 0.10, 0.01] => median = 0.05
    assert abs(med_theta - (-2.1)) < 1e-14
    assert abs(med_se - np.sqrt(0.05)) < 1e-14

    # Dev (G=10 -> df=9) vs Main (G=20 -> df=19) degrees of freedom
    lo_10, hi_10, df_10 = compute_marginal_t_ci(-2.0, 0.1, n_clusters=10, alpha=0.05)
    lo_20, hi_20, df_20 = compute_marginal_t_ci(-2.0, 0.1, n_clusters=20, alpha=0.05)
    assert df_10 == 9 and df_20 == 19
    assert (hi_10 - lo_10) > (hi_20 - lo_20)
    assert abs(hi_10 - (-2.0 + stats.t.ppf(0.975, df=9) * 0.1)) < 1e-12

    # Unmodified CI preservation vs downstream economic restriction (empty intersection)
    econ_pos = restrict_to_economic_range(theta_hat=0.35, ci_low=0.10, ci_high=0.60, bounds=est_cfg.economic_bounds)
    assert econ_pos.empty_econ_intersection is True
    assert econ_pos.econ_sign_violation is True
    assert econ_pos.econ_clipped_point is True
    assert econ_pos.econ_ci_low == -0.05 and econ_pos.econ_ci_high == -0.05


def test_determinism_segment_alignment_and_future_perturbation_invariance(dev_s3_bundle, dev_cfg, est_cfg):
    from dataclasses import replace

    f1 = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=3, estimation_window="train")
    est_a, _, _, _ = fit_doubleml_plr(f1, est_cfg, seed=20261206)
    est_b, _, _, _ = fit_doubleml_plr(f1, est_cfg, seed=20261206)
    assert replace(est_a, elapsed_sec=0.0) == replace(est_b, elapsed_sec=0.0)
    assert est_a.segment_id == 3
    assert int(dev_s3_bundle.ground_truth.segment_estimands.loc[
        dev_s3_bundle.ground_truth.segment_estimands["segment_id"] == 3, "segment_id"
    ].iloc[0]) == 3

    # Perturb validation/future weeks (> t_train) in panel and confirm train-window estimates stay bit-identical
    perturbed_df = dev_s3_bundle.historical.df.copy()
    mask_val = perturbed_df["week"] > dev_cfg.panel.t_train
    perturbed_df.loc[mask_val, "log_sales"] += 50.0
    perturbed_df.loc[mask_val, "log_discount_treat"] = -0.19
    perturbed_panel = HistoricalAccessiblePanel(
        df=perturbed_df, t_hist=dev_cfg.panel.t_hist, t_train=dev_cfg.panel.t_train
    )
    f_pert = prepare_segment_estimation_frame(perturbed_panel, segment_id=3, estimation_window="train")
    est_pert, _, _, _ = fit_doubleml_plr(f_pert, est_cfg, seed=20261206)
    assert est_pert.theta_hat == est_a.theta_hat
    assert est_pert.se_cr == est_a.se_cr
    assert est_pert.split_manifest_hash == est_a.split_manifest_hash


def test_explicit_failure_handling_for_degenerate_treatment_and_few_clusters(dev_s3_bundle, est_cfg):
    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="hist")

    # Constant treatment -> degenerate variance failure
    deg_df = frame.df.copy()
    deg_df["log_discount_treat"] = -0.05
    deg_frame = SegmentEstimationFrame(segment_id=1, df=deg_df, max_week=frame.max_week, n_clusters=frame.n_clusters)
    for fn in (fit_naive_ols, fit_adjusted_ols):
        res = fn(deg_frame, est_cfg)
        assert res.status == "failed_degenerate_treatment"
        assert np.isnan(res.theta_hat)
    res_dml, _, _, _ = fit_doubleml_plr(deg_frame, est_cfg, seed=1)
    assert res_dml.status == "failed_degenerate_treatment"
    res_man, _, _, _ = fit_manual_dml(deg_frame, est_cfg, seed=1)
    assert res_man.status == "failed_degenerate_treatment"

    # Too few clusters (< n_folds)
    few_df = frame.df.loc[frame.df["market_id"] < 3].copy()
    few_frame = SegmentEstimationFrame(segment_id=1, df=few_df, max_week=frame.max_week, n_clusters=3)
    res_few, _, _, _ = fit_doubleml_plr(few_frame, est_cfg, seed=1)
    assert res_few.status == "failed_insufficient_clusters"


def test_doubleml_native_vs_registered_se_decomposition(dev_s3_bundle, est_cfg):
    """Independently verify DoubleML native all_se vs registered finite-cluster Def 3.3 SE."""
    import doubleml as dml
    from causal_pricing.estimation.boundaries import CLUSTER_COL, OUTCOME_COL, PRODUCT_COL, TREATMENT_COL

    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="hist")
    splits = generate_repeated_market_splits(frame.clusters, n_folds=5, n_rep=3, seed=20261206)
    est_m3, l_preds, m_preds, rep_thetas = fit_doubleml_plr(frame, est_cfg, seed=20261206, splits=splits)

    x_cols = list(DML_CONTINUOUS_FEATURES) + [PRODUCT_COL]
    dml_data = dml.DoubleMLData(frame.df, y_col=OUTCOME_COL, d_cols=TREATMENT_COL, x_cols=x_cols, cluster_cols=CLUSTER_COL)
    plr = dml.DoubleMLPLR(
        dml_data,
        ml_l=build_hgb_nuisance_pipeline(len(DML_CONTINUOUS_FEATURES), len(DML_CONTINUOUS_FEATURES), est_cfg, 20261206),
        ml_m=build_hgb_nuisance_pipeline(len(DML_CONTINUOUS_FEATURES), len(DML_CONTINUOUS_FEATURES), est_cfg, 20261206),
        n_folds=5, n_rep=3, score="partialling out", draw_sample_splitting=False,
    )
    plr.set_sample_splitting(all_smpls=splits.all_smpls, all_smpls_cluster=splits.all_smpls_cluster)
    plr.fit(n_jobs_cv=1, store_predictions=False, external_predictions={TREATMENT_COL: {"ml_l": l_preds, "ml_m": m_preds}})

    y, d, clusters = frame.y, frame.d, frame.clusters
    G = frame.n_clusters
    reg_vars = []
    for r in range(3):
        v_hat = d - m_preds[:, r]
        psi_r = (y - l_preds[:, r]) - rep_thetas[r] * v_hat
        j_hat = float(np.sum(v_hat**2))
        _, inv = np.unique(clusters, return_inverse=True)
        s_g = np.bincount(inv, weights=v_hat * psi_r)
        se_asymp = float(np.sqrt(np.sum(s_g**2) / (j_hat**2)))
        assert abs(float(plr.all_se[0, r]) - se_asymp) < 1e-12
        var_cr = cluster_robust_variance_partialling_out(v_hat, psi_r, clusters, df_adjustment=1.0)
        assert abs(np.sqrt(var_cr) / float(plr.all_se[0, r]) - np.sqrt(G / (G - 1.0))) < 1e-12
        reg_vars.append(var_cr)

    reg_theta, reg_se = aggregate_repeated_dml_inference(rep_thetas, reg_vars)
    assert abs(reg_theta - est_m3.theta_hat) < 1e-12
    assert abs(reg_se - est_m3.se_cr) < 1e-12


def test_rank_aware_ols_column_space_and_fwl_recovery(dev_s3_bundle, est_cfg):
    """Verify exact span preservation, deterministic x_age dropping, and FWL treatment recovery."""
    # Dev segment 1 train window has exact linear redundancy: x_age in span(intercept, week_scaled, prod_*)
    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="train")
    df = frame.df
    cont_cols = list(OLS_ADJUSTED_CONTINUOUS_FEATURES)
    prod_dummies = pd.get_dummies(df[PRODUCT_COL], prefix="prod", drop_first=True, dtype=float)
    z_names = ["intercept"] + cont_cols + [str(c) for c in prod_dummies.columns]
    Z_raw = np.column_stack([np.ones(len(df)), df[cont_cols].to_numpy(float), prod_dummies.to_numpy(float)])

    Z_red1, dropped1, eff_rank1 = select_full_rank_nuisance_matrix(Z_raw, z_names)
    Z_red2, dropped2, eff_rank2 = select_full_rank_nuisance_matrix(Z_raw, z_names)
    assert dropped1 == dropped2 == ("x_age",)
    assert eff_rank1 == eff_rank2 == 15
    assert "intercept" not in dropped1

    # Verify exact column-space preservation: ||(I - Q_red Q_red^T) Z_raw||_F <= 1e-12
    q_red, _ = np.linalg.qr(Z_red1, mode="reduced")
    proj_err = float(np.linalg.norm(Z_raw - q_red @ (q_red.T @ Z_raw), ord="fro"))
    assert proj_err <= 1e-12
    assert int(np.linalg.matrix_rank(Z_red1)) == eff_rank1

    # Verify FWL treatment recovery and effective-rank CR1 SE against independent SVD projection
    est_m2 = fit_adjusted_ols(frame, est_cfg)
    assert est_m2.status == "ok"
    assert est_m2.dropped_nuisance_cols == ("x_age",)
    assert est_m2.effective_control_rank == 15

    U, s, _ = np.linalg.svd(Z_raw, full_matrices=False)
    sv_tol = max(Z_raw.shape) * np.finfo(float).eps * s[0]
    U_r = U[:, s > sv_tol]
    d_tilde_svd = frame.d - U_r @ (U_r.T @ frame.d)
    y_tilde_svd = frame.y - U_r @ (U_r.T @ frame.y)
    theta_svd = float(np.sum(d_tilde_svd * y_tilde_svd) / np.sum(d_tilde_svd**2))
    assert abs(est_m2.theta_hat - theta_svd) <= 1e-12

    resid_svd = y_tilde_svd - theta_svd * d_tilde_svd
    n_obs = len(frame.y)
    eff_df_adj = (n_obs - 1.0) / float(n_obs - (eff_rank1 + 1))
    var_cr_svd = cluster_robust_variance_partialling_out(d_tilde_svd, resid_svd, frame.clusters, df_adjustment=eff_df_adj)
    assert abs(est_m2.se_cr - float(np.sqrt(var_cr_svd))) <= 1e-12


def test_rank_aware_ols_rejects_unidentified_treatment_when_controls_redundant(dev_s3_bundle, est_cfg):
    """When treatment itself lies in nuisance span, M2 must still fail rather than dropping tau."""
    frame = prepare_segment_estimation_frame(dev_s3_bundle.historical, segment_id=1, estimation_window="train")
    bad_df = frame.df.copy()
    # Set treatment equal to a linear combination of x_age and mkt_gdp (treatment unidentified!)
    bad_df["log_discount_treat"] = -0.05 + 0.02 * bad_df["x_age"] - 0.01 * bad_df["mkt_gdp"]
    bad_frame = SegmentEstimationFrame(segment_id=1, df=bad_df, max_week=frame.max_week, n_clusters=frame.n_clusters)
    res = fit_adjusted_ols(bad_frame, est_cfg)
    assert res.status == "failed_degenerate_treatment"
    assert np.isnan(res.theta_hat)


def test_m2_succeeds_across_all_segments_in_dev_and_fallback_mid_train(dev_cfg, est_cfg):
    """Verify M2 succeeds across all 6 segments in Dev and Fallback-Mid train windows (w<=78)."""
    fb_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")
    for cfg_name, cfg in [("dev", dev_cfg), ("fallback_mid", fb_cfg)]:
        b = simulate_replication(cfg, "S3", 0)
        for sid in range(1, 7):
            fr = prepare_segment_estimation_frame(b.historical, segment_id=sid, estimation_window="train")
            est = fit_adjusted_ols(fr, est_cfg)
            assert est.status == "ok", (cfg_name, sid, est.error_message)
            assert np.isfinite(est.theta_hat) and np.isfinite(est.se_cr)
            if sid == 1:
                assert est.dropped_nuisance_cols == ("x_age",)
            else:
                assert est.dropped_nuisance_cols == ()


def test_rank_aware_ols_preserves_full_rank_stage2c_results(est_cfg):
    """Verify zero change to representative full-rank Stage 2C M2 estimates and SEs."""
    s2c_path = REPO_ROOT / "results" / "stage2c" / "fallback_mid_results.csv"
    assert s2c_path.exists()
    s2c_df = pd.read_csv(s2c_path)
    fb_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")

    for scen, rep in [("S1", 0), ("S3", 2), ("S3", 15), ("S4", 0)]:
        b = simulate_replication(fb_cfg, scen, rep)
        for sid in range(1, 7):
            fr = prepare_segment_estimation_frame(b.historical, segment_id=sid, estimation_window="hist")
            est = fit_adjusted_ols(fr, est_cfg)
            row = s2c_df[
                (s2c_df["scenario"] == scen)
                & (s2c_df["replication"] == rep)
                & (s2c_df["segment_id"] == sid)
                & (s2c_df["estimator"] == "M2_Adjusted_OLS")
            ].iloc[0]
            assert est.dropped_nuisance_cols == ()
            assert abs(est.theta_hat - float(row["theta_hat"])) <= 1e-12
            assert abs(est.se_cr - float(row["se_cr"])) <= 1e-12


