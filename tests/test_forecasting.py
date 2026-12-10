"""Stage 3A automated tests for forecasting boundaries, leakage, smearing, and tracks."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from causal_pricing.config import (
    load_dgp_config,
    load_estimators_config,
    load_forecasting_config,
)
from causal_pricing.dgp import (
    FuturePlanningFeatures,
    HistoricalAccessiblePanel,
    build_catalog_and_markets,
    simulate_replication,
)
from causal_pricing.estimation import (
    SegmentEstimate,
    fit_adjusted_ols,
    fit_naive_ols,
    prepare_segment_estimation_frame,
)
from causal_pricing.forecasting import (
    FORECAST_FEATURE_ALLOWLIST,
    FORBIDDEN_FORECAST_INPUT_FEATURES,
    InvalidElasticityError,
    build_historical_tensor,
    build_rolling_validation_frame,
    build_supervised_training_frame,
    compute_discount_adjusted_log_demand,
    compute_horizon_duan_smearing,
    resolve_forecast_boundaries,
    run_baseline_forecast,
    run_operational_forecast_tracks,
    validate_forecast_feature_matrix,
    validate_segment_estimates_for_forecast,
)


ROOT = Path(__file__).resolve().parents[1]


def _make_stub_estimates(
    segment_map: Dict[int, float],
    estimator_name: str = "M2_Adjusted_OLS",
) -> Dict[int, SegmentEstimate]:
    """Build deterministic valid SegmentEstimate records for unit tests."""
    out: Dict[int, SegmentEstimate] = {}
    for sid, val in segment_map.items():
        econ = float(np.clip(val, -10.0, -0.05))
        out[sid] = SegmentEstimate(
            estimator_name=estimator_name,
            segment_id=sid,
            status="ok",
            theta_hat=float(val),
            se_cr=0.05,
            ci_stat_low=float(val - 0.1),
            ci_stat_high=float(val + 0.1),
            df_clusters=9,
            n_obs=3120,
            n_clusters=10,
            resid_treat_var=0.001,
            nuisance_r2_y=None,
            nuisance_r2_d=None,
            doubleml_native_se=None,
            split_manifest_hash=None,
            econ_point=econ,
            econ_ci_low=max(-10.0, float(val - 0.1)),
            econ_ci_high=min(-0.05, float(val + 0.1)),
            empty_econ_intersection=False,
            econ_sign_violation=bool(val > -0.05),
            econ_clipped_point=bool(val < -10.0 or val > -0.05),
            elapsed_sec=0.01,
        )
    return out


def _fit_fast_ols_estimates(bundle, est_cfg, window: str) -> Dict[str, Dict[int, SegmentEstimate]]:
    """Fit M1 and M2 quickly on Dev bundle for testing."""
    m1, m2 = {}, {}
    for sid in range(1, 7):
        frame = prepare_segment_estimation_frame(bundle.historical, sid, estimation_window=window)
        m1[sid] = fit_naive_ols(frame, est_cfg)
        m2[sid] = fit_adjusted_ols(frame, est_cfg)
    return {"M1_Naive_OLS": m1, "M2_Adjusted_OLS": m2}


def test_1_forecasting_module_never_imports_ground_truth():
    """Verify static isolation: forecasting package never imports EvaluationGroundTruth or simulator."""
    fcast_dir = ROOT / "src" / "causal_pricing" / "forecasting"
    for py_path in fcast_dir.glob("*.py"):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "simulator" not in node.module
                for alias in node.names:
                    assert alias.name != "EvaluationGroundTruth"
            elif isinstance(node, ast.Name):
                assert node.id != "EvaluationGroundTruth"


def test_2_exact_allowlist_and_forbidden_column_rejection():
    """Verify exact allowlist schema and hard rejection of forbidden columns."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S2", 0)
    econ = {s.segment_id: s.mean_elasticity for s in cfg_dgp.segments}

    tensor = build_historical_tensor(bundle.historical, econ, max_week=78)
    X_train, _, _ = build_supervised_training_frame(tensor, cutoff_week=78, cfg=cfg_f)
    assert tuple(X_train.columns) == FORECAST_FEATURE_ALLOWLIST
    assert "market_id" not in X_train.columns

    for forbidden in ("true_mu0", "x_macro", "x_comp", "x_inv", "log_sales", "log_discount_treat", "market_id"):
        assert forbidden in FORBIDDEN_FORECAST_INPUT_FEATURES
        bad = X_train.iloc[:5].copy()
        bad[forbidden] = 0.0
        with pytest.raises(ValueError):
            validate_forecast_feature_matrix(bad, f"test_{forbidden}")


def test_3_rolling_training_alignment_and_independent_reference():
    """Verify target_week <= cutoff_week and exact match against scalar pandas lag lookup."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S1", 0)
    econ = {s.segment_id: s.mean_elasticity for s in cfg_dgp.segments}

    tensor = build_historical_tensor(bundle.historical, econ, max_week=78)
    X_tr, y_tr, meta_tr = build_supervised_training_frame(tensor, cutoff_week=78, cfg=cfg_f)

    assert int(meta_tr["origin_week"].min()) == 52
    assert int(meta_tr["target_week"].max()) == 78
    assert (meta_tr["target_week"] == meta_tr["origin_week"] + meta_tr["horizon"]).all()
    assert (meta_tr["target_week"] <= 78).all()

    # Independent scalar lookup for (product_id=3, market_id=4, origin_week=60, horizon=5)
    df = bundle.historical.df
    sid = int(df.loc[df["product_id"] == 3, "segment_id"].iloc[0])
    eps = econ[sid]
    pm = df[(df["product_id"] == 3) & (df["market_id"] == 4)].set_index("week")

    mask = (
        (meta_tr["product_id"] == 3)
        & (meta_tr["market_id"] == 4)
        & (meta_tr["origin_week"] == 60)
        & (meta_tr["horizon"] == 5)
    )
    assert int(mask.sum()) == 1
    row_x = X_tr.loc[mask].iloc[0]
    row_y = float(y_tr[mask.to_numpy()][0])

    def ref_ytilde(w: int) -> float:
        return float(pm.loc[w, "log_sales"] - eps * pm.loc[w, "log_discount_treat"])

    assert np.isclose(row_x["y_tilde_lag0"], ref_ytilde(60), atol=1e-12)
    assert np.isclose(row_x["y_tilde_lag1"], ref_ytilde(59), atol=1e-12)
    assert np.isclose(row_x["y_tilde_lag3"], ref_ytilde(57), atol=1e-12)
    assert np.isclose(row_x["y_tilde_lag51"], ref_ytilde(9), atol=1e-12)
    roll13_ref = float(np.mean([ref_ytilde(w) for w in range(48, 61)]))
    assert np.isclose(row_x["y_tilde_roll13_mean"], roll13_ref, atol=1e-12)
    assert np.isclose(row_x["x_macro_origin"], float(pm.loc[60, "x_macro"]), atol=1e-12)
    assert np.isclose(row_x["x_inv_origin"], float(pm.loc[60, "x_inv"]), atol=1e-12)
    assert np.isclose(row_x["x_age"], float(pm.loc[65, "x_age"]), atol=1e-12)
    assert np.isclose(row_y, ref_ytilde(65), atol=1e-12)


def test_4_no_future_elasticity_leakage_in_validation():
    """Changing full_estimates must leave validation WAPE, model choice, and smearing identical."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_est = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S3", 0)
    seg_ids = [s.segment_id for s in cfg_dgp.segments]

    val_est = _make_stub_estimates({sid: -2.5 for sid in seg_ids})
    full_est_a = _make_stub_estimates({sid: -2.6 for sid in seg_ids})
    full_est_b = _make_stub_estimates({sid: -4.8 for sid in seg_ids})  # sharply altered full estimate

    res_a = run_baseline_forecast(
        bundle.historical, bundle.future_planning, val_est, full_est_a,
        seg_ids, cfg_f, cfg_est.economic_bounds, "estimator_specific", "M2_Adjusted_OLS"
    )
    res_b = run_baseline_forecast(
        bundle.historical, bundle.future_planning, val_est, full_est_b,
        seg_ids, cfg_f, cfg_est.economic_bounds, "estimator_specific", "M2_Adjusted_OLS"
    )

    assert res_a.validation_wape_by_model == res_b.validation_wape_by_model
    assert res_a.selected_model == res_b.selected_model
    assert res_a.smearing == res_b.smearing


def test_5_discount_stripping_algebra_uses_econ_and_preserves_stat():
    """Verify exact discount-stripping algebra and distinction between stat vs econ inputs."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_est = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    bundle = simulate_replication(cfg_dgp, "S3", 0)
    seg_ids = [s.segment_id for s in cfg_dgp.segments]

    # Segment 3 has positive theta_hat=+0.25 (sign violation), clipped to econ_point=-0.05
    raw_map = {1: -3.0, 2: -2.8, 3: +0.25, 4: -2.9, 5: -2.0, 6: -3.1}
    est_map = _make_stub_estimates(raw_map)
    spec = validate_segment_estimates_for_forecast(est_map, seg_ids, "hist", cfg_est.economic_bounds)

    assert spec.stat_elasticities[3] == pytest.approx(+0.25)
    assert spec.econ_elasticities[3] == pytest.approx(-0.05)

    y_tilde = compute_discount_adjusted_log_demand(bundle.historical.df.iloc[:100], spec.econ_elasticities)
    ref = (
        bundle.historical.df.iloc[:100]["log_sales"].to_numpy()
        - (-0.05) * bundle.historical.df.iloc[:100]["log_discount_treat"].to_numpy()
    )
    seg1_mask = bundle.historical.df.iloc[:100]["segment_id"].to_numpy() == 3
    if np.any(seg1_mask):
        assert np.allclose(y_tilde[seg1_mask], ref[seg1_mask], atol=1e-12)


def test_6_origin_feature_availability_and_perturbation_invariance():
    """Perturbing w > w0 must leave validation origin w0 features bit-identical."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S2", 0)
    econ = {s.segment_id: s.mean_elasticity for s in cfg_dgp.segments}

    X_val_a, _, meta_a = build_rolling_validation_frame(bundle.historical, econ, (78, 85, 91), cfg_f)

    # Corrupt weeks > 85 in historical panel
    df_pert = bundle.historical.df.copy()
    mask_future = df_pert["week"] > 85
    df_pert.loc[mask_future, "log_sales"] += 3.5
    df_pert.loc[mask_future, "x_macro"] -= 4.0
    df_pert.loc[mask_future, "x_inv"] += 2.0
    panel_pert = HistoricalAccessiblePanel(df=df_pert, t_hist=104, t_train=78)

    X_val_b, _, meta_b = build_rolling_validation_frame(panel_pert, econ, (78, 85, 91), cfg_f)

    orig_le_85 = (meta_a["origin_week"] <= 85).to_numpy()
    assert np.array_equal(meta_a.loc[orig_le_85].to_numpy(), meta_b.loc[orig_le_85].to_numpy())
    assert np.array_equal(X_val_a.loc[orig_le_85].to_numpy(), X_val_b.loc[orig_le_85].to_numpy())


def test_7_duan_smearing_calculation_and_guardrails():
    """Verify exact Duan smearing calculation and edge-case residual handling."""
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    horizons = np.repeat(np.arange(1, 14), 12)
    rng = np.random.default_rng(42)
    y_pred = rng.normal(2.0, 0.3, size=len(horizons))
    res = rng.normal(0.0, 0.15, size=len(horizons))
    y_val = y_pred + res

    # Inject 2 NaNs in h=1 and 1 extreme outlier (+12.0 clipped to 5.0) in h=2
    y_val[0] = np.nan
    y_val[1] = np.inf
    y_val[12] = y_pred[12] + 12.0

    # Reduce h=13 to 5 valid samples (< min_calibration_samples=10) -> fallback to 1.0
    idx_h13 = np.flatnonzero(horizons == 13)
    y_val[idx_h13] = np.nan
    y_val[idx_h13[:5]] = y_pred[idx_h13[:5]] + 0.1

    sm = compute_horizon_duan_smearing(y_val, y_pred, horizons, cfg_f)
    assert sm.nonfinite_residual_count == 9  # 2 in h=1, 7 in h=13
    assert sm.clipped_residual_count == 1    # +12 -> +5 in h=2
    assert sm.fallback_horizons == (13,)

    # Independent reference for h=3 (no corruptions)
    ref_phi3 = float(np.mean(np.exp(res[horizons == 3])))
    assert np.isclose(sm.phi_by_horizon[3], ref_phi3, atol=1e-12)
    # Independent reference for h=2 (one clipped to 5.0)
    r2 = res[horizons == 2].copy()
    r2[0] = 5.0
    assert np.isclose(sm.phi_by_horizon[2], float(np.mean(np.exp(r2))), atol=1e-12)
    assert sm.phi_by_horizon[13] == 1.0
    assert all(np.isfinite(v) and v > 0.0 for v in sm.phi_by_horizon.values())


def test_8_and_9_nonnegative_finite_weekly_to_quarterly_aggregation():
    """Verify nonnegative finite predictions and exact 13-week summation identity."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_est = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S3", 0)
    seg_ids = [s.segment_id for s in cfg_dgp.segments]

    val_est = _fit_fast_ols_estimates(bundle, cfg_est, "train")["M1_Naive_OLS"]
    full_est = _fit_fast_ols_estimates(bundle, cfg_est, "hist")["M1_Naive_OLS"]
    res = run_baseline_forecast(
        bundle.historical, bundle.future_planning, val_est, full_est,
        seg_ids, cfg_f, cfg_est.economic_bounds, "estimator_specific", "M1_Naive_OLS"
    )
    assert res.status == "ok"
    wdf = res.weekly_predictions
    qdf = res.quarterly_predictions
    assert len(wdf) == 18 * 10 * 13
    assert len(qdf) == 18 * 10
    assert set(wdf["week"].unique()) == set(range(105, 118))
    assert np.all(np.isfinite(wdf["mu0_hat_weekly"])) and np.all(wdf["mu0_hat_weekly"] >= 0.0)
    assert np.all(np.isfinite(qdf["mu0_hat_quarterly"])) and np.all(qdf["mu0_hat_quarterly"] >= 0.0)

    # Independent weekly sum verification
    ref_q = (
        wdf.groupby(["product_id", "market_id"], as_index=False)["mu0_hat_weekly"]
        .sum()
        .sort_values(["product_id", "market_id"])
        .reset_index(drop=True)
    )
    assert np.allclose(qdf["mu0_hat_quarterly"].to_numpy(), ref_q["mu0_hat_weekly"].to_numpy(), atol=1e-12)


def test_10_main_vs_fallback_mid_and_dev_configuration_boundaries():
    """Verify Dev/Fallback-Mid map to (105..117, {78,85,91}) and Main maps to (209..221, {182,189,195})."""
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    cfg_dev = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_fb = load_dgp_config(ROOT / "configs" / "dgp_fallback_mid.yaml")
    cfg_main = load_dgp_config(ROOT / "configs" / "dgp_main.yaml")

    for tier_cfg, exp_origins, exp_plan in [
        (cfg_dev, (78, 85, 91), (105, 117)),
        (cfg_fb, (78, 85, 91), (105, 117)),
        (cfg_main, (182, 189, 195), (209, 221)),
    ]:
        bundle = simulate_replication(tier_cfg, "S1", 0)
        b = resolve_forecast_boundaries(bundle.historical, bundle.future_planning, cfg_f)
        assert b.rolling_validation_origins == exp_origins
        assert (b.plan_start, b.plan_end) == exp_plan
        assert b.t_train == tier_cfg.panel.t_train
        assert b.t_hist == tier_cfg.panel.t_hist


def test_11_and_12_shared_equality_and_estimator_specific_alignment():
    """Verify shared_baseline is identical while estimator_specific tracks align per method."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_est = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S3", 0)
    seg_ids = [s.segment_id for s in cfg_dgp.segments]

    # M1 and M2 both use live Dev OLS fits (M2 succeeds across all 6 segments via rank-aware nuisance check);
    # M3 uses distinct DML stub as shared reference.
    val_ols = _fit_fast_ols_estimates(bundle, cfg_est, "train")
    full_ols = _fit_fast_ols_estimates(bundle, cfg_est, "hist")
    val_all = {
        "M1_Naive_OLS": val_ols["M1_Naive_OLS"],
        "M2_Adjusted_OLS": val_ols["M2_Adjusted_OLS"],
        "M3_DoubleML_PLR": _make_stub_estimates({s.segment_id: s.mean_elasticity for s in cfg_dgp.segments}, "M3_DoubleML_PLR"),
    }
    full_all = {
        "M1_Naive_OLS": full_ols["M1_Naive_OLS"],
        "M2_Adjusted_OLS": full_ols["M2_Adjusted_OLS"],
        "M3_DoubleML_PLR": _make_stub_estimates({s.segment_id: s.mean_elasticity for s in cfg_dgp.segments}, "M3_DoubleML_PLR"),
    }

    suite = run_operational_forecast_tracks(
        panel=bundle.historical,
        future_planning=bundle.future_planning,
        val_estimates_by_estimator=val_all,
        full_estimates_by_estimator=full_all,
        expected_segment_ids=seg_ids,
        forecast_cfg=cfg_f,
        econ_bounds=cfg_est.economic_bounds,
        shared_reference_estimator="M3_DoubleML_PLR",
    )

    assert suite.shared_baseline.track_name == "shared_baseline"
    assert suite.shared_baseline.estimator_source == "M3_DoubleML_PLR"
    assert np.array_equal(
        suite.shared_baseline.quarterly_predictions["mu0_hat_quarterly"].to_numpy(),
        suite.estimator_specific["M3_DoubleML_PLR"].quarterly_predictions["mu0_hat_quarterly"].to_numpy(),
    )
    # Estimator-specific forecasts differ across estimators with different elasticities
    assert not np.allclose(
        suite.estimator_specific["M1_Naive_OLS"].quarterly_predictions["mu0_hat_quarterly"].to_numpy(),
        suite.estimator_specific["M2_Adjusted_OLS"].quarterly_predictions["mu0_hat_quarterly"].to_numpy(),
    )
    assert suite.estimator_specific["M1_Naive_OLS"].full_elasticities.stat_elasticities[1] == pytest.approx(
        full_all["M1_Naive_OLS"][1].theta_hat
    )


def test_13_and_14_ground_truth_perturbation_invariance_and_determinism():
    """Altering GroundTruth must not affect operational forecasts; identical inputs give exact match."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_est = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S4", 0)
    seg_ids = [s.segment_id for s in cfg_dgp.segments]

    val_est = _make_stub_estimates({s.segment_id: s.mean_elasticity for s in cfg_dgp.segments})
    full_est = _make_stub_estimates({s.segment_id: s.mean_elasticity for s in cfg_dgp.segments})

    res1 = run_baseline_forecast(
        bundle.historical, bundle.future_planning, val_est, full_est,
        seg_ids, cfg_f, cfg_est.economic_bounds, "estimator_specific", "M2_Adjusted_OLS", random_state=7
    )

    # Corrupt every GroundTruth table drastically
    bundle.ground_truth.future_weekly_truth["true_mu0"] *= 100.0
    bundle.ground_truth.historical_truth["true_mu0"] = -999.0
    bundle.ground_truth.future_quarterly_counterfactuals["q_true_expected"] = 0.0

    res2 = run_baseline_forecast(
        bundle.historical, bundle.future_planning, val_est, full_est,
        seg_ids, cfg_f, cfg_est.economic_bounds, "estimator_specific", "M2_Adjusted_OLS", random_state=7
    )

    assert res1.selected_model == res2.selected_model
    assert np.array_equal(
        res1.weekly_predictions["mu0_hat_weekly"].to_numpy(),
        res2.weekly_predictions["mu0_hat_weekly"].to_numpy(),
    )
    assert np.array_equal(
        res1.quarterly_predictions["mu0_hat_quarterly"].to_numpy(),
        res2.quarterly_predictions["mu0_hat_quarterly"].to_numpy(),
    )


def test_15_invalid_or_unavailable_elasticity_handling():
    """Missing, failed, non-finite, or out-of-bounds elasticities fail explicitly."""
    cfg_dgp = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    cfg_est = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    cfg_f = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    bundle = simulate_replication(cfg_dgp, "S1", 0)
    seg_ids = [s.segment_id for s in cfg_dgp.segments]
    valid_map = _make_stub_estimates({sid: -2.5 for sid in seg_ids})

    # Case A: Missing segment
    missing_map = {sid: v for sid, v in valid_map.items() if sid != 4}
    with pytest.raises(InvalidElasticityError):
        validate_segment_estimates_for_forecast(missing_map, seg_ids, "hist", cfg_est.economic_bounds)

    # Case B: Failed segment status
    failed_map = dict(valid_map)
    failed_map[2] = SegmentEstimate(
        estimator_name="M2_Adjusted_OLS",
        segment_id=2,
        status="failed",
        theta_hat=float("nan"),
        se_cr=float("nan"),
        ci_stat_low=float("nan"),
        ci_stat_high=float("nan"),
        df_clusters=9,
        n_obs=0,
        n_clusters=0,
        resid_treat_var=0.0,
        nuisance_r2_y=None,
        nuisance_r2_d=None,
        doubleml_native_se=None,
        split_manifest_hash=None,
        econ_point=float("nan"),
        econ_ci_low=float("nan"),
        econ_ci_high=float("nan"),
        empty_econ_intersection=True,
        econ_sign_violation=False,
        econ_clipped_point=False,
        elapsed_sec=0.0,
        error_message="degenerate_treatment",
    )
    res_fail = run_baseline_forecast(
        bundle.historical, bundle.future_planning, valid_map, failed_map,
        seg_ids, cfg_f, cfg_est.economic_bounds, "estimator_specific", "M2_Adjusted_OLS"
    )
    assert res_fail.status == "failed"
    assert "failed" in res_fail.error_message.lower()

    # Case C: Out-of-bounds econ_point
    oob_map = dict(valid_map)
    oob_map[1] = SegmentEstimate(
        **{**valid_map[1].__dict__, "econ_point": +0.5}  # unclipped invalid positive econ_point
    )
    with pytest.raises(InvalidElasticityError):
        validate_segment_estimates_for_forecast(oob_map, seg_ids, "hist", cfg_est.economic_bounds)
