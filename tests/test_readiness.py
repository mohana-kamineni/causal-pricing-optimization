"""Stage 3B automated tests for Stage 2C reuse verification and Stage 4 input readiness."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from causal_pricing.config import (
    load_dgp_config,
    load_estimators_config,
    load_forecasting_config,
)
from causal_pricing.dgp import simulate_replication
from causal_pricing.estimation import SegmentEstimate, fit_adjusted_ols, fit_naive_ols, prepare_segment_estimation_frame
from causal_pricing.forecasting import (
    build_optimisation_policy_inputs,
    build_segment_elasticity_contract_table,
    compute_accessible_calibration_inputs,
    load_and_verify_stage2c_estimates,
    run_operational_forecast_tracks,
    verify_readiness_arithmetic,
)


ROOT = Path(__file__).resolve().parents[1]


def test_readiness_module_never_imports_ground_truth():
    """Verify static truth isolation: readiness.py never imports EvaluationGroundTruth or simulator."""
    src = (ROOT / "src" / "causal_pricing" / "forecasting" / "readiness.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "simulator" not in node.module
            for alias in node.names:
                assert alias.name != "EvaluationGroundTruth"
        elif isinstance(node, ast.Name):
            assert node.id != "EvaluationGroundTruth"


def test_stage2c_alignment_and_rejects_mismatched_tier():
    """Verify Stage 2C estimate reuse validates exact config/split parity and rejects mismatched tiers."""
    fb_cfg = load_dgp_config(ROOT / "configs" / "dgp_fallback_mid.yaml")
    dev_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_base = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    est_fb = est_base.model_copy(
        update={"cross_fitting": est_base.cross_fitting.model_copy(update={"n_rep": 1})}
    )

    bundle_fb = simulate_replication(fb_cfg, "S3", 2)  # contains M2 seg 3 sign violation (+0.1187)
    aligned = load_and_verify_stage2c_estimates(
        ROOT / "results" / "stage2c", fb_cfg, est_fb, bundle_fb.historical, "S3", 2
    )
    assert aligned.max_ols_theta_diff <= 1e-12
    assert aligned.max_ols_se_diff <= 1e-12
    assert aligned.verified_dml_split_hashes == 6
    assert aligned.estimates_by_estimator["M2_Adjusted_OLS"][3].theta_hat > 0.0

    # Reject transferring Fallback-Mid Stage 2C estimates onto Dev or n_rep=3 config
    bundle_dev = simulate_replication(dev_cfg, "S3", 2)
    with pytest.raises(ValueError, match="Config tier mismatch"):
        load_and_verify_stage2c_estimates(
            ROOT / "results" / "stage2c", dev_cfg, est_fb, bundle_dev.historical, "S3", 2
        )
    with pytest.raises(ValueError, match="Estimator n_rep"):
        load_and_verify_stage2c_estimates(
            ROOT / "results" / "stage2c", fb_cfg, est_base, bundle_fb.historical, "S3", 2
        )


def test_elasticity_contract_distinguishes_sign_bound_empty_and_failed():
    """Verify explicit downstream handling of sign violations, bound violations, empty intersections, and failures."""
    dev_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    bundle = simulate_replication(dev_cfg, "S1", 0)

    def _est(sid, theta, ci_lo, ci_hi, econ_p, econ_lo, econ_hi, empty_int, status="ok"):
        return SegmentEstimate(
            estimator_name="M2_Adjusted_OLS",
            segment_id=sid,
            status=status,
            theta_hat=theta,
            se_cr=0.05,
            ci_stat_low=ci_lo,
            ci_stat_high=ci_hi,
            df_clusters=9,
            n_obs=3120,
            n_clusters=10,
            resid_treat_var=0.001,
            nuisance_r2_y=None,
            nuisance_r2_d=None,
            doubleml_native_se=None,
            split_manifest_hash=None,
            econ_point=econ_p,
            econ_ci_low=econ_lo,
            econ_ci_high=econ_hi,
            empty_econ_intersection=empty_int,
            econ_sign_violation=bool(theta > -0.05) if np.isfinite(theta) else False,
            econ_clipped_point=bool(theta > -0.05 or theta < -10.0) if np.isfinite(theta) else False,
            elapsed_sec=0.01,
        )

    est_map = {
        1: _est(1, -3.10, -3.20, -3.00, -3.10, -3.20, -3.00, False),                  # admissible
        2: _est(2, +0.12, -0.40, +0.64, -0.05, -0.40, -0.05, False),                  # sign violation
        3: _est(3, -0.03, -0.50, +0.44, -0.05, -0.50, -0.05, False),                  # bound violation
        4: _est(4, +0.50, +0.10, +0.90, -0.05, -0.05, -0.05, True),                   # empty intersection
        5: _est(5, -11.2, -11.5, -10.9, -10.0, -10.0, -10.0, True),                   # lower empty intersection
        6: _est(6, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), True, status="failed_degenerate_treatment"),
    }

    tab = build_segment_elasticity_contract_table(est_map, bundle.catalog, est_cfg.economic_bounds).set_index("segment_id")
    assert tab.loc[1, "violation_handling_note"] == "admissible_ok" and bool(tab.loc[1, "is_deployable"])
    assert bool(tab.loc[2, "sign_violation"]) and not bool(tab.loc[2, "bound_violation"])
    assert tab.loc[2, "theta_hat"] == pytest.approx(+0.12) and tab.loc[2, "econ_point"] == pytest.approx(-0.05)
    assert bool(tab.loc[3, "bound_violation"]) and not bool(tab.loc[3, "sign_violation"])
    assert tab.loc[3, "theta_hat"] == pytest.approx(-0.03) and tab.loc[3, "econ_point"] == pytest.approx(-0.05)
    assert bool(tab.loc[4, "empty_econ_intersection"]) and tab.loc[4, "econ_ci_low"] == tab.loc[4, "econ_ci_high"] == pytest.approx(-0.05)
    assert bool(tab.loc[5, "empty_econ_intersection"]) and tab.loc[5, "econ_ci_low"] == tab.loc[5, "econ_ci_high"] == pytest.approx(-10.0)
    assert not bool(tab.loc[6, "is_deployable"]) and np.isnan(tab.loc[6, "econ_point"])


def test_end_to_end_readiness_assembly_and_calibration_arithmetic():
    """Verify full Stage 4 input readiness assembly, accessible calibration, and independent arithmetic."""
    dev_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    fcast_cfg = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")

    bundle = simulate_replication(dev_cfg, "S1", 0)
    seg_ids = [s.segment_id for s in dev_cfg.segments]

    # Fit M1 and M2 fast OLS on train and hist
    val_all, full_all = {}, {}
    for est_name, fn in [("M1_Naive_OLS", fit_naive_ols), ("M2_Adjusted_OLS", fit_adjusted_ols)]:
        val_all[est_name] = {
            sid: fn(prepare_segment_estimation_frame(bundle.historical, sid, "train"), est_cfg)
            for sid in seg_ids
        }
        full_all[est_name] = {
            sid: fn(prepare_segment_estimation_frame(bundle.historical, sid, "hist"), est_cfg)
            for sid in seg_ids
        }

    suite = run_operational_forecast_tracks(
        panel=bundle.historical,
        future_planning=bundle.future_planning,
        val_estimates_by_estimator=val_all,
        full_estimates_by_estimator=full_all,
        expected_segment_ids=seg_ids,
        forecast_cfg=fcast_cfg,
        econ_bounds=est_cfg.economic_bounds,
        shared_reference_estimator="M2_Adjusted_OLS",
    )

    # Assemble shared_baseline inputs for M1 vs M2 and verify shared forecast equality
    in_m1_shared = build_optimisation_policy_inputs(
        dev_cfg, est_cfg.economic_bounds, "S1", 0, bundle.historical, bundle.catalog,
        bundle.future_planning, suite.shared_baseline, full_all["M1_Naive_OLS"]
    )
    in_m2_shared = build_optimisation_policy_inputs(
        dev_cfg, est_cfg.economic_bounds, "S1", 0, bundle.historical, bundle.catalog,
        bundle.future_planning, suite.shared_baseline, full_all["M2_Adjusted_OLS"]
    )
    assert np.array_equal(
        in_m1_shared.product_market_df["mu0_hat_quarterly"].to_numpy(),
        in_m2_shared.product_market_df["mu0_hat_quarterly"].to_numpy(),
    )

    stats = verify_readiness_arithmetic(in_m1_shared, suite.shared_baseline, dev_cfg, full_all["M1_Naive_OLS"])
    assert stats["n_product_market_pairs"] == 180
    assert stats["plan_weeks"] == "105..117"
    assert stats["cal_weeks"] == "92..104"

    # Independent check of calibration quarter 92..104 sums
    cal = compute_accessible_calibration_inputs(bundle.historical, bundle.catalog, t_plan=13)
    raw_cal = bundle.historical.df[bundle.historical.df["week"] >= 92]
    assert np.isclose(cal.product_cal["q_obs_cal_i"].sum(), raw_cal["unit_sales"].sum(), atol=1e-9)
    assert len(in_m1_shared.related_pairs_df) == 6
    assert len(in_m1_shared.discount_options_df) == 18 * 8
