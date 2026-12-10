"""Stage 3B optimisation input readiness contracts and Stage 2C alignment verification.

Strictly enforces model-accessible information boundaries: never imports or accesses
EvaluationGroundTruth, true_mu0, beta_imw, or future quarterly counterfactuals.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from causal_pricing.config import (
    DGPConfig,
    EconomicBoundsConfig,
    EstimatorsConfig,
    ScenarioId,
)
from causal_pricing.dgp.boundaries import (
    CatalogAndMarketInfo,
    FuturePlanningFeatures,
    HistoricalAccessiblePanel,
    assert_no_truth_columns,
)
from causal_pricing.estimation.inference import SegmentEstimate
from causal_pricing.estimation.ols import fit_adjusted_ols, fit_naive_ols
from causal_pricing.estimation.boundaries import prepare_segment_estimation_frame
from causal_pricing.estimation.splitting import generate_repeated_market_splits
from causal_pricing.forecasting.models import ForecastRunResult


@dataclass(frozen=True)
class AccessibleCalibrationInputs:
    """Historical business-constraint calibration aggregates from accessible quarter W_cal."""

    cal_start_week: int
    cal_end_week: int
    product_market_cal: pd.DataFrame
    product_cal: pd.DataFrame
    market_cal: pd.DataFrame
    segment_cal: pd.DataFrame
    global_revenue_cal: float
    fleet_co2_obs_cal: float


@dataclass(frozen=True)
class OptimisationPolicyInputs:
    """Complete, validated, boundary-enforced downstream input package for one policy track."""

    config_tier: str
    scenario_id: ScenarioId
    replication_id: int
    track_name: str
    estimator_source: str
    t_hist: int
    t_plan: int
    plan_start: int
    plan_end: int
    discount_grid: Tuple[float, ...]
    product_market_df: pd.DataFrame
    segment_elasticity_df: pd.DataFrame
    related_pairs_df: pd.DataFrame
    discount_options_df: pd.DataFrame
    calibration: AccessibleCalibrationInputs


@dataclass(frozen=True)
class Stage2CAlignedEstimates:
    """Verified Stage 2C historical estimates alongside split-hash and OLS cross-checks."""

    estimates_by_estimator: Dict[str, Dict[int, SegmentEstimate]]
    max_ols_theta_diff: float
    max_ols_se_diff: float
    verified_dml_split_hashes: int


def load_and_verify_stage2c_estimates(
    stage2c_dir: str | Path,
    dgp_cfg: DGPConfig,
    est_cfg: EstimatorsConfig,
    bundle_historical: HistoricalAccessiblePanel,
    scenario_id: ScenarioId,
    replication_id: int,
) -> Stage2CAlignedEstimates:
    """Load Stage 2C full-history estimates only after exact config/seed/panel verification."""
    s2c_path = Path(stage2c_dir)
    snap_path = s2c_path / "config_snapshot.json"
    res_path = s2c_path / "fallback_mid_results.csv"
    if not snap_path.exists() or not res_path.exists():
        raise FileNotFoundError(f"Missing Stage 2C artifacts in {s2c_path}")

    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_dgp = snap["dgp"]
    snap_est = snap["estimators"]

    # 1. Configuration, tier, seed, and cross-fitting parity checks
    if dgp_cfg.config_tier != snap_dgp["config_tier"]:
        raise ValueError(
            f"Config tier mismatch: {dgp_cfg.config_tier} != Stage 2C {snap_dgp['config_tier']}"
        )
    if int(dgp_cfg.root_seed) != int(snap_dgp["root_seed"]):
        raise ValueError("Root seed mismatch against Stage 2C config snapshot")
    if dgp_cfg.panel.model_dump() != snap_dgp["panel"]:
        raise ValueError("Panel dimensions mismatch against Stage 2C snapshot")
    if list(dgp_cfg.discount_grid) != list(snap_dgp["discount_grid"]):
        raise ValueError("Discount grid mismatch against Stage 2C snapshot")
    if int(est_cfg.cross_fitting.n_rep) != int(snap_est["cross_fitting"]["n_rep"]):
        raise ValueError(
            f"Estimator n_rep={est_cfg.cross_fitting.n_rep} != Stage 2C n_rep={snap_est['cross_fitting']['n_rep']}"
        )
    if int(est_cfg.cross_fitting.n_folds) != int(snap_est["cross_fitting"]["n_folds"]):
        raise ValueError("Estimator n_folds mismatch against Stage 2C snapshot")
    if int(est_cfg.seed_offset) != int(snap_est["seed_offset"]):
        raise ValueError("Estimator seed_offset mismatch against Stage 2C snapshot")

    # 2. Slice exact (config_tier, n_rep, scenario, replication) rows
    df = pd.read_csv(res_path)
    sub = df[
        (df["config_tier"] == dgp_cfg.config_tier)
        & (df["n_rep"] == int(est_cfg.cross_fitting.n_rep))
        & (df["scenario"] == scenario_id)
        & (df["replication"] == int(replication_id))
    ].copy()

    n_seg = int(dgp_cfg.panel.n_segments)
    expected_estimators = ("M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR")
    expected_rows = n_seg * len(expected_estimators)
    if len(sub) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} Stage 2C rows for ({scenario_id}, rep={replication_id}), got {len(sub)}"
        )

    expected_n_obs = (dgp_cfg.panel.n_products // n_seg) * dgp_cfg.panel.n_markets * dgp_cfg.panel.t_hist
    scen_idx = ("S1", "S2", "S3", "S4").index(scenario_id)

    estimates: Dict[str, Dict[int, SegmentEstimate]] = {e: {} for e in expected_estimators}
    max_ols_theta_diff = 0.0
    max_ols_se_diff = 0.0
    verified_hashes = 0

    for sid in range(1, n_seg + 1):
        frame = prepare_segment_estimation_frame(bundle_historical, sid, estimation_window="hist")
        dml_seed = int(
            dgp_cfg.root_seed + est_cfg.seed_offset + scen_idx * 1000 + replication_id * 100 + sid
        )
        splits = generate_repeated_market_splits(
            clusters=frame.clusters,
            n_folds=est_cfg.cross_fitting.n_folds,
            n_rep=est_cfg.cross_fitting.n_rep,
            seed=dml_seed,
        )

        # Live OLS verification guarantees stored Stage 2C numbers came from this exact panel
        live_m1 = fit_naive_ols(frame, est_cfg)
        live_m2 = fit_adjusted_ols(frame, est_cfg)

        for est_name in expected_estimators:
            match = sub[(sub["segment_id"] == sid) & (sub["estimator"] == est_name)]
            if len(match) != 1:
                raise ValueError(f"Expected 1 Stage 2C row for seg={sid}, est={est_name}, got {len(match)}")
            row = match.iloc[0]

            if int(row["n_obs"]) != expected_n_obs or int(row["n_clusters"]) != dgp_cfg.panel.n_markets:
                raise ValueError(f"Stage 2C sample/cluster mismatch for {est_name} seg={sid}")
            if str(row["status"]) != "ok":
                raise ValueError(f"Stage 2C status not ok for {est_name} seg={sid}: {row['status']}")

            if est_name == "M1_Naive_OLS":
                max_ols_theta_diff = max(max_ols_theta_diff, abs(live_m1.theta_hat - float(row["theta_hat"])))
                max_ols_se_diff = max(max_ols_se_diff, abs(live_m1.se_cr - float(row["se_cr"])))
            elif est_name == "M2_Adjusted_OLS":
                max_ols_theta_diff = max(max_ols_theta_diff, abs(live_m2.theta_hat - float(row["theta_hat"])))
                max_ols_se_diff = max(max_ols_se_diff, abs(live_m2.se_cr - float(row["se_cr"])))
            elif est_name == "M3_DoubleML_PLR":
                if str(row["split_manifest_hash"]) != splits.manifest_hash:
                    raise ValueError(
                        f"Split manifest hash mismatch for DML seg={sid}: "
                        f"{row['split_manifest_hash']} != {splits.manifest_hash}"
                    )
                verified_hashes += 1

            estimates[est_name][sid] = SegmentEstimate(
                estimator_name=est_name,
                segment_id=sid,
                status=str(row["status"]),
                theta_hat=float(row["theta_hat"]),
                se_cr=float(row["se_cr"]),
                ci_stat_low=float(row["ci_stat_low"]),
                ci_stat_high=float(row["ci_stat_high"]),
                df_clusters=int(row["df_clusters"]),
                n_obs=int(row["n_obs"]),
                n_clusters=int(row["n_clusters"]),
                resid_treat_var=float(row["resid_treat_var"]),
                nuisance_r2_y=None if pd.isna(row["nuisance_r2_y"]) else float(row["nuisance_r2_y"]),
                nuisance_r2_d=None if pd.isna(row["nuisance_r2_d"]) else float(row["nuisance_r2_d"]),
                doubleml_native_se=None if pd.isna(row["doubleml_native_se"]) else float(row["doubleml_native_se"]),
                split_manifest_hash=None if pd.isna(row["split_manifest_hash"]) else str(row["split_manifest_hash"]),
                econ_point=float(row["econ_point"]),
                econ_ci_low=float(row["econ_ci_low"]),
                econ_ci_high=float(row["econ_ci_high"]),
                empty_econ_intersection=bool(row["empty_econ_intersection"]),
                econ_sign_violation=bool(row["econ_sign_violation"]),
                econ_clipped_point=bool(row["econ_clipped_point"]),
                elapsed_sec=float(row["elapsed_sec"]),
                error_message="" if pd.isna(row["error_message"]) else str(row["error_message"]),
            )

    if max_ols_theta_diff > 1e-12 or max_ols_se_diff > 1e-12:
        raise ValueError(
            f"OLS Stage 2C reproduction failed: theta_diff={max_ols_theta_diff}, se_diff={max_ols_se_diff}"
        )

    return Stage2CAlignedEstimates(
        estimates_by_estimator=estimates,
        max_ols_theta_diff=max_ols_theta_diff,
        max_ols_se_diff=max_ols_se_diff,
        verified_dml_split_hashes=verified_hashes,
    )


def compute_accessible_calibration_inputs(
    panel: HistoricalAccessiblePanel,
    catalog: CatalogAndMarketInfo,
    t_plan: int,
) -> AccessibleCalibrationInputs:
    """Compute historical business-constraint calibration terms from accessible quarter W_cal."""
    assert_no_truth_columns(panel.df, "calibration_panel")
    cal_start = int(panel.t_hist - t_plan + 1)
    cal_end = int(panel.t_hist)
    if cal_start < 1 or cal_end > panel.t_hist:
        raise ValueError(f"Invalid calibration window [{cal_start}, {cal_end}]")

    cal_df = panel.df[(panel.df["week"] >= cal_start) & (panel.df["week"] <= cal_end)].copy()
    if cal_df.empty:
        raise ValueError("Empty calibration slice")

    pm_cal = (
        cal_df.groupby(["product_id", "market_id", "segment_id"], as_index=False)["unit_sales"]
        .sum()
        .rename(columns={"unit_sales": "q_obs_cal_im"})
        .merge(catalog.products[["product_id", "list_price", "co2_g_km", "powertrain"]], on="product_id", how="left")
    )
    pm_cal["r_obs_cal_im"] = pm_cal["list_price"] * pm_cal["q_obs_cal_im"]
    pm_cal["is_bev"] = (pm_cal["powertrain"] == "BEV").astype(float)
    pm_cal["q_bev_cal_im"] = pm_cal["q_obs_cal_im"] * pm_cal["is_bev"]
    pm_cal["co2_mass_cal_im"] = pm_cal["co2_g_km"] * pm_cal["q_obs_cal_im"]

    prod_cal = (
        pm_cal.groupby("product_id", as_index=False)["q_obs_cal_im"]
        .sum()
        .rename(columns={"q_obs_cal_im": "q_obs_cal_i"})
        .sort_values("product_id")
        .reset_index(drop=True)
    )
    mkt_cal = (
        pm_cal.groupby("market_id", as_index=False)
        .agg(
            q_obs_cal_m=("q_obs_cal_im", "sum"),
            q_bev_obs_cal_m=("q_bev_cal_im", "sum"),
            r_obs_cal_m=("r_obs_cal_im", "sum"),
        )
        .sort_values("market_id")
        .reset_index(drop=True)
    )
    mkt_cal["s_bev_obs_cal_m"] = mkt_cal["q_bev_obs_cal_m"] / mkt_cal["q_obs_cal_m"]

    seg_cal = (
        pm_cal.groupby("segment_id", as_index=False)["r_obs_cal_im"]
        .sum()
        .rename(columns={"r_obs_cal_im": "r_obs_cal_s"})
        .sort_values("segment_id")
        .reset_index(drop=True)
    )

    global_rev = float(pm_cal["r_obs_cal_im"].sum())
    total_q = float(pm_cal["q_obs_cal_im"].sum())
    fleet_co2 = float(pm_cal["co2_mass_cal_im"].sum() / total_q)

    return AccessibleCalibrationInputs(
        cal_start_week=cal_start,
        cal_end_week=cal_end,
        product_market_cal=pm_cal[["product_id", "market_id", "segment_id", "q_obs_cal_im", "r_obs_cal_im"]].sort_values(["product_id", "market_id"]).reset_index(drop=True),
        product_cal=prod_cal,
        market_cal=mkt_cal,
        segment_cal=seg_cal,
        global_revenue_cal=global_rev,
        fleet_co2_obs_cal=fleet_co2,
    )


def build_segment_elasticity_contract_table(
    estimates: Mapping[int, SegmentEstimate],
    catalog: CatalogAndMarketInfo,
    econ_bounds: EconomicBoundsConfig,
) -> pd.DataFrame:
    """Build Stage 4 segment elasticity input table separating statistical vs restricted values."""
    seg_meta = (
        catalog.products[["segment_id", "segment_name"]]
        .drop_duplicates()
        .sort_values("segment_id")
    )
    rows: list[Dict[str, Any]] = []
    for _, srow in seg_meta.iterrows():
        sid = int(srow["segment_id"])
        sname = str(srow["segment_name"])
        if sid not in estimates:
            raise ValueError(f"Missing estimate for segment_id={sid}")
        est = estimates[sid]

        ok_finite = bool(
            est.status == "ok"
            and np.isfinite(est.theta_hat)
            and np.isfinite(est.econ_point)
            and np.isfinite(est.econ_ci_low)
            and np.isfinite(est.econ_ci_high)
        )
        sign_viol = bool(np.isfinite(est.theta_hat) and est.theta_hat >= 0.0)
        bound_viol = bool(
            np.isfinite(est.theta_hat)
            and est.theta_hat < 0.0
            and (est.theta_hat > econ_bounds.max_elasticity or est.theta_hat < econ_bounds.min_elasticity)
        )
        if not ok_finite:
            note = f"undeployable_failed:{est.status}"
        elif est.empty_econ_intersection:
            note = "empty_econ_intersection_clamped_singleton"
        elif sign_viol:
            note = "sign_violation_clipped_to_econ_bound"
        elif bound_viol:
            note = "parameter_bound_violation_clipped_to_econ_bound"
        else:
            note = "admissible_ok"

        rows.append(
            {
                "segment_id": sid,
                "segment_name": sname,
                "estimator_name": est.estimator_name,
                "status": est.status,
                "is_deployable": ok_finite,
                "theta_hat": float(est.theta_hat),
                "se_cr": float(est.se_cr),
                "ci_stat_low": float(est.ci_stat_low),
                "ci_stat_high": float(est.ci_stat_high),
                "df_clusters": int(est.df_clusters),
                "econ_point": float(est.econ_point) if ok_finite else float("nan"),
                "econ_ci_low": float(est.econ_ci_low) if ok_finite else float("nan"),
                "econ_ci_high": float(est.econ_ci_high) if ok_finite else float("nan"),
                "empty_econ_intersection": bool(est.empty_econ_intersection),
                "sign_violation": sign_viol,
                "bound_violation": bound_viol,
                "econ_clipped_point": bool(est.econ_clipped_point),
                "violation_handling_note": note,
            }
        )
    return pd.DataFrame(rows).sort_values("segment_id").reset_index(drop=True)


def build_optimisation_policy_inputs(
    dgp_cfg: DGPConfig,
    econ_bounds: EconomicBoundsConfig,
    scenario_id: ScenarioId,
    replication_id: int,
    panel: HistoricalAccessiblePanel,
    catalog: CatalogAndMarketInfo,
    future_planning: FuturePlanningFeatures,
    forecast_result: ForecastRunResult,
    policy_estimates: Mapping[int, SegmentEstimate],
) -> OptimisationPolicyInputs:
    """Assemble and validate complete Stage 4 downstream inputs without touching GroundTruth."""
    if forecast_result.status != "ok":
        raise ValueError(f"Cannot assemble inputs from failed forecast: {forecast_result.error_message}")
    if future_planning.forecast_origin_week != panel.t_hist:
        raise ValueError("Planning origin mismatch against panel.t_hist")

    assert_no_truth_columns(catalog.products, "catalog.products")
    assert_no_truth_columns(catalog.markets, "catalog.markets")
    assert_no_truth_columns(catalog.related_pairs, "catalog.related_pairs")
    assert_no_truth_columns(forecast_result.quarterly_predictions, "forecast_quarterly")

    cal = compute_accessible_calibration_inputs(panel, catalog, t_plan=future_planning.t_plan)

    # Full product x market cross join merged strictly 1:1 with quarterly baseline forecasts
    prods = catalog.products.copy()
    prods["contribution_margin_d0"] = prods["list_price"] - prods["unit_cost"]
    mkts = catalog.markets[["market_id"]].copy()

    prods["_key"] = 1
    mkts["_key"] = 1
    pm_base = prods.merge(mkts, on="_key").drop(columns=["_key"])

    pm_df = (
        pm_base.merge(
            forecast_result.quarterly_predictions[["product_id", "market_id", "segment_id", "mu0_hat_quarterly"]],
            on=["product_id", "market_id", "segment_id"],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            cal.product_market_cal[["product_id", "market_id", "q_obs_cal_im", "r_obs_cal_im"]],
            on=["product_id", "market_id"],
            how="inner",
            validate="one_to_one",
        )
        .sort_values(["product_id", "market_id"])
        .reset_index(drop=True)
    )

    expected_pairs = int(dgp_cfg.panel.n_products * dgp_cfg.panel.n_markets)
    if len(pm_df) != expected_pairs:
        raise ValueError(f"Expected {expected_pairs} unique product-market rows, got {len(pm_df)}")

    seg_df = build_segment_elasticity_contract_table(policy_estimates, catalog, econ_bounds)

    # Per-product discount grid options table (pre-MILP unit economics validation)
    d_rows: list[Dict[str, Any]] = []
    for _, prow in prods.sort_values("product_id").iterrows():
        p0 = float(prow["list_price"])
        c0 = float(prow["unit_cost"])
        for k, d_k in enumerate(catalog.discount_grid):
            eff_p = p0 * (1.0 - float(d_k))
            margin = eff_p - c0
            d_rows.append(
                {
                    "product_id": int(prow["product_id"]),
                    "segment_id": int(prow["segment_id"]),
                    "tier_k": int(k),
                    "discount_rate": float(d_k),
                    "effective_price": eff_p,
                    "unit_margin": margin,
                    "margin_eligible_8pct": bool(margin >= 0.08 * p0 - 1e-12),
                }
            )

    return OptimisationPolicyInputs(
        config_tier=dgp_cfg.config_tier,
        scenario_id=scenario_id,
        replication_id=int(replication_id),
        track_name=forecast_result.track_name,
        estimator_source=next(iter(policy_estimates.values())).estimator_name,
        t_hist=int(panel.t_hist),
        t_plan=int(future_planning.t_plan),
        plan_start=int(panel.t_hist + 1),
        plan_end=int(panel.t_hist + future_planning.t_plan),
        discount_grid=tuple(catalog.discount_grid),
        product_market_df=pm_df[
            [
                "product_id",
                "market_id",
                "segment_id",
                "segment_name",
                "list_price",
                "unit_cost",
                "baseline_margin_ratio",
                "contribution_margin_d0",
                "powertrain",
                "co2_g_km",
                "prod_ev_score",
                "mu0_hat_quarterly",
                "q_obs_cal_im",
                "r_obs_cal_im",
            ]
        ],
        segment_elasticity_df=seg_df,
        related_pairs_df=catalog.related_pairs.sort_values("pair_id").reset_index(drop=True),
        discount_options_df=pd.DataFrame(d_rows),
        calibration=cal,
    )


def verify_readiness_arithmetic(
    inputs: OptimisationPolicyInputs,
    forecast_result: ForecastRunResult,
    dgp_cfg: DGPConfig,
    raw_estimates: Mapping[int, SegmentEstimate],
) -> Dict[str, Any]:
    """Run independent Part E arithmetic checks on assembled optimisation inputs."""
    pm = inputs.product_market_df
    wdf = forecast_result.weekly_predictions

    # 1. Exact 13-week aggregation identity
    weekly_sum = (
        wdf.groupby(["product_id", "market_id"], as_index=False)["mu0_hat_weekly"]
        .sum()
        .sort_values(["product_id", "market_id"])
        .reset_index(drop=True)
    )
    pm_sorted = pm.sort_values(["product_id", "market_id"]).reset_index(drop=True)
    agg_max_diff = float(
        np.max(np.abs(pm_sorted["mu0_hat_quarterly"].to_numpy() - weekly_sum["mu0_hat_weekly"].to_numpy()))
    )
    if agg_max_diff > 1e-11:
        raise AssertionError(f"13-week aggregation mismatch: max_diff={agg_max_diff}")

    # 2. Unique product-market pair count & horizon count
    n_expected = int(dgp_cfg.panel.n_products * dgp_cfg.panel.n_markets)
    if len(pm) != n_expected or pm.duplicated(subset=["product_id", "market_id"]).any():
        raise AssertionError("Duplicate or missing product-market keys")
    if len(wdf) != n_expected * dgp_cfg.panel.t_plan:
        raise AssertionError("Unexpected weekly prediction row count")

    # 3. Segment-to-product-market elasticity mapping check
    merged_pm_seg = pm.merge(inputs.segment_elasticity_df, on="segment_id", how="left", validate="many_to_one")
    if merged_pm_seg["theta_hat"].isna().any():
        raise AssertionError("Broken segment-to-product-market elasticity mapping")

    # 4. Statistical estimates preserved alongside restricted values
    max_stat_diff = 0.0
    for _, srow in inputs.segment_elasticity_df.iterrows():
        raw_est = raw_estimates[int(srow["segment_id"])]
        max_stat_diff = max(
            max_stat_diff,
            abs(float(srow["theta_hat"]) - float(raw_est.theta_hat)),
            abs(float(srow["ci_stat_low"]) - float(raw_est.ci_stat_low)),
            abs(float(srow["ci_stat_high"]) - float(raw_est.ci_stat_high)),
        )
    if max_stat_diff > 1e-12:
        raise AssertionError(f"Statistical estimates altered: max_diff={max_stat_diff}")

    # 5. Price, unit cost, contribution margin alignment
    margin_diff = float(np.max(np.abs((pm["list_price"] - pm["unit_cost"]) - pm["contribution_margin_d0"])))
    ratio_diff = float(np.max(np.abs(((pm["list_price"] - pm["unit_cost"]) / pm["list_price"]) - pm["baseline_margin_ratio"])))
    if margin_diff > 1e-11 or ratio_diff > 1e-12:
        raise AssertionError(f"Price/cost/margin mismatch: {margin_diff}, {ratio_diff}")

    # 6. Planning horizon, catalog, scenario, replication alignment
    expected_weeks = set(range(dgp_cfg.panel.t_hist + 1, dgp_cfg.panel.t_hist + dgp_cfg.panel.t_plan + 1))
    if set(wdf["week"].unique()) != expected_weeks:
        raise AssertionError("Planning weeks mismatch")
    if len(inputs.discount_grid) != len(dgp_cfg.discount_grid) or inputs.discount_grid != tuple(dgp_cfg.discount_grid):
        raise AssertionError("Discount grid mismatch")

    return {
        "n_product_market_pairs": n_expected,
        "agg_max_diff": agg_max_diff,
        "max_stat_preservation_diff": max_stat_diff,
        "margin_alignment_max_diff": margin_diff,
        "ratio_alignment_max_diff": ratio_diff,
        "plan_weeks": f"{inputs.plan_start}..{inputs.plan_end}",
        "cal_weeks": f"{inputs.calibration.cal_start_week}..{inputs.calibration.cal_end_week}",
    }
