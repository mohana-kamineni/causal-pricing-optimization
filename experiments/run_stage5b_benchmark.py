"""Stage 5B: Final Integrated Discount Policy Benchmark (Fallback-Mid, R=5, 5.0s / 5e-4).

Executes balanced replication blocks rep=0..4 across S1..S4 (20 scenario-replications;
3,240 policy rows + 480 oracle/reference rows = 3,720 total matrix rows) using the
approved Stage 5A computational amendment (configs/optimization_stage5_proposed.yaml).
Reuses verified Stage 2C elasticity estimates and rep=0 cached Stage 3B forecasts with
incremental scenario-replication checkpointing and 4.0-hour runtime budget monitoring.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import psutil

from causal_pricing.config import (
    FormulationId,
    PolicyModeId,
    RegimeId,
    ScenarioId,
    load_dgp_config,
    load_estimators_config,
    load_forecasting_config,
    load_optimization_config,
)
from causal_pricing.dgp import build_catalog_and_markets, simulate_replication
from causal_pricing.estimation import (
    SegmentEstimate,
    fit_adjusted_ols,
    fit_doubleml_plr,
    fit_naive_ols,
    generate_repeated_market_splits,
    prepare_segment_estimation_frame,
)
from causal_pricing.evaluation import (
    build_controlled_policy_inputs,
    compute_min_inventory_certificates,
    compute_policy_regret_metrics,
    evaluate_allocation_ground_truth,
    solve_heterogeneous_oracle,
    solve_segment_oracle,
    summarize_conditional_regret,
)
from causal_pricing.evaluation.evaluator import PreparedGroundTruthEvalData, prepare_ground_truth_eval_data
from causal_pricing.forecasting import (
    compute_accessible_calibration_inputs,
    load_and_verify_stage2c_estimates,
    run_operational_forecast_tracks,
)
from causal_pricing.forecasting.readiness import (
    AccessibleCalibrationInputs,
    OptimisationPolicyInputs,
    build_segment_elasticity_contract_table,
)
from causal_pricing.optimisation import (
    OptimisationInputError,
    build_milp_from_components,
    calibrate_business_constraints,
    compute_discount_coefficient_grid,
    extract_policy_elasticities,
    solve_milp,
    validate_optimisation_inputs,
    verify_decoded_allocation,
)


SCENARIOS: tuple[ScenarioId, ...] = ("S1", "S2", "S3", "S4")
REPLICATIONS: tuple[int, ...] = (0, 1, 2, 3, 4)
ESTIMATORS: tuple[str, ...] = ("M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR")
TRACKS: tuple[str, ...] = ("controlled", "shared_baseline", "estimator_specific")
POLICIES: tuple[PolicyModeId, ...] = ("P1", "P2", "P3")
FORMULATIONS: tuple[FormulationId, ...] = ("Basic", "Coupled")
REGIMES: tuple[RegimeId, ...] = ("L", "M", "T")

WALL_CAP_SEC = 4.0 * 3600.0
OUT_DIR = REPO_ROOT / "results" / "stage5b"
CKPT_DIR = OUT_DIR / "checkpoints"


def _compute_forecast_error_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    err = pred - truth
    denom = float(np.sum(truth))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "bias": float(np.mean(err)),
        "wape": float(np.sum(np.abs(err)) / denom) if denom > 0.0 else float("nan"),
    }


def _discount_stats(tiers: Optional[np.ndarray], d_grid: np.ndarray) -> Dict[str, Any]:
    n_k = len(d_grid)
    if tiers is None:
        out: Dict[str, Any] = {
            "mean_discount_rate": float("nan"),
            "std_discount_rate": float("nan"),
            "pct_zero_discount": float("nan"),
            "pct_max_discount_15": float("nan"),
        }
        for k in range(n_k):
            out[f"count_tier_{k}"] = 0
        return out

    d_sel = d_grid[tiers]
    out = {
        "mean_discount_rate": float(np.mean(d_sel)),
        "std_discount_rate": float(np.std(d_sel)),
        "pct_zero_discount": float(100.0 * np.mean(tiers == 0)),
        "pct_max_discount_15": float(100.0 * np.mean(tiers == (n_k - 1))),
    }
    for k in range(n_k):
        out[f"count_tier_{k}"] = int(np.sum(tiers == k))
    return out


def _ineligibility_reason(
    *,
    execution_failed: bool,
    status: int,
    incumbent_available: bool,
    ground_truth_feasible: bool,
    het_oracle_feasible_gt: bool,
    is_reference_rule: bool,
) -> str:
    if ground_truth_feasible and het_oracle_feasible_gt:
        return "eligible"
    pol_ok = ground_truth_feasible
    if not pol_ok and not het_oracle_feasible_gt:
        if not is_reference_rule and status == 2:
            return "both_policy_and_oracle_infeasible"
        if not is_reference_rule and status == 1 and not incumbent_available:
            return "policy_missing_incumbent_and_oracle_infeasible"
        return "both_policy_gt_infeasible_and_oracle_infeasible"
    if not het_oracle_feasible_gt:
        return "het_oracle_gt_infeasible"
    if execution_failed:
        return "policy_execution_failed"
    if not is_reference_rule and status == 2:
        return "policy_solver_infeasible"
    if not is_reference_rule and status == 1 and not incumbent_available:
        return "policy_missing_incumbent"
    return "policy_gt_infeasible_only"


def _solve_signature(
    *,
    formulation: FormulationId,
    regime: RegimeId,
    mu0_arr: np.ndarray,
    el_active: np.ndarray,
    el_lo: np.ndarray,
    el_hi: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update(f"{formulation}|{regime}|".encode("utf-8"))
    h.update(np.ascontiguousarray(mu0_arr, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(el_active, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(el_lo, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(el_hi, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def _assemble_policy_inputs_from_qdf(
    *,
    dgp_cfg,
    econ_bounds,
    scenario_id: ScenarioId,
    replication_id: int,
    track_name: str,
    panel,
    catalog,
    future_planning,
    cal: AccessibleCalibrationInputs,
    quarterly_df: pd.DataFrame,
    policy_estimates: Dict[int, SegmentEstimate],
) -> OptimisationPolicyInputs:
    prods = catalog.products.copy()
    prods["contribution_margin_d0"] = prods["list_price"] - prods["unit_cost"]
    mkts = catalog.markets[["market_id"]].copy()
    prods["_key"] = 1
    mkts["_key"] = 1
    pm_base = prods.merge(mkts, on="_key").drop(columns=["_key"])
    pm_df = (
        pm_base.merge(
            quarterly_df[["product_id", "market_id", "segment_id", "mu0_hat_quarterly"]],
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
    seg_df = build_segment_elasticity_contract_table(policy_estimates, catalog, econ_bounds)

    d_rows = []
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
        replication_id=replication_id,
        track_name=track_name,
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


def _get_forecasts_for_instance(
    *,
    scen: ScenarioId,
    scen_idx: int,
    rep_id: int,
    dgp_cfg,
    est_cfg,
    fcast_cfg,
    bundle,
    full_estimates: Dict[str, Dict[int, SegmentEstimate]],
    stage3b_summary_df: pd.DataFrame,
) -> Tuple[Dict[Tuple[str, str], pd.DataFrame], List[Dict[str, Any]], float, float, str]:
    """Obtain verified operational forecasts, reusing Stage 3B/4B cache strictly for rep=0."""
    expected_pairs = int(dgp_cfg.panel.n_products * dgp_cfg.panel.n_markets)
    seg_ids = [s.segment_id for s in dgp_cfg.segments]

    if rep_id == 0:
        t0 = time.perf_counter()
        cache_path = REPO_ROOT / "results" / "stage4b_pilot" / "cache" / f"{scen}_rep000_forecasts.csv"
        if not cache_path.exists():
            raise FileNotFoundError(f"Expected Stage 3B/4B verified forecast cache missing: {cache_path}")
        cdf = pd.read_csv(cache_path)
        fc_map: Dict[Tuple[str, str], pd.DataFrame] = {}
        for (trk, est_src), grp in cdf.groupby(["track", "estimator_source"]):
            if len(grp) != expected_pairs:
                raise ValueError(f"Unexpected forecast row count {len(grp)} != {expected_pairs} in {cache_path}")
            fc_map[(str(trk), str(est_src))] = grp.sort_values(["product_id", "market_id"]).reset_index(drop=True)

        # Verify parity against Stage 3B pilot summary and extract exact forecast metrics
        q_truth = (
            bundle.ground_truth.future_weekly_truth.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
            .sum()
            .rename(columns={"true_mu0": "true_mu0_quarterly"})
        )
        fc_summary_rows: List[Dict[str, Any]] = []
        s3b_rows = stage3b_summary_df[
            (stage3b_summary_df["scenario"] == scen) & (stage3b_summary_df["replication"] == 0)
        ]
        for _, rr in s3b_rows.iterrows():
            trk, est_src = str(rr["track"]), str(rr["estimator_source"])
            qm = fc_map[(trk, est_src)].merge(q_truth, on=["product_id", "market_id", "segment_id"], how="inner")
            qm_m = _compute_forecast_error_metrics(
                qm["mu0_hat_quarterly"].to_numpy(float), qm["true_mu0_quarterly"].to_numpy(float)
            )
            if abs(qm_m["wape"] - float(rr["quarterly_wape"])) > 1e-12:
                raise AssertionError(f"Cached forecast WAPE mismatch vs Stage 3B on {scen}/{trk}/{est_src}")
            row_dict = rr.to_dict()
            row_dict["forecast_source_artifact"] = str(cache_path.relative_to(REPO_ROOT))
            fc_summary_rows.append(row_dict)

        return fc_map, fc_summary_rows, 0.0, time.perf_counter() - t0, "reused_stage3b_stage4b_cache"

    # rep_id >= 1: fresh validation-window estimation + Stage 3 forecasting
    t_val0 = time.perf_counter()
    val_estimates: Dict[str, Dict[int, SegmentEstimate]] = {e: {} for e in ESTIMATORS}
    for sid in seg_ids:
        fr_tr = prepare_segment_estimation_frame(bundle.historical, sid, estimation_window="train")
        dml_seed = int(dgp_cfg.root_seed + est_cfg.seed_offset + 500000 + scen_idx * 1000 + rep_id * 100 + sid)
        splits = generate_repeated_market_splits(
            clusters=fr_tr.clusters,
            n_folds=est_cfg.cross_fitting.n_folds,
            n_rep=est_cfg.cross_fitting.n_rep,
            seed=dml_seed,
        )
        val_estimates["M1_Naive_OLS"][sid] = fit_naive_ols(fr_tr, est_cfg)
        val_estimates["M2_Adjusted_OLS"][sid] = fit_adjusted_ols(fr_tr, est_cfg)
        est_m3, _, _, _ = fit_doubleml_plr(fr_tr, est_cfg, seed=dml_seed, splits=splits)
        val_estimates["M3_DoubleML_PLR"][sid] = est_m3
    val_est_sec = time.perf_counter() - t_val0

    t_fc0 = time.perf_counter()
    suite = run_operational_forecast_tracks(
        panel=bundle.historical,
        future_planning=bundle.future_planning,
        val_estimates_by_estimator=val_estimates,
        full_estimates_by_estimator=full_estimates,
        expected_segment_ids=seg_ids,
        forecast_cfg=fcast_cfg,
        econ_bounds=est_cfg.economic_bounds,
        shared_reference_estimator="M3_DoubleML_PLR",
        random_state=rep_id,
    )
    forecast_sec = time.perf_counter() - t_fc0

    w_truth = bundle.ground_truth.future_weekly_truth
    q_truth = (
        w_truth.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
        .sum()
        .rename(columns={"true_mu0": "true_mu0_quarterly"})
    )

    fc_map = {}
    fc_summary_rows = []
    for fr in [suite.shared_baseline] + [suite.estimator_specific[e] for e in ESTIMATORS]:
        w_m = fr.weekly_predictions.merge(
            w_truth[["product_id", "market_id", "segment_id", "week", "true_mu0"]],
            on=["product_id", "market_id", "segment_id", "week"],
            how="inner",
            validate="one_to_one",
        )
        q_m = fr.quarterly_predictions.merge(
            q_truth,
            on=["product_id", "market_id", "segment_id"],
            how="inner",
            validate="one_to_one",
        )
        wm = _compute_forecast_error_metrics(w_m["mu0_hat_weekly"].to_numpy(float), w_m["true_mu0"].to_numpy(float))
        qm = _compute_forecast_error_metrics(q_m["mu0_hat_quarterly"].to_numpy(float), q_m["true_mu0_quarterly"].to_numpy(float))
        phis = list(fr.smearing.phi_by_horizon.values()) if fr.smearing is not None else [float("nan")]

        qdf = fr.quarterly_predictions.sort_values(["product_id", "market_id"]).reset_index(drop=True)
        fc_map[(fr.track_name, fr.estimator_source)] = qdf
        fc_summary_rows.append(
            {
                "config_tier": dgp_cfg.config_tier,
                "scenario": scen,
                "replication": rep_id,
                "track": fr.track_name,
                "estimator_source": fr.estimator_source,
                "status": fr.status,
                "selected_model": fr.selected_model,
                "wape_f1": fr.validation_wape_by_model.get("F1_Seasonal_Trailing_Mean", float("nan")),
                "wape_f2": fr.validation_wape_by_model.get("F2_Panel_Ridge", float("nan")),
                "wape_f3": fr.validation_wape_by_model.get("F3_HGB_Direct", float("nan")),
                "weekly_mae": wm["mae"],
                "weekly_rmse": wm["rmse"],
                "weekly_bias": wm["bias"],
                "weekly_wape": wm["wape"],
                "quarterly_mae": qm["mae"],
                "quarterly_rmse": qm["rmse"],
                "quarterly_bias": qm["bias"],
                "quarterly_wape": qm["wape"],
                "phi_h_mean": float(np.mean(phis)),
                "phi_h_min": float(np.min(phis)),
                "phi_h_max": float(np.max(phis)),
                "nonfinite_smear_res": int(fr.smearing.nonfinite_residual_count) if fr.smearing else 0,
                "clipped_smear_res": int(fr.smearing.clipped_residual_count) if fr.smearing else 0,
                "warnings": "; ".join(fr.warnings),
                "elapsed_sec": fr.elapsed_sec,
                "forecast_source_artifact": "fresh_stage5b_computed",
            }
        )

    return fc_map, fc_summary_rows, val_est_sec, forecast_sec, "fresh_stage5b_computed"


def _run_one_instance(
    *,
    scen: ScenarioId,
    scen_idx: int,
    rep_id: int,
    dgp_cfg,
    est_cfg,
    fcast_cfg,
    opt_cfg,
    catalog,
    stage3b_summary_df: pd.DataFrame,
    proc: psutil.Process,
) -> Dict[str, Any]:
    """Execute or cleanly load checkpoint for one (scenario, replication)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    res_ckpt = CKPT_DIR / f"{scen}_rep{rep_id:03d}_results.csv"
    fc_ckpt = CKPT_DIR / f"{scen}_rep{rep_id:03d}_forecasts.csv"
    prov_ckpt = CKPT_DIR / f"{scen}_rep{rep_id:03d}_provenance.json"

    if res_ckpt.exists() and fc_ckpt.exists() and prov_ckpt.exists():
        prov = json.loads(prov_ckpt.read_text(encoding="utf-8"))
        if prov.get("done") and int(prov.get("n_rows", 0)) == 186 and int(prov.get("n_forecast_rows", 0)) == 4:
            print(f"  [RESUME] Loaded checkpoint {scen} rep={rep_id}", flush=True)
            return {
                "results_df": pd.read_csv(
                    res_ckpt, keep_default_na=False, na_values=["", "nan", "NaN", "None"]
                ),
                "forecasts_df": pd.read_csv(
                    fc_ckpt, keep_default_na=False, na_values=["", "nan", "NaN", "None"]
                ),
                "provenance": prov,
            }

    t_inst0 = time.perf_counter()
    print(f"  [RUN] {scen} rep={rep_id} ...", flush=True)

    t0 = time.perf_counter()
    bundle = simulate_replication(dgp_cfg, scen, rep_id, catalog=catalog)
    dgp_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    aligned = load_and_verify_stage2c_estimates(
        stage2c_dir=REPO_ROOT / "results" / "stage2c",
        dgp_cfg=dgp_cfg,
        est_cfg=est_cfg,
        bundle_historical=bundle.historical,
        scenario_id=scen,
        replication_id=rep_id,
    )
    s2c_sec = time.perf_counter() - t0
    full_estimates = aligned.estimates_by_estimator

    fc_map, fc_summary_rows, val_est_sec, forecast_sec, fc_provenance = _get_forecasts_for_instance(
        scen=scen,
        scen_idx=scen_idx,
        rep_id=rep_id,
        dgp_cfg=dgp_cfg,
        est_cfg=est_cfg,
        fcast_cfg=fcast_cfg,
        bundle=bundle,
        full_estimates=full_estimates,
        stage3b_summary_df=stage3b_summary_df,
    )

    t_inp0 = time.perf_counter()
    cal = compute_accessible_calibration_inputs(
        bundle.historical, bundle.catalog, t_plan=bundle.future_planning.t_plan
    )
    limits_by_regime = {reg: calibrate_business_constraints(cal, opt_cfg, reg) for reg in REGIMES}
    gt_eval_data: PreparedGroundTruthEvalData = prepare_ground_truth_eval_data(bundle)
    d_grid = np.asarray(opt_cfg.discount_grid, dtype=float)
    input_prep_sec = time.perf_counter() - t_inp0

    coeff_sec = 0.0
    build_sec = 0.0
    solve_sec = 0.0
    eval_sec = 0.0
    unique_solves = 0

    rows: List[Dict[str, Any]] = []
    oracle_het_map: Dict[Tuple[FormulationId, RegimeId], Dict[str, Any]] = {}
    oracle_seg_map: Dict[Tuple[FormulationId, RegimeId], Dict[str, Any]] = {}
    zero_tiers = np.zeros((gt_eval_data.n_products, gt_eval_data.n_markets), dtype=int)
    fixed4_k = list(opt_cfg.discount_grid).index(0.04)
    fixed4_tiers = np.full((gt_eval_data.n_products, gt_eval_data.n_markets), fixed4_k, dtype=int)

    # 1. Oracles and Fixed Reference Rules (24 rows per scenario-rep)
    for form in FORMULATIONS:
        for reg in REGIMES:
            lim = limits_by_regime[reg]

            t_o0 = time.perf_counter()
            oh = solve_heterogeneous_oracle(bundle, lim, form, opt_cfg, est_cfg.economic_bounds)
            oh_tot = time.perf_counter() - t_o0
            solve_sec += oh.solve_result.runtime_sec
            build_sec += max(0.0, oh_tot - oh.solve_result.runtime_sec)
            unique_solves += 1

            t_e0 = time.perf_counter()
            oh_gt = evaluate_allocation_ground_truth(
                oh.solve_result.selected_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
            )
            eval_sec += time.perf_counter() - t_e0
            oracle_het_map[(form, reg)] = {"out": oh, "gt": oh_gt}

            t_o0 = time.perf_counter()
            osg = solve_segment_oracle(bundle, lim, form, opt_cfg, est_cfg.economic_bounds)
            osg_tot = time.perf_counter() - t_o0
            solve_sec += osg.solve_result.runtime_sec
            build_sec += max(0.0, osg_tot - osg.solve_result.runtime_sec)
            unique_solves += 1

            t_e0 = time.perf_counter()
            osg_gt = evaluate_allocation_ground_truth(
                osg.solve_result.selected_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
            )
            eval_sec += time.perf_counter() - t_e0
            oracle_seg_map[(form, reg)] = {"out": osg, "gt": osg_gt}

            t_e0 = time.perf_counter()
            z_gt = evaluate_allocation_ground_truth(zero_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data)
            f4_gt = evaluate_allocation_ground_truth(fixed4_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data)
            eval_sec += time.perf_counter() - t_e0

            for rtype, r_tiers, r_solve, r_gt, r_built in [
                ("oracle_het", oh.solve_result.selected_tiers, oh.solve_result, oh_gt, oh.built),
                ("oracle_seg", osg.solve_result.selected_tiers, osg.solve_result, osg_gt, osg.built),
                ("reference_zero_discount", zero_tiers, None, z_gt, None),
                ("reference_fixed_4pct", fixed4_tiers, None, f4_gt, None),
            ]:
                is_ref = r_solve is None
                st_code = -1 if is_ref else r_solve.status
                st_label = "reference_rule" if is_ref else r_solve.status_label
                inc_avail = True if is_ref else r_solve.incumbent_available
                if is_ref:
                    opt_in_feas = bool(r_gt.gt_feasible_for_formulation)
                elif r_solve.incumbent_available and r_solve.z_raw is not None:
                    Az = r_built.A @ r_solve.z_raw
                    opt_in_feas = bool(np.all(Az >= r_built.lb - 1e-6) and np.all(Az <= r_built.ub + 1e-6))
                else:
                    opt_in_feas = False

                reg_metrics = compute_policy_regret_metrics(
                    is_reference_rule=is_ref,
                    execution_failed=False,
                    status=st_code,
                    incumbent_available=inc_avail,
                    optimisation_input_feasible=opt_in_feas,
                    ground_truth_feasible=r_gt.gt_feasible_for_formulation,
                    policy_true_profit_eur=r_gt.true_expected_profit_eur,
                    het_oracle_true_profit_eur=oh_gt.true_expected_profit_eur,
                    het_oracle_dual_bound_eur=oh.solve_result.dual_bound_eur,
                    het_oracle_feasible_gt=oh_gt.gt_feasible_for_formulation,
                    seg_oracle_true_profit_eur=osg_gt.true_expected_profit_eur,
                    seg_oracle_feasible_gt=osg_gt.gt_feasible_for_formulation,
                )
                reason = _ineligibility_reason(
                    execution_failed=False,
                    status=st_code,
                    incumbent_available=inc_avail,
                    ground_truth_feasible=r_gt.gt_feasible_for_formulation,
                    het_oracle_feasible_gt=oh_gt.gt_feasible_for_formulation,
                    is_reference_rule=is_ref,
                )
                inv_cert = (
                    compute_min_inventory_certificates(
                        r_built.coeffs.inventory_units, r_built.coeffs.margin_eligible, lim, opt_cfg
                    )
                    if (not is_ref and st_code == 2)
                    else {
                        "has_inventory_certificate": False,
                        "n_cert_products": 0,
                        "max_min_elig_to_inv_ratio": float("nan"),
                        "total_min_elig_excess_units": float("nan"),
                    }
                )
                d_stats = _discount_stats(r_tiers if inc_avail else None, d_grid)

                rows.append(
                    {
                        "scenario": scen,
                        "replication": rep_id,
                        "row_type": rtype,
                        "track": "oracle_and_reference",
                        "estimator": rtype,
                        "policy_mode": "NA",
                        "formulation": form,
                        "regime": reg,
                        "is_deduplicated_reuse": False,
                        "unique_solve_key": f"{rtype}_{form}_{reg}",
                        "n_vars": int(gt_eval_data.n_products * gt_eval_data.n_markets * gt_eval_data.n_tiers) if is_ref else r_built.n_vars,
                        "n_constraints": 0 if is_ref else r_built.n_constraints,
                        "nnz": 0 if is_ref else r_built.nnz,
                        "optimisation_status": st_code,
                        "optimisation_status_label": st_label,
                        "incumbent_available": inc_avail,
                        "is_proven_optimal": False if is_ref else r_solve.is_proven_optimal,
                        "optimisation_input_feasible": opt_in_feas,
                        "ground_truth_feasible": r_gt.gt_feasible_for_formulation,
                        "gt_basic_feasible": r_gt.gt_basic_feasible,
                        "gt_coupled_feasible": r_gt.gt_coupled_feasible,
                        "failure_category": reg_metrics.failure_category,
                        "ineligibility_reason": reason,
                        "has_inventory_certificate": bool(inv_cert["has_inventory_certificate"]),
                        "n_cert_products": int(inv_cert["n_cert_products"]),
                        "max_min_elig_to_inv_ratio": float(inv_cert["max_min_elig_to_inv_ratio"]),
                        "total_min_elig_excess_units": float(inv_cert["total_min_elig_excess_units"]),
                        "model_predicted_profit_eur": float("nan") if is_ref else r_solve.unscaled_profit_eur,
                        "model_dual_bound_eur": float("nan") if is_ref else r_solve.dual_bound_eur,
                        "model_mip_rel_gap": float("nan") if is_ref else r_solve.mip_rel_gap,
                        "solve_runtime_sec": 0.0 if is_ref else r_solve.runtime_sec,
                        "true_expected_profit_eur": r_gt.true_expected_profit_eur,
                        "true_expected_revenue_eur": r_gt.true_expected_revenue_eur,
                        "true_expected_discount_spend_eur": r_gt.true_expected_discount_spend_eur,
                        "true_expected_demand_units": r_gt.true_expected_demand_units,
                        "global_budget_util": r_gt.global_budget_utilization_ratio,
                        "max_market_budget_util": r_gt.max_market_budget_utilization_ratio,
                        "max_segment_budget_util": r_gt.max_segment_budget_utilization_ratio,
                        "max_inventory_util": r_gt.max_inventory_utilization_ratio,
                        "realized_portfolio_margin_ratio": r_gt.realized_portfolio_margin_ratio,
                        "realized_min_market_bev_share": r_gt.realized_min_market_bev_share,
                        "realized_fleet_co2_g_km": r_gt.realized_fleet_co2_g_km,
                        "min_related_price_gap_eur": r_gt.min_related_price_gap_eur,
                        "max_related_price_gap_eur": r_gt.max_related_price_gap_eur,
                        "price_gap_violations": r_gt.price_gap_violations,
                        "gt_max_abs_violation_eur": r_gt.gt_max_abs_violation_eur,
                        "gt_max_abs_violation_units": r_gt.gt_max_abs_violation_units,
                        "gt_max_rel_violation": r_gt.gt_max_rel_violation,
                        "gt_violated_constraints": "|".join(r_gt.gt_violated_constraints),
                        "opt_violated_constraints": "",
                        "het_oracle_feasible_gt": oh_gt.gt_feasible_for_formulation,
                        "het_oracle_mip_rel_gap": oh.solve_result.mip_rel_gap,
                        "het_oracle_dual_bound_eur": oh.solve_result.dual_bound_eur,
                        "seg_oracle_feasible_gt": osg_gt.gt_feasible_for_formulation,
                        "regret_vs_het_eligible": reg_metrics.regret_vs_het_eligible,
                        "regret_vs_het_oracle_eur": reg_metrics.regret_vs_het_oracle_eur,
                        "regret_vs_het_lower_bound_eur": reg_metrics.regret_vs_het_lower_bound_eur,
                        "rel_regret_vs_het_pct": reg_metrics.rel_regret_vs_het_pct,
                        "het_oracle_bound_slack_eur": reg_metrics.het_oracle_bound_slack_eur,
                        "regret_vs_het_upper_bound_eur": reg_metrics.regret_vs_het_upper_bound_eur,
                        "regret_vs_seg_eligible": reg_metrics.regret_vs_seg_eligible,
                        "regret_vs_seg_oracle_eur": reg_metrics.regret_vs_seg_oracle_eur,
                        "rel_regret_vs_seg_pct": reg_metrics.rel_regret_vs_seg_pct,
                        "raw_profit_diff_vs_het_eur": reg_metrics.raw_profit_diff_vs_het_eur,
                        "weekly_gt_max_diff": r_gt.weekly_verification_max_diff,
                        **d_stats,
                    }
                )

    # 2. Assemble 9 (track, estimator) inputs
    t_inp2 = time.perf_counter()
    inputs_map: Dict[Tuple[str, str], OptimisationPolicyInputs] = {}
    for trk in TRACKS:
        for est_name in ESTIMATORS:
            est_map = full_estimates[est_name]
            if trk == "controlled":
                pin = build_controlled_policy_inputs(
                    dgp_cfg=dgp_cfg,
                    econ_bounds=est_cfg.economic_bounds,
                    bundle=bundle,
                    policy_estimates=est_map,
                    calibration=cal,
                )
            elif trk == "shared_baseline":
                pin = _assemble_policy_inputs_from_qdf(
                    dgp_cfg=dgp_cfg,
                    econ_bounds=est_cfg.economic_bounds,
                    scenario_id=scen,
                    replication_id=rep_id,
                    track_name="shared_baseline",
                    panel=bundle.historical,
                    catalog=bundle.catalog,
                    future_planning=bundle.future_planning,
                    cal=cal,
                    quarterly_df=fc_map[("shared_baseline", "M3_DoubleML_PLR")],
                    policy_estimates=est_map,
                )
            else:
                pin = _assemble_policy_inputs_from_qdf(
                    dgp_cfg=dgp_cfg,
                    econ_bounds=est_cfg.economic_bounds,
                    scenario_id=scen,
                    replication_id=rep_id,
                    track_name="estimator_specific",
                    panel=bundle.historical,
                    catalog=bundle.catalog,
                    future_planning=bundle.future_planning,
                    cal=cal,
                    quarterly_df=fc_map[("estimator_specific", est_name)],
                    policy_estimates=est_map,
                )
            validate_optimisation_inputs(pin, opt_cfg)
            inputs_map[(trk, est_name)] = pin
    input_prep_sec += time.perf_counter() - t_inp2

    # 3. Solve & Evaluate 162 Policy Matrix Combinations with exact mathematical deduplication
    solve_cache: Dict[str, Dict[str, Any]] = {}
    for trk in TRACKS:
        for est_name in ESTIMATORS:
            pin = inputs_map[(trk, est_name)]
            mu0_arr = (
                pin.product_market_df.sort_values(["product_id", "market_id"])["mu0_hat_quarterly"]
                .to_numpy(dtype=float)
            )
            for form in FORMULATIONS:
                for reg in REGIMES:
                    lim = limits_by_regime[reg]
                    oh_gt = oracle_het_map[(form, reg)]["gt"]
                    oh_out = oracle_het_map[(form, reg)]["out"]
                    osg_gt = oracle_seg_map[(form, reg)]["gt"]

                    for pol in POLICIES:
                        try:
                            elasticities = extract_policy_elasticities(
                                pin, pol, opt_cfg, est_cfg.economic_bounds
                            )
                            sig = _solve_signature(
                                formulation=form,
                                regime=reg,
                                mu0_arr=mu0_arr,
                                el_active=elasticities.active_point_elasticity,
                                el_lo=elasticities.robust_low_elasticity,
                                el_hi=elasticities.robust_high_elasticity,
                            )
                        except OptimisationInputError as exc:
                            # Handle failed estimation gracefully without oracle fallback
                            reg_metrics = compute_policy_regret_metrics(
                                is_reference_rule=False,
                                execution_failed=True,
                                status=-2,
                                incumbent_available=False,
                                optimisation_input_feasible=False,
                                ground_truth_feasible=False,
                                policy_true_profit_eur=float("nan"),
                                het_oracle_true_profit_eur=oh_gt.true_expected_profit_eur,
                                het_oracle_dual_bound_eur=oh_out.solve_result.dual_bound_eur,
                                het_oracle_feasible_gt=oh_gt.gt_feasible_for_formulation,
                                seg_oracle_true_profit_eur=osg_gt.true_expected_profit_eur,
                                seg_oracle_feasible_gt=osg_gt.gt_feasible_for_formulation,
                            )
                            d_stats = _discount_stats(None, d_grid)
                            rows.append(
                                {
                                    "scenario": scen,
                                    "replication": rep_id,
                                    "row_type": "policy",
                                    "track": trk,
                                    "estimator": est_name,
                                    "policy_mode": pol,
                                    "formulation": form,
                                    "regime": reg,
                                    "is_deduplicated_reuse": False,
                                    "unique_solve_key": f"failed_{trk}_{est_name}_{pol}_{form}_{reg}",
                                    "n_vars": 5760,
                                    "n_constraints": 0,
                                    "nnz": 0,
                                    "optimisation_status": -2,
                                    "optimisation_status_label": f"input_error:{exc}",
                                    "incumbent_available": False,
                                    "is_proven_optimal": False,
                                    "optimisation_input_feasible": False,
                                    "ground_truth_feasible": False,
                                    "gt_basic_feasible": False,
                                    "gt_coupled_feasible": False,
                                    "failure_category": reg_metrics.failure_category,
                                    "ineligibility_reason": "policy_execution_failed",
                                    "has_inventory_certificate": False,
                                    "n_cert_products": 0,
                                    "max_min_elig_to_inv_ratio": float("nan"),
                                    "total_min_elig_excess_units": float("nan"),
                                    "model_predicted_profit_eur": float("nan"),
                                    "model_dual_bound_eur": float("nan"),
                                    "model_mip_rel_gap": float("nan"),
                                    "solve_runtime_sec": 0.0,
                                    "true_expected_profit_eur": float("nan"),
                                    "true_expected_revenue_eur": float("nan"),
                                    "true_expected_discount_spend_eur": float("nan"),
                                    "true_expected_demand_units": float("nan"),
                                    "global_budget_util": float("nan"),
                                    "max_market_budget_util": float("nan"),
                                    "max_segment_budget_util": float("nan"),
                                    "max_inventory_util": float("nan"),
                                    "realized_portfolio_margin_ratio": float("nan"),
                                    "realized_min_market_bev_share": float("nan"),
                                    "realized_fleet_co2_g_km": float("nan"),
                                    "min_related_price_gap_eur": float("nan"),
                                    "max_related_price_gap_eur": float("nan"),
                                    "price_gap_violations": 0,
                                    "gt_max_abs_violation_eur": float("nan"),
                                    "gt_max_abs_violation_units": float("nan"),
                                    "gt_max_rel_violation": float("nan"),
                                    "gt_violated_constraints": "",
                                    "opt_violated_constraints": "",
                                    "het_oracle_feasible_gt": oh_gt.gt_feasible_for_formulation,
                                    "het_oracle_mip_rel_gap": oh_out.solve_result.mip_rel_gap,
                                    "het_oracle_dual_bound_eur": oh_out.solve_result.dual_bound_eur,
                                    "seg_oracle_feasible_gt": osg_gt.gt_feasible_for_formulation,
                                    "regret_vs_het_eligible": False,
                                    "regret_vs_het_oracle_eur": float("nan"),
                                    "regret_vs_het_lower_bound_eur": float("nan"),
                                    "rel_regret_vs_het_pct": float("nan"),
                                    "het_oracle_bound_slack_eur": reg_metrics.het_oracle_bound_slack_eur,
                                    "regret_vs_het_upper_bound_eur": float("nan"),
                                    "regret_vs_seg_eligible": False,
                                    "regret_vs_seg_oracle_eur": float("nan"),
                                    "rel_regret_vs_seg_pct": float("nan"),
                                    "raw_profit_diff_vs_het_eur": float("nan"),
                                    "weekly_gt_max_diff": float("nan"),
                                    **d_stats,
                                }
                            )
                            continue

                        reused = sig in solve_cache
                        if not reused:
                            t_c0 = time.perf_counter()
                            coeffs = compute_discount_coefficient_grid(pin, elasticities, lim, opt_cfg)
                            coeff_sec += time.perf_counter() - t_c0

                            t_b0 = time.perf_counter()
                            built = build_milp_from_components(pin, coeffs, elasticities, lim, form, opt_cfg)
                            build_sec += time.perf_counter() - t_b0

                            s_res = solve_milp(built, opt_cfg)
                            solve_sec += s_res.runtime_sec
                            unique_solves += 1

                            ver = verify_decoded_allocation(s_res, pin, lim, elasticities, opt_cfg, built)

                            t_e0 = time.perf_counter()
                            gt_rep = evaluate_allocation_ground_truth(
                                s_res.selected_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
                            )
                            eval_sec += time.perf_counter() - t_e0

                            inv_cert = (
                                compute_min_inventory_certificates(
                                    coeffs.inventory_units, coeffs.margin_eligible, lim, opt_cfg
                                )
                                if s_res.status == 2
                                else {
                                    "has_inventory_certificate": False,
                                    "n_cert_products": 0,
                                    "max_min_elig_to_inv_ratio": float("nan"),
                                    "total_min_elig_excess_units": float("nan"),
                                }
                            )
                            d_stats = _discount_stats(
                                s_res.selected_tiers if s_res.incumbent_available else None, d_grid
                            )
                            solve_cache[sig] = {
                                "built": built,
                                "s_res": s_res,
                                "ver": ver,
                                "gt_rep": gt_rep,
                                "inv_cert": inv_cert,
                                "d_stats": d_stats,
                            }
                        else:
                            c_obj = solve_cache[sig]
                            built = c_obj["built"]
                            s_res = c_obj["s_res"]
                            ver = c_obj["ver"]
                            gt_rep = c_obj["gt_rep"]
                            inv_cert = c_obj["inv_cert"]
                            d_stats = c_obj["d_stats"]

                        reg_metrics = compute_policy_regret_metrics(
                            is_reference_rule=False,
                            execution_failed=False,
                            status=s_res.status,
                            incumbent_available=s_res.incumbent_available,
                            optimisation_input_feasible=bool(ver.is_feasible),
                            ground_truth_feasible=gt_rep.gt_feasible_for_formulation,
                            policy_true_profit_eur=gt_rep.true_expected_profit_eur,
                            het_oracle_true_profit_eur=oh_gt.true_expected_profit_eur,
                            het_oracle_dual_bound_eur=oh_out.solve_result.dual_bound_eur,
                            het_oracle_feasible_gt=oh_gt.gt_feasible_for_formulation,
                            seg_oracle_true_profit_eur=osg_gt.true_expected_profit_eur,
                            seg_oracle_feasible_gt=osg_gt.gt_feasible_for_formulation,
                        )
                        reason = _ineligibility_reason(
                            execution_failed=False,
                            status=s_res.status,
                            incumbent_available=s_res.incumbent_available,
                            ground_truth_feasible=gt_rep.gt_feasible_for_formulation,
                            het_oracle_feasible_gt=oh_gt.gt_feasible_for_formulation,
                            is_reference_rule=False,
                        )

                        rows.append(
                            {
                                "scenario": scen,
                                "replication": rep_id,
                                "row_type": "policy",
                                "track": trk,
                                "estimator": est_name,
                                "policy_mode": pol,
                                "formulation": form,
                                "regime": reg,
                                "is_deduplicated_reuse": reused,
                                "unique_solve_key": sig,
                                "n_vars": built.n_vars,
                                "n_constraints": built.n_constraints,
                                "nnz": built.nnz,
                                "optimisation_status": s_res.status,
                                "optimisation_status_label": s_res.status_label,
                                "incumbent_available": s_res.incumbent_available,
                                "is_proven_optimal": s_res.is_proven_optimal,
                                "optimisation_input_feasible": bool(ver.is_feasible),
                                "ground_truth_feasible": gt_rep.gt_feasible_for_formulation,
                                "gt_basic_feasible": gt_rep.gt_basic_feasible,
                                "gt_coupled_feasible": gt_rep.gt_coupled_feasible,
                                "failure_category": reg_metrics.failure_category,
                                "ineligibility_reason": reason,
                                "has_inventory_certificate": bool(inv_cert["has_inventory_certificate"]),
                                "n_cert_products": int(inv_cert["n_cert_products"]),
                                "max_min_elig_to_inv_ratio": float(inv_cert["max_min_elig_to_inv_ratio"]),
                                "total_min_elig_excess_units": float(inv_cert["total_min_elig_excess_units"]),
                                "model_predicted_profit_eur": s_res.unscaled_profit_eur,
                                "model_dual_bound_eur": s_res.dual_bound_eur,
                                "model_mip_rel_gap": s_res.mip_rel_gap,
                                "solve_runtime_sec": 0.0 if reused else s_res.runtime_sec,
                                "true_expected_profit_eur": gt_rep.true_expected_profit_eur,
                                "true_expected_revenue_eur": gt_rep.true_expected_revenue_eur,
                                "true_expected_discount_spend_eur": gt_rep.true_expected_discount_spend_eur,
                                "true_expected_demand_units": gt_rep.true_expected_demand_units,
                                "global_budget_util": gt_rep.global_budget_utilization_ratio,
                                "max_market_budget_util": gt_rep.max_market_budget_utilization_ratio,
                                "max_segment_budget_util": gt_rep.max_segment_budget_utilization_ratio,
                                "max_inventory_util": gt_rep.max_inventory_utilization_ratio,
                                "realized_portfolio_margin_ratio": gt_rep.realized_portfolio_margin_ratio,
                                "realized_min_market_bev_share": gt_rep.realized_min_market_bev_share,
                                "realized_fleet_co2_g_km": gt_rep.realized_fleet_co2_g_km,
                                "min_related_price_gap_eur": gt_rep.min_related_price_gap_eur,
                                "max_related_price_gap_eur": gt_rep.max_related_price_gap_eur,
                                "price_gap_violations": gt_rep.price_gap_violations,
                                "gt_max_abs_violation_eur": gt_rep.gt_max_abs_violation_eur,
                                "gt_max_abs_violation_units": gt_rep.gt_max_abs_violation_units,
                                "gt_max_rel_violation": gt_rep.gt_max_rel_violation,
                                "gt_violated_constraints": "|".join(gt_rep.gt_violated_constraints),
                                "opt_violated_constraints": "|".join(ver.violated_constraints),
                                "het_oracle_feasible_gt": oh_gt.gt_feasible_for_formulation,
                                "het_oracle_mip_rel_gap": oh_out.solve_result.mip_rel_gap,
                                "het_oracle_dual_bound_eur": oh_out.solve_result.dual_bound_eur,
                                "seg_oracle_feasible_gt": osg_gt.gt_feasible_for_formulation,
                                "regret_vs_het_eligible": reg_metrics.regret_vs_het_eligible,
                                "regret_vs_het_oracle_eur": reg_metrics.regret_vs_het_oracle_eur,
                                "regret_vs_het_lower_bound_eur": reg_metrics.regret_vs_het_lower_bound_eur,
                                "rel_regret_vs_het_pct": reg_metrics.rel_regret_vs_het_pct,
                                "het_oracle_bound_slack_eur": reg_metrics.het_oracle_bound_slack_eur,
                                "regret_vs_het_upper_bound_eur": reg_metrics.regret_vs_het_upper_bound_eur,
                                "regret_vs_seg_eligible": reg_metrics.regret_vs_seg_eligible,
                                "regret_vs_seg_oracle_eur": reg_metrics.regret_vs_seg_oracle_eur,
                                "rel_regret_vs_seg_pct": reg_metrics.rel_regret_vs_seg_pct,
                                "raw_profit_diff_vs_het_eur": reg_metrics.raw_profit_diff_vs_het_eur,
                                "weekly_gt_max_diff": gt_rep.weekly_verification_max_diff,
                                **d_stats,
                            }
                        )

    res_df = pd.DataFrame(rows)
    fc_df = pd.DataFrame(fc_summary_rows)
    inst_total_sec = time.perf_counter() - t_inst0
    mem_info = proc.memory_info()

    provenance = {
        "done": True,
        "scenario": scen,
        "replication": rep_id,
        "n_rows": int(len(res_df)),
        "n_forecast_rows": int(len(fc_df)),
        "stage2c_source": f"results/stage2c/checkpoints/{scen}_rep{rep_id:03d}.csv",
        "stage2c_max_ols_theta_diff": float(aligned.max_ols_theta_diff),
        "stage2c_max_ols_se_diff": float(aligned.max_ols_se_diff),
        "stage2c_verified_dml_splits": int(aligned.verified_dml_split_hashes),
        "forecast_provenance": fc_provenance,
        "dgp_sec": float(dgp_sec),
        "stage2c_verify_sec": float(s2c_sec),
        "val_est_sec": float(val_est_sec),
        "forecast_sec": float(forecast_sec),
        "input_prep_sec": float(input_prep_sec),
        "coeff_build_sec": float(coeff_sec),
        "milp_build_sec": float(build_sec),
        "solver_sec": float(solve_sec),
        "evaluation_sec": float(eval_sec),
        "instance_total_sec": float(inst_total_sec),
        "unique_solves": int(unique_solves),
        "rss_mb": float(mem_info.rss / (1024.0 * 1024.0)),
        "peak_wset_mb": float(getattr(mem_info, "peak_wset", mem_info.rss) / (1024.0 * 1024.0)),
    }

    res_df.to_csv(res_ckpt, index=False)
    fc_df.to_csv(fc_ckpt, index=False)
    prov_ckpt.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(
        f"  [DONE] {scen} rep={rep_id}: gt_feas_pol={int(res_df[res_df['row_type']=='policy']['ground_truth_feasible'].sum())}/162, "
        f"solve={solve_sec:.1f}s, total={inst_total_sec:.1f}s",
        flush=True,
    )
    return {"results_df": res_df, "forecasts_df": fc_df, "provenance": provenance}


def _paired_comparison(
    pol_df: pd.DataFrame,
    name: str,
    filter_a: Dict[str, Any],
    filter_b: Dict[str, Any],
    join_cols: List[str],
) -> Dict[str, Any]:
    """Compute strictly common-eligible replication-level paired regret & profit comparisons."""
    sub_a = pol_df.copy()
    for k, v in filter_a.items():
        sub_a = sub_a[sub_a[k] == v]
    sub_b = pol_df.copy()
    for k, v in filter_b.items():
        sub_b = sub_b[sub_b[k] == v]

    m = sub_a.merge(sub_b, on=join_cols, suffixes=("_a", "_b"))
    common = m[m["regret_vs_het_eligible_a"] & m["regret_vs_het_eligible_b"]].copy()
    if len(common) == 0:
        return {
            "comparison": name,
            "n_total_paired_cells": int(len(m)),
            "n_common_eligible_cells": 0,
            "n_reps_with_common": 0,
            "mean_regret_a_eur": float("nan"),
            "mean_regret_b_eur": float("nan"),
            "rep_mean_diff_a_minus_b_eur": float("nan"),
            "rep_sd_diff_eur": float("nan"),
            "rep_mcse_diff_eur": float("nan"),
            "pct_cells_a_lower_regret": float("nan"),
        }

    common["diff_regret_eur"] = common["regret_vs_het_oracle_eur_a"] - common["regret_vs_het_oracle_eur_b"]
    # Replication-level averaging: average within each replication first before computing SD/MCSE
    rep_agg = common.groupby("replication", as_index=False).agg(
        reg_a=("regret_vs_het_oracle_eur_a", "mean"),
        reg_b=("regret_vs_het_oracle_eur_b", "mean"),
        diff=("diff_regret_eur", "mean"),
    )
    n_r = len(rep_agg)
    sd_diff = float(rep_agg["diff"].std(ddof=1)) if n_r > 1 else float("nan")
    mcse_diff = float(sd_diff / np.sqrt(n_r)) if (n_r > 1 and np.isfinite(sd_diff)) else float("nan")

    return {
        "comparison": name,
        "n_total_paired_cells": int(len(m)),
        "n_common_eligible_cells": int(len(common)),
        "n_reps_with_common": int(n_r),
        "mean_regret_a_eur": float(rep_agg["reg_a"].mean()),
        "mean_regret_b_eur": float(rep_agg["reg_b"].mean()),
        "rep_mean_diff_a_minus_b_eur": float(rep_agg["diff"].mean()),
        "rep_sd_diff_eur": sd_diff,
        "rep_mcse_diff_eur": mcse_diff,
        "pct_cells_a_lower_regret": float(100.0 * np.mean(common["diff_regret_eur"] < 0.0)),
    }


def aggregate_and_save_all(
    all_df: pd.DataFrame,
    fc_df: pd.DataFrame,
    prov_list: List[Dict[str, Any]],
    dgp_cfg,
    opt_cfg,
    total_wall_sec: float,
    stopped_early: bool,
) -> None:
    """Build and write all Stage 5B summary, statistical, diagnostic, and provenance tables."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    key_cols = ["scenario", "replication", "row_type", "track", "estimator", "policy_mode", "formulation", "regime"]
    if all_df.duplicated(subset=key_cols).any():
        raise AssertionError("Duplicate primary keys in Stage 5B matrix!")

    pol_df = all_df[all_df["row_type"] == "policy"].copy()
    orc_ref_df = all_df[all_df["row_type"] != "policy"].copy()

    all_df.to_csv(OUT_DIR / "stage5b_all_results.csv", index=False)
    pol_df.to_csv(OUT_DIR / "stage5b_policy_results.csv", index=False)
    orc_ref_df.to_csv(OUT_DIR / "stage5b_oracle_reference_results.csv", index=False)
    fc_df.to_csv(OUT_DIR / "stage5b_forecast_summary.csv", index=False)

    # 1. Solver Status Summary
    status_sum = (
        pol_df.groupby(["scenario", "formulation", "regime", "optimisation_status_label"], as_index=False)
        .agg(
            n_rows=("unique_solve_key", "count"),
            n_unique=("is_deduplicated_reuse", lambda s: int((~s).sum())),
            mean_solve_sec=("solve_runtime_sec", "mean"),
            max_mip_gap=("model_mip_rel_gap", "max"),
        )
    )
    status_sum.to_csv(OUT_DIR / "stage5b_solver_status_summary.csv", index=False)

    # 2. Ground-Truth Feasibility Summary (all-instance vs conditional on feasible het_oracle)
    feas_rows = []
    for (trk, est, pol, form, reg), sub in pol_df.groupby(["track", "estimator", "policy_mode", "formulation", "regime"]):
        cond_orc = sub[sub["het_oracle_feasible_gt"]]
        feas_rows.append(
            {
                "track": trk,
                "estimator": est,
                "policy_mode": pol,
                "formulation": form,
                "regime": reg,
                "n_total": int(len(sub)),
                "n_incumbent": int(sub["incumbent_available"].sum()),
                "missing_incumbent_rate": float(1.0 - sub["incumbent_available"].mean()),
                "n_opt_input_feasible": int(sub["optimisation_input_feasible"].sum()),
                "opt_input_feas_rate": float(sub["optimisation_input_feasible"].mean()),
                "n_gt_feasible": int(sub["ground_truth_feasible"].sum()),
                "all_instance_gt_feas_rate": float(sub["ground_truth_feasible"].mean()),
                "n_het_oracle_gt_feasible": int(len(cond_orc)),
                "cond_gt_feas_given_oracle_rate": float(cond_orc["ground_truth_feasible"].mean()) if len(cond_orc) > 0 else float("nan"),
            }
        )
    pd.DataFrame(feas_rows).to_csv(OUT_DIR / "stage5b_gt_feasibility_summary.csv", index=False)

    # 3. Conditional Regret & Bounds Tables
    cond_full = summarize_conditional_regret(pol_df, ["track", "estimator", "policy_mode", "formulation", "regime"])
    cond_marginal = summarize_conditional_regret(pol_df, ["formulation", "regime", "track", "policy_mode"])
    cond_full.to_csv(OUT_DIR / "stage5b_conditional_regret_summary.csv", index=False)
    cond_marginal.to_csv(OUT_DIR / "stage5b_conditional_regret_by_regime.csv", index=False)

    elig = pol_df[pol_df["regret_vs_het_eligible"]].copy()
    if len(elig) > 0:
        b_tab = (
            elig.groupby(["track", "estimator", "policy_mode", "formulation", "regime"], as_index=False)
            .agg(
                n_eligible=("regret_vs_het_oracle_eur", "count"),
                mean_incumbent_regret_eur=("regret_vs_het_oracle_eur", "mean"),
                mean_lower_regret_eur=("regret_vs_het_lower_bound_eur", "mean"),
                mean_upper_regret_eur=("regret_vs_het_upper_bound_eur", "mean"),
                mean_oracle_bound_slack_eur=("het_oracle_bound_slack_eur", "mean"),
                min_L_minus_P_eur=("regret_vs_het_oracle_eur", "min"),
                min_U_minus_P_eur=("regret_vs_het_upper_bound_eur", "min"),
                max_oracle_mip_gap=("het_oracle_mip_rel_gap", "max"),
            )
        )
    else:
        b_tab = pd.DataFrame()
    b_tab.to_csv(OUT_DIR / "stage5b_regret_bounds_summary.csv", index=False)

    # 4. Replication-Level Aggregates (individual R=5 reps + across-rep mean/SD/MCSE)
    rep_cell_rows = []
    for (trk, est, pol, form, reg, rep), sub in pol_df.groupby(
        ["track", "estimator", "policy_mode", "formulation", "regime", "replication"]
    ):
        el_sub = sub[sub["regret_vs_het_eligible"]]
        rep_cell_rows.append(
            {
                "track": trk,
                "estimator": est,
                "policy_mode": pol,
                "formulation": form,
                "regime": reg,
                "replication": int(rep),
                "n_scenarios": int(len(sub)),
                "gt_feas_rate_within_rep": float(sub["ground_truth_feasible"].mean()),
                "opt_input_feas_rate_within_rep": float(sub["optimisation_input_feasible"].mean()),
                "n_regret_eligible": int(len(el_sub)),
                "mean_regret_het_eur": float(el_sub["regret_vs_het_oracle_eur"].mean()) if len(el_sub) > 0 else float("nan"),
                "mean_rel_regret_pct": float(el_sub["rel_regret_vs_het_pct"].mean()) if len(el_sub) > 0 else float("nan"),
            }
        )
    rep_df = pd.DataFrame(rep_cell_rows)
    rep_df.to_csv(OUT_DIR / "stage5b_replication_individual_metrics.csv", index=False)

    rep_agg = (
        rep_df.groupby(["track", "estimator", "policy_mode", "formulation", "regime"], as_index=False)
        .agg(
            n_reps=("replication", "count"),
            mean_gt_feas_rate=("gt_feas_rate_within_rep", "mean"),
            sd_gt_feas_rate=("gt_feas_rate_within_rep", lambda s: float(s.std(ddof=1)) if len(s) > 1 else float("nan")),
            mcse_gt_feas_rate=("gt_feas_rate_within_rep", lambda s: float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else float("nan")),
            n_reps_with_eligible=("mean_regret_het_eur", lambda s: int(s.notna().sum())),
            rep_mean_regret_eur=("mean_regret_het_eur", "mean"),
            rep_sd_regret_eur=("mean_regret_het_eur", lambda s: float(s.dropna().std(ddof=1)) if s.notna().sum() > 1 else float("nan")),
            rep_mcse_regret_eur=("mean_regret_het_eur", lambda s: float(s.dropna().std(ddof=1) / np.sqrt(s.notna().sum())) if s.notna().sum() > 1 else float("nan")),
            rep_mean_rel_regret_pct=("mean_rel_regret_pct", "mean"),
        )
    )
    rep_agg.to_csv(OUT_DIR / "stage5b_replication_aggregates.csv", index=False)

    # 5. Common-Eligible Paired Comparisons (Part H)
    paired_list = [
        _paired_comparison(pol_df, "Controlled Basic L: P3 vs P1", {"track": "controlled", "formulation": "Basic", "regime": "L", "policy_mode": "P3"}, {"track": "controlled", "formulation": "Basic", "regime": "L", "policy_mode": "P1"}, ["scenario", "replication", "estimator"]),
        _paired_comparison(pol_df, "Controlled Basic L: P3 vs P2", {"track": "controlled", "formulation": "Basic", "regime": "L", "policy_mode": "P3"}, {"track": "controlled", "formulation": "Basic", "regime": "L", "policy_mode": "P2"}, ["scenario", "replication", "estimator"]),
        _paired_comparison(pol_df, "Controlled Coupled L: P3 vs P1", {"track": "controlled", "formulation": "Coupled", "regime": "L", "policy_mode": "P3"}, {"track": "controlled", "formulation": "Coupled", "regime": "L", "policy_mode": "P1"}, ["scenario", "replication", "estimator"]),
        _paired_comparison(pol_df, "Controlled Coupled L: P3 vs P2", {"track": "controlled", "formulation": "Coupled", "regime": "L", "policy_mode": "P3"}, {"track": "controlled", "formulation": "Coupled", "regime": "L", "policy_mode": "P2"}, ["scenario", "replication", "estimator"]),
        _paired_comparison(pol_df, "Controlled L: P3 vs P1 (all)", {"track": "controlled", "regime": "L", "policy_mode": "P3"}, {"track": "controlled", "regime": "L", "policy_mode": "P1"}, ["scenario", "replication", "estimator", "formulation"]),
        _paired_comparison(pol_df, "Shared-Baseline L: P3 vs P1", {"track": "shared_baseline", "regime": "L", "policy_mode": "P3"}, {"track": "shared_baseline", "regime": "L", "policy_mode": "P1"}, ["scenario", "replication", "estimator", "formulation"]),
        _paired_comparison(pol_df, "Regime L: Controlled vs Shared-Baseline", {"track": "controlled", "regime": "L"}, {"track": "shared_baseline", "regime": "L"}, ["scenario", "replication", "estimator", "policy_mode", "formulation"]),
        _paired_comparison(pol_df, "Regime L: Shared-Baseline vs Estimator-Specific", {"track": "shared_baseline", "regime": "L"}, {"track": "estimator_specific", "regime": "L"}, ["scenario", "replication", "estimator", "policy_mode", "formulation"]),
        _paired_comparison(pol_df, "Controlled L: M3_DoubleML_PLR vs M2_Adjusted_OLS", {"track": "controlled", "regime": "L", "estimator": "M3_DoubleML_PLR"}, {"track": "controlled", "regime": "L", "estimator": "M2_Adjusted_OLS"}, ["scenario", "replication", "policy_mode", "formulation"]),
        _paired_comparison(pol_df, "Controlled L: M3_DoubleML_PLR vs M1_Naive_OLS", {"track": "controlled", "regime": "L", "estimator": "M3_DoubleML_PLR"}, {"track": "controlled", "regime": "L", "estimator": "M1_Naive_OLS"}, ["scenario", "replication", "policy_mode", "formulation"]),
        _paired_comparison(pol_df, "Shared-Baseline L: M3_DoubleML_PLR vs M2_Adjusted_OLS", {"track": "shared_baseline", "regime": "L", "estimator": "M3_DoubleML_PLR"}, {"track": "shared_baseline", "regime": "L", "estimator": "M2_Adjusted_OLS"}, ["scenario", "replication", "policy_mode", "formulation"]),
        _paired_comparison(pol_df, "Shared-Baseline L: M3_DoubleML_PLR vs M1_Naive_OLS", {"track": "shared_baseline", "regime": "L", "estimator": "M3_DoubleML_PLR"}, {"track": "shared_baseline", "regime": "L", "estimator": "M1_Naive_OLS"}, ["scenario", "replication", "policy_mode", "formulation"]),
        _paired_comparison(pol_df, "Regime L: Coupled vs Basic", {"regime": "L", "formulation": "Coupled"}, {"regime": "L", "formulation": "Basic"}, ["scenario", "replication", "track", "estimator", "policy_mode"]),
    ]
    pd.DataFrame(paired_list).to_csv(OUT_DIR / "stage5b_paired_comparisons.csv", index=False)

    # 6. Constraint Violation Diagnostics
    viol_rows = []
    for (scen, form, reg, trk), sub in pol_df.groupby(["scenario", "formulation", "regime", "track"]):
        v_series = sub["gt_violated_constraints"].fillna("").astype(str)
        viol_rows.append(
            {
                "scenario": scen,
                "formulation": form,
                "regime": reg,
                "track": trk,
                "n_rows": int(len(sub)),
                "n_solver_infeasible": int((sub["optimisation_status"] == 2).sum()),
                "n_inv_certificate": int(sub["has_inventory_certificate"].sum()),
                "n_gt_inventory_viol": int(v_series.str.contains("product_inventory").sum()),
                "n_gt_budget_viol": int(v_series.str.contains("budget").sum()),
                "n_gt_bev_floor_viol": int(v_series.str.contains("market_bev_floor").sum()),
                "n_gt_fleet_co2_viol": int(v_series.str.contains("fleet_co2_cap").sum()),
                "n_gt_price_gap_viol": int(v_series.str.contains("price_gap").sum()),
                "n_gt_pm_viol": int(v_series.str.contains("portfolio_margin").sum()),
                "max_gt_violation_eur": float(sub["gt_max_abs_violation_eur"].max()),
                "max_gt_violation_units": float(sub["gt_max_abs_violation_units"].max()),
            }
        )
    pd.DataFrame(viol_rows).to_csv(OUT_DIR / "stage5b_constraint_violation_diagnostics.csv", index=False)

    # 7. Discount Allocation Summary
    disc_sum = (
        pol_df[pol_df["incumbent_available"]]
        .groupby(["track", "estimator", "policy_mode", "formulation", "regime"], as_index=False)
        .agg(
            n_incumbent=("mean_discount_rate", "count"),
            mean_discount_rate=("mean_discount_rate", "mean"),
            mean_pct_zero_discount=("pct_zero_discount", "mean"),
            mean_pct_max_discount_15=("pct_max_discount_15", "mean"),
            mean_global_budget_util=("global_budget_util", "mean"),
            mean_max_inventory_util=("max_inventory_util", "mean"),
            mean_fleet_co2=("realized_fleet_co2_g_km", "mean"),
            mean_min_bev_share=("realized_min_market_bev_share", "mean"),
        )
    )
    disc_sum.to_csv(OUT_DIR / "stage5b_discount_allocation_summary.csv", index=False)

    # 8. Runtime, Provenance, Snapshot
    rt_df = pd.DataFrame(prov_list)
    rt_df.to_csv(OUT_DIR / "stage5b_runtime_memory_log.csv", index=False)
    rt_df[
        [
            "scenario",
            "replication",
            "stage2c_source",
            "stage2c_max_ols_theta_diff",
            "stage2c_max_ols_se_diff",
            "stage2c_verified_dml_splits",
            "forecast_provenance",
        ]
    ].to_csv(OUT_DIR / "stage5b_artifact_reuse_manifest.csv", index=False)

    sum_instance_sec = float(rt_df["instance_total_sec"].sum()) if len(rt_df) else 0.0
    snap = {
        "stage": "Stage 5B Integrated Discount Policy Benchmark",
        "config_tier": dgp_cfg.config_tier,
        "replications": list(REPLICATIONS),
        "scenarios": list(SCENARIOS),
        "solver_amendment": {
            "time_limit": opt_cfg.solver.time_limit,
            "mip_rel_gap": opt_cfg.solver.mip_rel_gap,
            "presolve": opt_cfg.solver.presolve,
        },
        "p2_conservative_mode": opt_cfg.p2_conservative_mode,
        "n_total_rows": int(len(all_df)),
        "n_policy_rows": int(len(pol_df)),
        "n_oracle_ref_rows": int(len(orc_ref_df)),
        "policy_status_counts": {str(k): int(v) for k, v in pol_df["optimisation_status_label"].value_counts().items()},
        "policy_failure_categories": {str(k): int(v) for k, v in pol_df["failure_category"].value_counts().items()},
        "n_policy_gt_feasible": int(pol_df["ground_truth_feasible"].sum()),
        "n_policy_regret_het_eligible": int(pol_df["regret_vs_het_eligible"].sum()),
        "sum_instance_total_sec": sum_instance_sec,
        "sum_instance_total_hours": float(sum_instance_sec / 3600.0),
        "total_wall_sec": float(total_wall_sec),
        "total_wall_hours": float(total_wall_sec / 3600.0),
        "stopped_early_4h_cap": bool(stopped_early),
        "peak_process_wset_mb": float(rt_df["peak_wset_mb"].max()) if len(rt_df) else 0.0,
    }
    (OUT_DIR / "stage5b_config_snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    (OUT_DIR / "stage5b_runtime_summary.json").write_text(
        json.dumps(
            {
                "sum_instance_total_sec": sum_instance_sec,
                "sum_instance_total_hours": float(sum_instance_sec / 3600.0),
                "total_wall_sec": float(total_wall_sec),
                "total_wall_hours": float(total_wall_sec / 3600.0),
                "sum_solver_sec": float(rt_df["solver_sec"].sum()),
                "sum_val_est_sec": float(rt_df["val_est_sec"].sum()),
                "sum_forecast_sec": float(rt_df["forecast_sec"].sum()),
                "sum_eval_sec": float(rt_df["evaluation_sec"].sum()),
                "total_unique_milp_solves": int(rt_df["unique_solves"].sum()),
                "peak_process_wset_mb": float(rt_df["peak_wset_mb"].max()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(snap, indent=2), flush=True)


def main() -> None:
    t_wall0 = time.perf_counter()
    proc = psutil.Process(os.getpid())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")
    est_base = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    est_cfg = est_base.model_copy(
        update={"cross_fitting": est_base.cross_fitting.model_copy(update={"n_rep": 1})}
    )
    fcast_cfg = load_forecasting_config(REPO_ROOT / "configs" / "forecasting.yaml")
    opt_cfg = load_optimization_config(REPO_ROOT / "configs" / "optimization_stage5_proposed.yaml")

    stage3b_summary_df = pd.read_csv(REPO_ROOT / "results" / "stage3b_pilot" / "pilot_forecast_summary.csv")
    catalog = build_catalog_and_markets(dgp_cfg)

    all_res_frames: List[pd.DataFrame] = []
    all_fc_frames: List[pd.DataFrame] = []
    prov_list: List[Dict[str, Any]] = []
    stopped_early = False

    for rep_id in REPLICATIONS:
        print(f"=== Replication Block rep={rep_id} ===", flush=True)
        for scen_idx, scen in enumerate(SCENARIOS):
            elapsed_total = time.perf_counter() - t_wall0
            if elapsed_total > WALL_CAP_SEC - 120.0:
                print(f"[STOP] Wall cap approached ({elapsed_total:.1f}s); stopping before {scen} rep={rep_id}.", flush=True)
                stopped_early = True
                break
            out = _run_one_instance(
                scen=scen,
                scen_idx=scen_idx,
                rep_id=rep_id,
                dgp_cfg=dgp_cfg,
                est_cfg=est_cfg,
                fcast_cfg=fcast_cfg,
                opt_cfg=opt_cfg,
                catalog=catalog,
                stage3b_summary_df=stage3b_summary_df,
                proc=proc,
            )
            all_res_frames.append(out["results_df"])
            all_fc_frames.append(out["forecasts_df"])
            prov_list.append(out["provenance"])
        if stopped_early:
            break

    all_df = pd.concat(all_res_frames, ignore_index=True)
    fc_df = pd.concat(all_fc_frames, ignore_index=True)
    aggregate_and_save_all(
        all_df=all_df,
        fc_df=fc_df,
        prov_list=prov_list,
        dgp_cfg=dgp_cfg,
        opt_cfg=opt_cfg,
        total_wall_sec=time.perf_counter() - t_wall0,
        stopped_early=stopped_early,
    )


if __name__ == "__main__":
    main()
