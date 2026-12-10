"""Stage 4B Pilot: Fallback-Mid (S1..S4, rep=0) Oracles, Policies, Ground-Truth Evaluation & Diagnostics.

Strictly scoped to the four Stage 3B pilot instances (no R=20 matrix, no scalability grid).
Reuses verified Stage 2C elasticity estimates and cached/verified Stage 3B forecasts.
Computes exact weekly heterogeneous & segment oracles, independent ground-truth
evaluation, conditional regret without zero-imputation, non-invasive infeasibility
diagnostics, and R=20 runtime projection.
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
    run_non_invasive_slack_diagnosis,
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
    CalibratedConstraints,
    OptimisationInputError,
    build_milp_from_components,
    calibrate_business_constraints,
    compute_discount_coefficient_grid,
    extract_policy_elasticities,
    solve_milp,
    validate_optimisation_inputs,
    verify_decoded_allocation,
)


PILOT_SCENARIOS: tuple[ScenarioId, ...] = ("S1", "S2", "S3", "S4")
PILOT_REP = 0
ESTIMATORS: tuple[str, ...] = ("M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR")
TRACKS: tuple[str, ...] = ("controlled", "shared_baseline", "estimator_specific")
POLICIES: tuple[PolicyModeId, ...] = ("P1", "P2", "P3")
FORMULATIONS: tuple[FormulationId, ...] = ("Basic", "Coupled")
REGIMES: tuple[RegimeId, ...] = ("L", "M", "T")

OUT_DIR = REPO_ROOT / "results" / "stage4b_pilot"
CACHE_DIR = OUT_DIR / "cache"


def _load_or_build_verified_forecasts(
    *,
    scen: ScenarioId,
    scen_idx: int,
    dgp_cfg,
    est_cfg,
    fcast_cfg,
    bundle,
    full_estimates: Dict[str, Dict[int, SegmentEstimate]],
    stage3b_summary_df: pd.DataFrame,
) -> Tuple[Dict[Tuple[str, str], pd.DataFrame], float, Dict[str, Any]]:
    """Load cached quarterly forecasts if verified, else compute once and verify Stage 3B parity."""
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{scen}_rep{PILOT_REP:03d}_forecasts.csv"

    expected_pairs = int(dgp_cfg.panel.n_products * dgp_cfg.panel.n_markets)
    if cache_path.exists():
        cached_df = pd.read_csv(cache_path)
        fc_map: Dict[Tuple[str, str], pd.DataFrame] = {}
        for (trk, est_src), grp in cached_df.groupby(["track", "estimator_source"]):
            if len(grp) == expected_pairs:
                fc_map[(str(trk), str(est_src))] = grp.sort_values(["product_id", "market_id"]).reset_index(drop=True)
        if ("shared_baseline", "M3_DoubleML_PLR") in fc_map and all(
            ("estimator_specific", e) in fc_map for e in ESTIMATORS
        ):
            return fc_map, time.perf_counter() - t0, {"reused_disk_cache": True}

    # Compute using identical Stage 3B deterministic validation splits & forecasting random_state
    seg_ids = [s.segment_id for s in dgp_cfg.segments]
    val_estimates: Dict[str, Dict[int, SegmentEstimate]] = {e: {} for e in ESTIMATORS}
    for sid in seg_ids:
        fr_tr = prepare_segment_estimation_frame(bundle.historical, sid, estimation_window="train")
        dml_seed = int(dgp_cfg.root_seed + est_cfg.seed_offset + 500000 + scen_idx * 1000 + PILOT_REP * 100 + sid)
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

    suite = run_operational_forecast_tracks(
        panel=bundle.historical,
        future_planning=bundle.future_planning,
        val_estimates_by_estimator=val_estimates,
        full_estimates_by_estimator=full_estimates,
        expected_segment_ids=seg_ids,
        forecast_cfg=fcast_cfg,
        econ_bounds=est_cfg.economic_bounds,
        shared_reference_estimator="M3_DoubleML_PLR",
        random_state=PILOT_REP,
    )

    # Verify exact numerical parity against Stage 3B pilot summary CSV
    q_truth = (
        bundle.ground_truth.future_weekly_truth.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
        .sum()
        .rename(columns={"true_mu0": "true_mu0_quarterly"})
    )
    all_runs = [suite.shared_baseline] + [suite.estimator_specific[e] for e in ESTIMATORS]
    fc_frames: List[pd.DataFrame] = []
    fc_map = {}
    max_wape_diff = 0.0
    for fr in all_runs:
        ref_row = stage3b_summary_df[
            (stage3b_summary_df["scenario"] == scen)
            & (stage3b_summary_df["replication"] == PILOT_REP)
            & (stage3b_summary_df["track"] == fr.track_name)
            & (stage3b_summary_df["estimator_source"] == fr.estimator_source)
        ]
        if len(ref_row) != 1:
            raise AssertionError(f"Expected 1 Stage 3B reference row for {scen}/{fr.track_name}/{fr.estimator_source}")
        rr = ref_row.iloc[0]
        if str(rr["selected_model"]) != str(fr.selected_model):
            raise AssertionError(f"Forecast model mismatch vs Stage 3B: {fr.selected_model} != {rr['selected_model']}")
        qm = fr.quarterly_predictions.merge(q_truth, on=["product_id", "market_id", "segment_id"], how="inner")
        err = qm["mu0_hat_quarterly"].to_numpy() - qm["true_mu0_quarterly"].to_numpy()
        q_wape = float(np.sum(np.abs(err)) / np.sum(qm["true_mu0_quarterly"].to_numpy()))
        diff_w = abs(q_wape - float(rr["quarterly_wape"]))
        max_wape_diff = max(max_wape_diff, diff_w)
        if diff_w > 1e-12:
            raise AssertionError(f"Forecast quarterly_wape mismatch vs Stage 3B: {diff_w}")

        qdf = fr.quarterly_predictions.sort_values(["product_id", "market_id"]).reset_index(drop=True)
        qdf["track"] = fr.track_name
        qdf["estimator_source"] = fr.estimator_source
        qdf["selected_model"] = fr.selected_model
        fc_frames.append(qdf)
        fc_map[(fr.track_name, fr.estimator_source)] = qdf

    pd.concat(fc_frames, ignore_index=True).to_csv(cache_path, index=False)
    return fc_map, time.perf_counter() - t0, {"reused_disk_cache": False, "max_wape_diff_vs_stage3b": max_wape_diff}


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
    policy_estimates: Mapping[int, SegmentEstimate],
) -> OptimisationPolicyInputs:
    """Assemble OptimisationPolicyInputs directly from verified cached quarterly forecasts."""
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
    opt_cfg = load_optimization_config(REPO_ROOT / "configs" / "optimization.yaml")

    stage3b_summary_df = pd.read_csv(REPO_ROOT / "results" / "stage3b_pilot" / "pilot_forecast_summary.csv")
    stage2c_dir = REPO_ROOT / "results" / "stage2c"
    catalog = build_catalog_and_markets(dgp_cfg)

    all_matrix_rows: List[Dict[str, Any]] = []
    oracle_comp_rows: List[Dict[str, Any]] = []
    gt_viol_rows: List[Dict[str, Any]] = []
    infeas_diag_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []

    for scen_idx, scen in enumerate(PILOT_SCENARIOS):
        t_scen0 = time.perf_counter()
        print(f"=== Stage 4B Pilot: {scen} rep={PILOT_REP} ===", flush=True)

        t0 = time.perf_counter()
        bundle = simulate_replication(dgp_cfg, scen, PILOT_REP, catalog=catalog)
        dgp_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        aligned = load_and_verify_stage2c_estimates(
            stage2c_dir=stage2c_dir,
            dgp_cfg=dgp_cfg,
            est_cfg=est_cfg,
            bundle_historical=bundle.historical,
            scenario_id=scen,
            replication_id=PILOT_REP,
        )
        s2c_sec = time.perf_counter() - t0
        full_estimates = aligned.estimates_by_estimator

        fc_map, fc_reuse_sec, fc_meta = _load_or_build_verified_forecasts(
            scen=scen,
            scen_idx=scen_idx,
            dgp_cfg=dgp_cfg,
            est_cfg=est_cfg,
            fcast_cfg=fcast_cfg,
            bundle=bundle,
            full_estimates=full_estimates,
            stage3b_summary_df=stage3b_summary_df,
        )

        cal = compute_accessible_calibration_inputs(
            bundle.historical, bundle.catalog, t_plan=bundle.future_planning.t_plan
        )
        limits_by_regime = {
            reg: calibrate_business_constraints(cal, opt_cfg, reg) for reg in REGIMES
        }
        gt_eval_data: PreparedGroundTruthEvalData = prepare_ground_truth_eval_data(bundle)

        # Accumulators per scenario for Stage 4B Part H breakdown
        scen_coeff_sec = 0.0
        scen_build_sec = 0.0
        scen_solve_sec = 0.0
        scen_eval_sec = 0.0
        scen_diag_sec = 0.0
        scen_unique_solves = 0
        scen_diag_solves = 0

        # 1. Solve Oracles and evaluate Reference Rules across (Formulation x Regime)
        oracle_het_map: Dict[Tuple[FormulationId, RegimeId], Dict[str, Any]] = {}
        oracle_seg_map: Dict[Tuple[FormulationId, RegimeId], Dict[str, Any]] = {}
        ref_map: Dict[Tuple[str, FormulationId, RegimeId], Dict[str, Any]] = {}

        zero_tiers = np.zeros((gt_eval_data.n_products, gt_eval_data.n_markets), dtype=int)
        fixed4_k = list(opt_cfg.discount_grid).index(0.04)
        fixed4_tiers = np.full((gt_eval_data.n_products, gt_eval_data.n_markets), fixed4_k, dtype=int)

        infeas_oracle_records: List[Dict[str, Any]] = []

        for form in FORMULATIONS:
            for reg in REGIMES:
                lim = limits_by_regime[reg]

                # Heterogeneous Oracle
                t_o0 = time.perf_counter()
                oh = solve_heterogeneous_oracle(bundle, lim, form, opt_cfg, est_cfg.economic_bounds)
                oh_build_solve_sec = time.perf_counter() - t_o0
                scen_solve_sec += oh.solve_result.runtime_sec
                scen_build_sec += max(0.0, oh_build_solve_sec - oh.solve_result.runtime_sec)
                scen_unique_solves += 1

                t_e0 = time.perf_counter()
                oh_gt = evaluate_allocation_ground_truth(
                    oh.solve_result.selected_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
                )
                oh_eval_sec = time.perf_counter() - t_e0
                scen_eval_sec += oh_eval_sec

                oracle_het_map[(form, reg)] = {"out": oh, "gt": oh_gt}

                # Segment Oracle
                t_o0 = time.perf_counter()
                osg = solve_segment_oracle(bundle, lim, form, opt_cfg, est_cfg.economic_bounds)
                osg_build_solve_sec = time.perf_counter() - t_o0
                scen_solve_sec += osg.solve_result.runtime_sec
                scen_build_sec += max(0.0, osg_build_solve_sec - osg.solve_result.runtime_sec)
                scen_unique_solves += 1

                t_e0 = time.perf_counter()
                osg_gt = evaluate_allocation_ground_truth(
                    osg.solve_result.selected_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
                )
                osg_eval_sec = time.perf_counter() - t_e0
                scen_eval_sec += osg_eval_sec

                oracle_seg_map[(form, reg)] = {"out": osg, "gt": osg_gt}

                # Reference Rules (Zero Discount & Fixed 4%)
                for ref_name, ref_tiers in [
                    ("reference_zero_discount", zero_tiers),
                    ("reference_fixed_4pct", fixed4_tiers),
                ]:
                    t_e0 = time.perf_counter()
                    r_gt = evaluate_allocation_ground_truth(
                        ref_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
                    )
                    scen_eval_sec += time.perf_counter() - t_e0
                    ref_map[(ref_name, form, reg)] = {"gt": r_gt, "tiers": ref_tiers}

                # Diagnose infeasible oracles cleanly
                for o_label, o_obj, o_gt in [("oracle_het", oh, oh_gt), ("oracle_seg", osg, osg_gt)]:
                    if o_obj.solve_result.status != 0:
                        t_d0 = time.perf_counter()
                        diag = run_non_invasive_slack_diagnosis(
                            o_obj.built, lim, opt_cfg, time_limit=4.0,
                            run_ablations=(o_label == "oracle_het"),
                        )
                        scen_diag_sec += time.perf_counter() - t_d0
                        scen_diag_solves += 1
                        infeas_diag_rows.append(
                            {
                                "scenario": scen,
                                "replication": PILOT_REP,
                                "row_type": o_label,
                                "track": "oracle",
                                "estimator": o_label,
                                "policy_mode": "NA",
                                "formulation": form,
                                "regime": reg,
                                "unique_solve_key": f"{o_label}_{form}_{reg}",
                                "status": o_obj.solve_result.status,
                                "status_label": o_obj.solve_result.status_label,
                                "cause_structural_oracle": o_label == "oracle_het",
                                "cause_forecast_induced": False,
                                "cause_elasticity_induced": (
                                    o_label == "oracle_seg" and oh.solve_result.status == 0
                                ),
                                "cause_coupled_constraint": False,
                                "cause_robust_uncertainty": False,
                                "cause_solver_or_numerical": o_obj.solve_result.status in (1, 3, 4),
                                **diag,
                            }
                        )
                        if o_label == "oracle_het":
                            infeas_oracle_records.append({"form": form, "reg": reg})

                # Record oracle & reference rows into comparison & unified tables
                agg_reg = (
                    float(oh_gt.true_expected_profit_eur - osg_gt.true_expected_profit_eur)
                    if (oh_gt.gt_feasible_for_formulation and osg_gt.gt_feasible_for_formulation)
                    else float("nan")
                )
                z_gt = ref_map[("reference_zero_discount", form, reg)]["gt"]
                f4_gt = ref_map[("reference_fixed_4pct", form, reg)]["gt"]

                oracle_comp_rows.append(
                    {
                        "scenario": scen,
                        "replication": PILOT_REP,
                        "formulation": form,
                        "regime": reg,
                        "het_status": oh.solve_result.status_label,
                        "het_proven_optimal": oh.solve_result.is_proven_optimal,
                        "het_gt_feasible": oh_gt.gt_feasible_for_formulation,
                        "het_true_profit_eur": oh_gt.true_expected_profit_eur,
                        "het_dual_bound_eur": oh.solve_result.dual_bound_eur,
                        "het_mip_rel_gap": oh.solve_result.mip_rel_gap,
                        "het_counterfactual_max_diff": oh.weekly_counterfactual_max_diff,
                        "seg_status": osg.solve_result.status_label,
                        "seg_gt_feasible": osg_gt.gt_feasible_for_formulation,
                        "seg_true_profit_eur": osg_gt.true_expected_profit_eur,
                        "seg_mip_rel_gap": osg.solve_result.mip_rel_gap,
                        "aggregation_regret_eur": agg_reg,
                        "zero_gt_feasible": z_gt.gt_feasible_for_formulation,
                        "zero_true_profit_eur": z_gt.true_expected_profit_eur,
                        "zero_violated": "|".join(z_gt.gt_violated_constraints),
                        "fixed4_gt_feasible": f4_gt.gt_feasible_for_formulation,
                        "fixed4_true_profit_eur": f4_gt.true_expected_profit_eur,
                        "fixed4_violated": "|".join(f4_gt.gt_violated_constraints),
                    }
                )

                for rtype, r_tiers, r_solve, r_gt in [
                    ("oracle_het", oh.solve_result.selected_tiers, oh.solve_result, oh_gt),
                    ("oracle_seg", osg.solve_result.selected_tiers, osg.solve_result, osg_gt),
                    ("reference_zero_discount", zero_tiers, None, z_gt),
                    ("reference_fixed_4pct", fixed4_tiers, None, f4_gt),
                ]:
                    is_ref = r_solve is None
                    st_code = -1 if is_ref else r_solve.status
                    st_label = "reference_rule" if is_ref else r_solve.status_label
                    inc_avail = True if is_ref else r_solve.incumbent_available
                    if is_ref:
                        opt_in_feas = bool(r_gt.gt_feasible_for_formulation)
                    else:
                        # Oracles optimize directly on true_mu0_q (het or seg); check solver incumbent primal bounds
                        if r_solve.incumbent_available and r_solve.z_raw is not None:
                            b_obj = oh.built if rtype == "oracle_het" else osg.built
                            Az = b_obj.A @ r_solve.z_raw
                            opt_in_feas = bool(
                                np.all(Az >= b_obj.lb - 1e-6) and np.all(Az <= b_obj.ub + 1e-6)
                            )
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
                    all_matrix_rows.append(
                        {
                            "scenario": scen,
                            "replication": PILOT_REP,
                            "row_type": rtype,
                            "track": "oracle_and_reference",
                            "estimator": rtype,
                            "policy_mode": "NA",
                            "formulation": form,
                            "regime": reg,
                            "is_deduplicated_reuse": False,
                            "unique_solve_key": f"{rtype}_{form}_{reg}",
                            "optimisation_status": st_code,
                            "optimisation_status_label": st_label,
                            "incumbent_available": inc_avail,
                            "is_proven_optimal": False if is_ref else r_solve.is_proven_optimal,
                            "optimisation_input_feasible": opt_in_feas,
                            "ground_truth_feasible": r_gt.gt_feasible_for_formulation,
                            "failure_category": reg_metrics.failure_category,
                            "model_predicted_profit_eur": float("nan") if is_ref else r_solve.unscaled_profit_eur,
                            "model_dual_bound_eur": float("nan") if is_ref else r_solve.dual_bound_eur,
                            "model_mip_rel_gap": float("nan") if is_ref else r_solve.mip_rel_gap,
                            "true_expected_profit_eur": r_gt.true_expected_profit_eur,
                            "true_expected_revenue_eur": r_gt.true_expected_revenue_eur,
                            "true_expected_discount_spend_eur": r_gt.true_expected_discount_spend_eur,
                            "true_expected_demand_units": r_gt.true_expected_demand_units,
                            "het_oracle_feasible_gt": oh_gt.gt_feasible_for_formulation,
                            "het_oracle_mip_rel_gap": oh.solve_result.mip_rel_gap,
                            "het_oracle_dual_bound_eur": oh.solve_result.dual_bound_eur,
                            "seg_oracle_feasible_gt": osg_gt.gt_feasible_for_formulation,
                            "regret_vs_het_eligible": reg_metrics.regret_vs_het_eligible,
                            "regret_vs_het_oracle_eur": reg_metrics.regret_vs_het_oracle_eur,
                            "rel_regret_vs_het_pct": reg_metrics.rel_regret_vs_het_pct,
                            "het_oracle_bound_slack_eur": reg_metrics.het_oracle_bound_slack_eur,
                            "regret_vs_het_upper_bound_eur": reg_metrics.regret_vs_het_upper_bound_eur,
                            "regret_vs_seg_eligible": reg_metrics.regret_vs_seg_eligible,
                            "regret_vs_seg_oracle_eur": reg_metrics.regret_vs_seg_oracle_eur,
                            "rel_regret_vs_seg_pct": reg_metrics.rel_regret_vs_seg_pct,
                            "raw_profit_diff_vs_het_eur": reg_metrics.raw_profit_diff_vs_het_eur,
                            "solve_runtime_sec": 0.0 if is_ref else r_solve.runtime_sec,
                            "gt_violated_constraints": "|".join(r_gt.gt_violated_constraints),
                            "opt_violated_constraints": "",
                            "weekly_gt_max_diff": r_gt.weekly_verification_max_diff,
                        }
                    )

        # 2. Assemble 9 (track, estimator) inputs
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
                        replication_id=PILOT_REP,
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
                        replication_id=PILOT_REP,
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

        # 3. Solve & Evaluate Policy Matrix with Mathematical Deduplication Cache
        solve_cache: Dict[str, Dict[str, Any]] = {}
        diag_cache: Dict[str, Dict[str, Any]] = {}
        # Pre-index feasibility outcomes for 6-way root cause attribution
        cell_feasible_lookup: Dict[Tuple[str, str, PolicyModeId, FormulationId, RegimeId], bool] = {}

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
                                exec_failed = False
                            except OptimisationInputError as exc:
                                exec_failed = True
                                sig = f"failed_{trk}_{est_name}_{pol}_{form}_{reg}"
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
                                cell_feasible_lookup[(trk, est_name, pol, form, reg)] = False
                                all_matrix_rows.append(
                                    {
                                        "scenario": scen,
                                        "replication": PILOT_REP,
                                        "row_type": "policy",
                                        "track": trk,
                                        "estimator": est_name,
                                        "policy_mode": pol,
                                        "formulation": form,
                                        "regime": reg,
                                        "is_deduplicated_reuse": False,
                                        "unique_solve_key": sig,
                                        "optimisation_status": -2,
                                        "optimisation_status_label": f"input_error:{exc}",
                                        "incumbent_available": False,
                                        "is_proven_optimal": False,
                                        "optimisation_input_feasible": False,
                                        "ground_truth_feasible": False,
                                        "failure_category": reg_metrics.failure_category,
                                        "model_predicted_profit_eur": float("nan"),
                                        "model_dual_bound_eur": float("nan"),
                                        "model_mip_rel_gap": float("nan"),
                                        "true_expected_profit_eur": float("nan"),
                                        "true_expected_revenue_eur": float("nan"),
                                        "true_expected_discount_spend_eur": float("nan"),
                                        "true_expected_demand_units": float("nan"),
                                        "het_oracle_feasible_gt": oh_gt.gt_feasible_for_formulation,
                                        "het_oracle_mip_rel_gap": oh_out.solve_result.mip_rel_gap,
                                        "het_oracle_dual_bound_eur": oh_out.solve_result.dual_bound_eur,
                                        "seg_oracle_feasible_gt": osg_gt.gt_feasible_for_formulation,
                                        "regret_vs_het_eligible": False,
                                        "regret_vs_het_oracle_eur": float("nan"),
                                        "rel_regret_vs_het_pct": float("nan"),
                                        "het_oracle_bound_slack_eur": reg_metrics.het_oracle_bound_slack_eur,
                                        "regret_vs_het_upper_bound_eur": float("nan"),
                                        "regret_vs_seg_eligible": False,
                                        "regret_vs_seg_oracle_eur": float("nan"),
                                        "rel_regret_vs_seg_pct": float("nan"),
                                        "raw_profit_diff_vs_het_eur": float("nan"),
                                        "solve_runtime_sec": 0.0,
                                        "gt_violated_constraints": "",
                                        "opt_violated_constraints": "",
                                        "weekly_gt_max_diff": float("nan"),
                                    }
                                )
                                continue

                            reused = sig in solve_cache
                            if not reused:
                                t_c0 = time.perf_counter()
                                coeffs = compute_discount_coefficient_grid(pin, elasticities, lim, opt_cfg)
                                c_sec = time.perf_counter() - t_c0
                                scen_coeff_sec += c_sec

                                t_b0 = time.perf_counter()
                                built = build_milp_from_components(pin, coeffs, elasticities, lim, form, opt_cfg)
                                b_sec = time.perf_counter() - t_b0
                                scen_build_sec += b_sec

                                s_res = solve_milp(built, opt_cfg)
                                scen_solve_sec += s_res.runtime_sec
                                scen_unique_solves += 1

                                ver = verify_decoded_allocation(s_res, pin, lim, elasticities, opt_cfg, built)

                                t_e0 = time.perf_counter()
                                gt_rep = evaluate_allocation_ground_truth(
                                    s_res.selected_tiers, form, bundle, lim, opt_cfg, prepared=gt_eval_data
                                )
                                e_sec = time.perf_counter() - t_e0
                                scen_eval_sec += e_sec

                                solve_cache[sig] = {
                                    "built": built,
                                    "s_res": s_res,
                                    "ver": ver,
                                    "gt_rep": gt_rep,
                                    "c_sec": c_sec,
                                    "b_sec": b_sec,
                                    "e_sec": e_sec,
                                }
                            else:
                                cached_res = solve_cache[sig]
                                built = cached_res["built"]
                                s_res = cached_res["s_res"]
                                ver = cached_res["ver"]
                                gt_rep = cached_res["gt_rep"]

                            is_feas_in = bool(ver.is_feasible)
                            cell_feasible_lookup[(trk, est_name, pol, form, reg)] = bool(s_res.status in (0, 1) and ver.is_feasible)

                            reg_metrics = compute_policy_regret_metrics(
                                is_reference_rule=False,
                                execution_failed=False,
                                status=s_res.status,
                                incumbent_available=s_res.incumbent_available,
                                optimisation_input_feasible=is_feas_in,
                                ground_truth_feasible=gt_rep.gt_feasible_for_formulation,
                                policy_true_profit_eur=gt_rep.true_expected_profit_eur,
                                het_oracle_true_profit_eur=oh_gt.true_expected_profit_eur,
                                het_oracle_dual_bound_eur=oh_out.solve_result.dual_bound_eur,
                                het_oracle_feasible_gt=oh_gt.gt_feasible_for_formulation,
                                seg_oracle_true_profit_eur=osg_gt.true_expected_profit_eur,
                                seg_oracle_feasible_gt=osg_gt.gt_feasible_for_formulation,
                            )

                            all_matrix_rows.append(
                                {
                                    "scenario": scen,
                                    "replication": PILOT_REP,
                                    "row_type": "policy",
                                    "track": trk,
                                    "estimator": est_name,
                                    "policy_mode": pol,
                                    "formulation": form,
                                    "regime": reg,
                                    "is_deduplicated_reuse": reused,
                                    "unique_solve_key": sig,
                                    "optimisation_status": s_res.status,
                                    "optimisation_status_label": s_res.status_label,
                                    "incumbent_available": s_res.incumbent_available,
                                    "is_proven_optimal": s_res.is_proven_optimal,
                                    "optimisation_input_feasible": is_feas_in,
                                    "ground_truth_feasible": gt_rep.gt_feasible_for_formulation,
                                    "failure_category": reg_metrics.failure_category,
                                    "model_predicted_profit_eur": s_res.unscaled_profit_eur,
                                    "model_dual_bound_eur": s_res.dual_bound_eur,
                                    "model_mip_rel_gap": s_res.mip_rel_gap,
                                    "true_expected_profit_eur": gt_rep.true_expected_profit_eur,
                                    "true_expected_revenue_eur": gt_rep.true_expected_revenue_eur,
                                    "true_expected_discount_spend_eur": gt_rep.true_expected_discount_spend_eur,
                                    "true_expected_demand_units": gt_rep.true_expected_demand_units,
                                    "het_oracle_feasible_gt": oh_gt.gt_feasible_for_formulation,
                                    "het_oracle_mip_rel_gap": oh_out.solve_result.mip_rel_gap,
                                    "het_oracle_dual_bound_eur": oh_out.solve_result.dual_bound_eur,
                                    "seg_oracle_feasible_gt": osg_gt.gt_feasible_for_formulation,
                                    "regret_vs_het_eligible": reg_metrics.regret_vs_het_eligible,
                                    "regret_vs_het_oracle_eur": reg_metrics.regret_vs_het_oracle_eur,
                                    "rel_regret_vs_het_pct": reg_metrics.rel_regret_vs_het_pct,
                                    "het_oracle_bound_slack_eur": reg_metrics.het_oracle_bound_slack_eur,
                                    "regret_vs_het_upper_bound_eur": reg_metrics.regret_vs_het_upper_bound_eur,
                                    "regret_vs_seg_eligible": reg_metrics.regret_vs_seg_eligible,
                                    "regret_vs_seg_oracle_eur": reg_metrics.regret_vs_seg_oracle_eur,
                                    "rel_regret_vs_seg_pct": reg_metrics.rel_regret_vs_seg_pct,
                                    "raw_profit_diff_vs_het_eur": reg_metrics.raw_profit_diff_vs_het_eur,
                                    "solve_runtime_sec": 0.0 if reused else s_res.runtime_sec,
                                    "gt_violated_constraints": "|".join(gt_rep.gt_violated_constraints),
                                    "opt_violated_constraints": "|".join(ver.violated_constraints),
                                    "weekly_gt_max_diff": gt_rep.weekly_verification_max_diff,
                                }
                            )

                            gt_viol_rows.append(
                                {
                                    "scenario": scen,
                                    "replication": PILOT_REP,
                                    "track": trk,
                                    "estimator": est_name,
                                    "policy_mode": pol,
                                    "formulation": form,
                                    "regime": reg,
                                    "optimisation_input_feasible": is_feas_in,
                                    "gt_basic_feasible": gt_rep.gt_basic_feasible,
                                    "gt_coupled_feasible": gt_rep.gt_coupled_feasible,
                                    "gt_feasible_for_formulation": gt_rep.gt_feasible_for_formulation,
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
                                    "gt_violated_constraints": "|".join(gt_rep.gt_violated_constraints),
                                    "opt_violated_constraints": "|".join(ver.violated_constraints),
                                    "empty_econ_intersection_segs": elasticities.empty_econ_intersection_count,
                                    "sign_violation_segs": elasticities.sign_violation_count,
                                }
                            )

                            # Part F: non-invasive diagnosis for every unique infeasible policy solve
                            if s_res.status != 0 and sig not in diag_cache:
                                t_d0 = time.perf_counter()
                                d_res = run_non_invasive_slack_diagnosis(built, lim, opt_cfg, time_limit=4.0)
                                scen_diag_sec += time.perf_counter() - t_d0
                                scen_diag_solves += 1
                                diag_cache[sig] = d_res

                                # Multi-cause classification across the 6 registered axes
                                oh_inf = not oracle_het_map[(form, reg)]["gt"].gt_feasible_for_formulation
                                osg_ok = oracle_seg_map[(form, reg)]["gt"].gt_feasible_for_formulation
                                ctrl_p1_ok = cell_feasible_lookup.get(("controlled", est_name, "P1", form, reg), False)
                                ctrl_same_ok = cell_feasible_lookup.get(("controlled", est_name, pol, form, reg), False)
                                basic_same_ok = cell_feasible_lookup.get((trk, est_name, pol, "Basic", reg), False)
                                p1_same_ok = cell_feasible_lookup.get((trk, est_name, "P1", form, reg), False)

                                infeas_diag_rows.append(
                                    {
                                        "scenario": scen,
                                        "replication": PILOT_REP,
                                        "row_type": "policy",
                                        "track": trk,
                                        "estimator": est_name,
                                        "policy_mode": pol,
                                        "formulation": form,
                                        "regime": reg,
                                        "unique_solve_key": sig,
                                        "status": s_res.status,
                                        "status_label": s_res.status_label,
                                        "cause_structural_oracle": bool(oh_inf),
                                        "cause_forecast_induced": bool(trk != "controlled" and ctrl_same_ok),
                                        "cause_elasticity_induced": bool(
                                            trk == "controlled" and not ctrl_same_ok and osg_ok
                                        ) or bool(trk != "controlled" and not ctrl_same_ok and osg_ok),
                                        "cause_coupled_constraint": bool(form == "Coupled" and basic_same_ok),
                                        "cause_robust_uncertainty": bool(pol == "P3" and p1_same_ok),
                                        "cause_solver_or_numerical": bool(s_res.status in (1, 3, 4)),
                                        **d_res,
                                    }
                                )

        scen_total_sec = time.perf_counter() - t_scen0
        mem_info = proc.memory_info()
        timing_rows.append(
            {
                "scenario": scen,
                "replication": PILOT_REP,
                "dgp_sec": dgp_sec,
                "stage2c_verify_sec": s2c_sec,
                "forecast_reuse_sec": fc_reuse_sec,
                "reused_forecast_cache": fc_meta["reused_disk_cache"],
                "coeff_build_sec": scen_coeff_sec,
                "milp_build_sec": scen_build_sec,
                "solver_sec": scen_solve_sec,
                "evaluation_sec": scen_eval_sec,
                "infeasibility_diag_sec": scen_diag_sec,
                "unique_policy_and_oracle_solves": scen_unique_solves,
                "diagnostic_slack_solves": scen_diag_solves,
                "total_scenario_sec_incl_diag": scen_total_sec,
                "total_scenario_sec_excl_diag": scen_total_sec - scen_diag_sec,
                "rss_mb": mem_info.rss / (1024.0 * 1024.0),
                "peak_wset_mb": getattr(mem_info, "peak_wset", mem_info.rss) / (1024.0 * 1024.0),
            }
        )
        print(
            f"  Completed {scen}: unique_solves={scen_unique_solves}, diag_solves={scen_diag_solves}, "
            f"solve_sec={scen_solve_sec:.2f}s, total_excl_diag={scen_total_sec - scen_diag_sec:.2f}s",
            flush=True,
        )

    # Save master & derivative tables
    matrix_df = pd.DataFrame(all_matrix_rows)
    oracle_df = pd.DataFrame(oracle_comp_rows)
    gt_viol_df = pd.DataFrame(gt_viol_rows)
    diag_df = pd.DataFrame(infeas_diag_rows)
    timing_df = pd.DataFrame(timing_rows)

    matrix_df.to_csv(OUT_DIR / "pilot_policy_results.csv", index=False)
    oracle_df.to_csv(OUT_DIR / "pilot_oracle_comparison.csv", index=False)
    gt_viol_df.to_csv(OUT_DIR / "pilot_gt_feasibility_and_violations.csv", index=False)
    diag_df.to_csv(OUT_DIR / "pilot_infeasibility_diagnostics.csv", index=False)
    timing_df.to_csv(OUT_DIR / "pilot_runtime_breakdown.csv", index=False)

    # Conditional regret summaries (policies strictly isolated from references/oracles)
    pol_only = matrix_df[matrix_df["row_type"] == "policy"].copy()
    reg_summary_full = summarize_conditional_regret(
        pol_only, ["track", "estimator", "policy_mode", "formulation", "regime"]
    )
    reg_summary_marginal = summarize_conditional_regret(
        pol_only, ["formulation", "regime", "track", "policy_mode"]
    )
    reg_summary_refs = summarize_conditional_regret(
        matrix_df[matrix_df["row_type"].isin(["reference_zero_discount", "reference_fixed_4pct"])],
        ["row_type", "formulation", "regime"],
    )
    reg_summary_full.to_csv(OUT_DIR / "pilot_conditional_regret_summary.csv", index=False)
    reg_summary_marginal.to_csv(OUT_DIR / "pilot_conditional_regret_by_regime.csv", index=False)
    reg_summary_refs.to_csv(OUT_DIR / "pilot_reference_regret_summary.csv", index=False)

    # Solver time breakdown by formulation and regime
    form_reg_time = (
        pol_only[~pol_only["is_deduplicated_reuse"]]
        .groupby(["formulation", "regime"], as_index=False)
        .agg(
            n_unique_solves=("solve_runtime_sec", "count"),
            n_optimal=("is_proven_optimal", "sum"),
            n_infeasible=("optimisation_status", lambda s: int((s == 2).sum())),
            n_timeout=("optimisation_status", lambda s: int((s == 1).sum())),
            mean_solve_sec=("solve_runtime_sec", "mean"),
            max_solve_sec=("solve_runtime_sec", "max"),
            sum_solve_sec=("solve_runtime_sec", "sum"),
        )
    )
    form_reg_time.to_csv(OUT_DIR / "pilot_solver_time_by_formulation_regime.csv", index=False)

    # Runtime & R=20 Integrated Benchmark Projection
    total_wall = time.perf_counter() - t_wall0
    mem_final = proc.memory_info()
    peak_mb = getattr(mem_final, "peak_wset", mem_final.rss) / (1024.0 * 1024.0)

    mean_scen_excl_diag = float(timing_df["total_scenario_sec_excl_diag"].mean())
    mean_scen_incl_diag = float(timing_df["total_scenario_sec_incl_diag"].mean())
    # In R=20 Fallback-Mid, 4 scenarios x 20 replications = 80 scenario-replications (excluding optional diagnostics or including slack)
    proj_80_excl_diag_hr = (80.0 * mean_scen_excl_diag) / 3600.0
    proj_80_incl_diag_hr = (80.0 * mean_scen_incl_diag) / 3600.0

    projection = {
        "stage": "Stage 4B Fallback-Mid Integrated Pilot",
        "config_tier": dgp_cfg.config_tier,
        "pilot_scenarios": list(PILOT_SCENARIOS),
        "pilot_replications": 1,
        "n_policy_rows": int(len(pol_only)),
        "n_oracle_and_ref_rows": int(len(matrix_df) - len(pol_only)),
        "n_total_matrix_rows": int(len(matrix_df)),
        "n_unique_milp_solves_excl_diag": int(timing_df["unique_policy_and_oracle_solves"].sum()),
        "n_diagnostic_slack_solves": int(timing_df["diagnostic_slack_solves"].sum()),
        "policy_status_counts": {
            str(k): int(v) for k, v in pol_only["optimisation_status_label"].value_counts().items()
        },
        "policy_failure_category_counts": {
            str(k): int(v) for k, v in pol_only["failure_category"].value_counts().items()
        },
        "n_policy_gt_feasible": int(pol_only["ground_truth_feasible"].sum()),
        "n_policy_regret_het_eligible": int(pol_only["regret_vs_het_eligible"].sum()),
        "total_pilot_wall_sec": float(total_wall),
        "mean_scenario_rep_sec_excl_diag": mean_scen_excl_diag,
        "mean_scenario_rep_sec_incl_diag": mean_scen_incl_diag,
        "peak_process_wset_mb": float(peak_mb),
        "projection_r20_fallback_mid_80_runs": {
            "projected_hours_excl_diag": proj_80_excl_diag_hr,
            "projected_hours_incl_diag": proj_80_incl_diag_hr,
            "note": (
                "Assumes verified Stage 2C/3B caches or sequential pipeline reuse. Does NOT include "
                "Main 208-week DML/forecast fitting (~45s threshold trigger) or Scale-S/M/L."
            ),
        },
    }
    (OUT_DIR / "pilot_runtime_memory_projection.json").write_text(
        json.dumps(projection, indent=2), encoding="utf-8"
    )
    print(json.dumps(projection, indent=2))


if __name__ == "__main__":
    main()
