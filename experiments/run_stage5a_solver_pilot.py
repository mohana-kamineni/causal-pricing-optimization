"""Stage 5A Solver Configuration Pilot & Runtime Budget Assessment.

Compares configs/optimization_stage5_proposed.yaml (time_limit=5.0s, mip_rel_gap=5e-4)
against original Stage 4B (time_limit=60.0s, mip_rel_gap=1e-4) across the exact four
Fallback-Mid pilot instances (S1-S4, rep=0), reusing verified Stage 2C estimates and
cached Stage 3B forecasts. No diagnostic slack MILPs executed (arithmetic inventory
certificates retained). Produces Stage 5A numerical comparison, regret-bound audit,
and R=5 / R=10 / R=20 non-overlapping runtime projections.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    load_optimization_config,
)
from causal_pricing.dgp import build_catalog_and_markets, simulate_replication
from causal_pricing.evaluation import (
    build_controlled_policy_inputs,
    compute_min_inventory_certificates,
    compute_policy_regret_metrics,
    evaluate_allocation_ground_truth,
    solve_heterogeneous_oracle,
    solve_segment_oracle,
    summarize_conditional_regret,
)
from causal_pricing.evaluation.evaluator import prepare_ground_truth_eval_data
from causal_pricing.forecasting import (
    compute_accessible_calibration_inputs,
    load_and_verify_stage2c_estimates,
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


PILOT_SCENARIOS: tuple[ScenarioId, ...] = ("S1", "S2", "S3", "S4")
PILOT_REP = 0
ESTIMATORS: tuple[str, ...] = ("M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR")
TRACKS: tuple[str, ...] = ("controlled", "shared_baseline", "estimator_specific")
POLICIES: tuple[PolicyModeId, ...] = ("P1", "P2", "P3")
FORMULATIONS: tuple[FormulationId, ...] = ("Basic", "Coupled")
REGIMES: tuple[RegimeId, ...] = ("L", "M", "T")

CACHE_DIR = REPO_ROOT / "results" / "stage4b_pilot" / "cache"
OUT_DIR = REPO_ROOT / "results" / "stage5a_solver_pilot"


def _load_verified_cached_forecasts(scen: ScenarioId, expected_pairs: int) -> Dict[Tuple[str, str], pd.DataFrame]:
    cache_path = CACHE_DIR / f"{scen}_rep{PILOT_REP:03d}_forecasts.csv"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing verified Stage 3B/4B forecast cache: {cache_path}")
    df = pd.read_csv(cache_path)
    fc_map: Dict[Tuple[str, str], pd.DataFrame] = {}
    for (trk, est_src), grp in df.groupby(["track", "estimator_source"]):
        if len(grp) != expected_pairs:
            raise ValueError(f"Unexpected forecast row count {len(grp)} != {expected_pairs} in {cache_path}")
        fc_map[(str(trk), str(est_src))] = grp.sort_values(["product_id", "market_id"]).reset_index(drop=True)
    return fc_map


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
    policy_estimates,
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


def _audit_regret_bounds(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Audit Part E regret interval bounds L - P, max(0, L - P), and U - P across feasible rows."""
    sub = df[(df["row_type"] == "policy") & (df["regret_vs_het_eligible"])].copy()
    sub["config_label"] = label
    sub["oracle_incumbent_L_eur"] = sub["true_expected_profit_eur"] + sub["regret_vs_het_oracle_eur"]
    sub["signed_incumbent_diff_L_minus_P_eur"] = sub["regret_vs_het_oracle_eur"]
    sub["lower_regret_max0_eur"] = np.maximum(0.0, sub["signed_incumbent_diff_L_minus_P_eur"])
    sub["upper_regret_U_minus_P_eur"] = sub["het_oracle_dual_bound_eur"] - sub["true_expected_profit_eur"]
    sub["pct_lower_regret"] = 100.0 * sub["lower_regret_max0_eur"] / sub["oracle_incumbent_L_eur"]
    sub["pct_upper_regret"] = 100.0 * sub["upper_regret_U_minus_P_eur"] / sub["oracle_incumbent_L_eur"]
    sub["neg_L_minus_P"] = sub["signed_incumbent_diff_L_minus_P_eur"] < -1e-4
    sub["neg_U_minus_P"] = sub["upper_regret_U_minus_P_eur"] < -1e-4
    return sub


def main() -> None:
    t_wall0 = time.perf_counter()
    proc = psutil.Process(os.getpid())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")
    est_base = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    est_cfg = est_base.model_copy(
        update={"cross_fitting": est_base.cross_fitting.model_copy(update={"n_rep": 1})}
    )
    opt_prop = load_optimization_config(REPO_ROOT / "configs" / "optimization_stage5_proposed.yaml")

    stage2c_dir = REPO_ROOT / "results" / "stage2c"
    catalog = build_catalog_and_markets(dgp_cfg)
    expected_pairs = int(dgp_cfg.panel.n_products * dgp_cfg.panel.n_markets)

    all_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []
    cert_rows: List[Dict[str, Any]] = []

    for scen in PILOT_SCENARIOS:
        t_scen0 = time.perf_counter()
        print(f"=== Stage 5A Pilot ({opt_prop.solver.time_limit}s / {opt_prop.solver.mip_rel_gap}): {scen} rep={PILOT_REP} ===", flush=True)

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

        t0 = time.perf_counter()
        fc_map = _load_verified_cached_forecasts(scen, expected_pairs)
        fc_reuse_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        cal = compute_accessible_calibration_inputs(
            bundle.historical, bundle.catalog, t_plan=bundle.future_planning.t_plan
        )
        limits_by_regime = {reg: calibrate_business_constraints(cal, opt_prop, reg) for reg in REGIMES}
        gt_eval_data = prepare_ground_truth_eval_data(bundle)
        input_prep_sec = time.perf_counter() - t0

        scen_coeff_sec = 0.0
        scen_build_sec = 0.0
        scen_solve_sec = 0.0
        scen_eval_sec = 0.0
        scen_unique_solves = 0

        oracle_het_map: Dict[Tuple[FormulationId, RegimeId], Dict[str, Any]] = {}
        oracle_seg_map: Dict[Tuple[FormulationId, RegimeId], Dict[str, Any]] = {}
        zero_tiers = np.zeros((gt_eval_data.n_products, gt_eval_data.n_markets), dtype=int)
        fixed4_k = list(opt_prop.discount_grid).index(0.04)
        fixed4_tiers = np.full((gt_eval_data.n_products, gt_eval_data.n_markets), fixed4_k, dtype=int)

        # 1. Oracles & Fixed References
        for form in FORMULATIONS:
            for reg in REGIMES:
                lim = limits_by_regime[reg]

                t_o0 = time.perf_counter()
                oh = solve_heterogeneous_oracle(bundle, lim, form, opt_prop, est_cfg.economic_bounds)
                oh_tot = time.perf_counter() - t_o0
                scen_solve_sec += oh.solve_result.runtime_sec
                scen_build_sec += max(0.0, oh_tot - oh.solve_result.runtime_sec)
                scen_unique_solves += 1

                t_e0 = time.perf_counter()
                oh_gt = evaluate_allocation_ground_truth(
                    oh.solve_result.selected_tiers, form, bundle, lim, opt_prop, prepared=gt_eval_data
                )
                scen_eval_sec += time.perf_counter() - t_e0
                oracle_het_map[(form, reg)] = {"out": oh, "gt": oh_gt}

                t_o0 = time.perf_counter()
                osg = solve_segment_oracle(bundle, lim, form, opt_prop, est_cfg.economic_bounds)
                osg_tot = time.perf_counter() - t_o0
                scen_solve_sec += osg.solve_result.runtime_sec
                scen_build_sec += max(0.0, osg_tot - osg.solve_result.runtime_sec)
                scen_unique_solves += 1

                t_e0 = time.perf_counter()
                osg_gt = evaluate_allocation_ground_truth(
                    osg.solve_result.selected_tiers, form, bundle, lim, opt_prop, prepared=gt_eval_data
                )
                scen_eval_sec += time.perf_counter() - t_e0
                oracle_seg_map[(form, reg)] = {"out": osg, "gt": osg_gt}

                t_e0 = time.perf_counter()
                z_gt = evaluate_allocation_ground_truth(zero_tiers, form, bundle, lim, opt_prop, prepared=gt_eval_data)
                f4_gt = evaluate_allocation_ground_truth(fixed4_tiers, form, bundle, lim, opt_prop, prepared=gt_eval_data)
                scen_eval_sec += time.perf_counter() - t_e0

                for rtype, r_solve, r_gt in [
                    ("oracle_het", oh.solve_result, oh_gt),
                    ("oracle_seg", osg.solve_result, osg_gt),
                    ("reference_zero_discount", None, z_gt),
                    ("reference_fixed_4pct", None, f4_gt),
                ]:
                    is_ref = r_solve is None
                    st_code = -1 if is_ref else r_solve.status
                    st_label = "reference_rule" if is_ref else r_solve.status_label
                    inc_avail = True if is_ref else r_solve.incumbent_available
                    if is_ref:
                        opt_in_feas = bool(r_gt.gt_feasible_for_formulation)
                    elif r_solve.incumbent_available and r_solve.z_raw is not None:
                        b_obj = oh.built if rtype == "oracle_het" else osg.built
                        Az = b_obj.A @ r_solve.z_raw
                        opt_in_feas = bool(np.all(Az >= b_obj.lb - 1e-6) and np.all(Az <= b_obj.ub + 1e-6))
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
                    all_rows.append(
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
                            "regret_vs_het_lower_bound_eur": reg_metrics.regret_vs_het_lower_bound_eur,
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
                        }
                    )

        # 2. Policy Inputs Assembly
        t_inp0 = time.perf_counter()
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
                validate_optimisation_inputs(pin, opt_prop)
                inputs_map[(trk, est_name)] = pin
        input_prep_sec += time.perf_counter() - t_inp0

        # 3. Solve & Evaluate Policy Matrix with exact mathematical deduplication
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
                                    pin, pol, opt_prop, est_cfg.economic_bounds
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
                                raise RuntimeError(f"Unexpected undeployable segment in pilot: {exc}") from exc

                            reused = sig in solve_cache
                            if not reused:
                                t_c0 = time.perf_counter()
                                coeffs = compute_discount_coefficient_grid(pin, elasticities, lim, opt_prop)
                                scen_coeff_sec += time.perf_counter() - t_c0

                                t_b0 = time.perf_counter()
                                built = build_milp_from_components(pin, coeffs, elasticities, lim, form, opt_prop)
                                scen_build_sec += time.perf_counter() - t_b0

                                s_res = solve_milp(built, opt_prop)
                                scen_solve_sec += s_res.runtime_sec
                                scen_unique_solves += 1

                                ver = verify_decoded_allocation(s_res, pin, lim, elasticities, opt_prop, built)

                                t_e0 = time.perf_counter()
                                gt_rep = evaluate_allocation_ground_truth(
                                    s_res.selected_tiers, form, bundle, lim, opt_prop, prepared=gt_eval_data
                                )
                                scen_eval_sec += time.perf_counter() - t_e0

                                if s_res.status == 2:
                                    cert = compute_min_inventory_certificates(
                                        coeffs.inventory_units, coeffs.margin_eligible, lim, opt_prop
                                    )
                                    cert_rows.append(
                                        {
                                            "scenario": scen,
                                            "formulation": form,
                                            "regime": reg,
                                            "unique_solve_key": sig,
                                            **cert,
                                        }
                                    )

                                solve_cache[sig] = {"s_res": s_res, "ver": ver, "gt_rep": gt_rep}
                            else:
                                c_obj = solve_cache[sig]
                                s_res = c_obj["s_res"]
                                ver = c_obj["ver"]
                                gt_rep = c_obj["gt_rep"]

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

                            all_rows.append(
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
                                    "optimisation_input_feasible": bool(ver.is_feasible),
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
                                    "regret_vs_het_lower_bound_eur": reg_metrics.regret_vs_het_lower_bound_eur,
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
                "forecast_cache_load_sec": fc_reuse_sec,
                "input_assembly_sec": input_prep_sec,
                "coeff_build_sec": scen_coeff_sec,
                "milp_build_sec": scen_build_sec,
                "solver_sec": scen_solve_sec,
                "evaluation_sec": scen_eval_sec,
                "unique_policy_and_oracle_solves": scen_unique_solves,
                "total_scenario_sec_cached_fcast": scen_total_sec,
                "rss_mb": mem_info.rss / (1024.0 * 1024.0),
                "peak_wset_mb": getattr(mem_info, "peak_wset", mem_info.rss) / (1024.0 * 1024.0),
            }
        )
        print(f"  Completed {scen}: unique_solves={scen_unique_solves}, solve_sec={scen_solve_sec:.2f}s, total_sec={scen_total_sec:.2f}s", flush=True)

    # Save proposed matrix & conditional regret summary
    t_save0 = time.perf_counter()
    prop_df = pd.DataFrame(all_rows)
    timing_df = pd.DataFrame(timing_rows)
    cert_df = pd.DataFrame(cert_rows)

    prop_df.to_csv(OUT_DIR / "proposed_policy_results.csv", index=False)
    timing_df.to_csv(OUT_DIR / "proposed_runtime_breakdown.csv", index=False)
    cert_df.to_csv(OUT_DIR / "proposed_inventory_certificates.csv", index=False)

    pol_prop = prop_df[prop_df["row_type"] == "policy"].copy()
    summarize_conditional_regret(
        pol_prop, ["formulation", "regime", "track", "policy_mode"]
    ).to_csv(OUT_DIR / "proposed_conditional_regret_by_regime.csv", index=False)

    # Part D: Head-to-head comparison vs Stage 4B Original (60s / 1e-4)
    orig_df = pd.read_csv(REPO_ROOT / "results" / "stage4b_pilot" / "pilot_policy_results.csv")
    key_cols = ["scenario", "replication", "row_type", "track", "estimator", "policy_mode", "formulation", "regime"]
    merged = orig_df.merge(prop_df, on=key_cols, suffixes=("_orig", "_prop"), validate="one_to_one")

    merged["both_incumbent"] = merged["incumbent_available_orig"] & merged["incumbent_available_prop"]
    merged["model_profit_diff_eur"] = merged["model_predicted_profit_eur_prop"] - merged["model_predicted_profit_eur_orig"]
    merged["model_profit_rel_diff_pct"] = (
        100.0 * merged["model_profit_diff_eur"] / np.maximum(1.0, np.abs(merged["model_predicted_profit_eur_orig"]))
    )
    merged["gt_profit_diff_eur"] = merged["true_expected_profit_eur_prop"] - merged["true_expected_profit_eur_orig"]
    merged["gt_profit_rel_diff_pct"] = (
        100.0 * merged["gt_profit_diff_eur"] / np.maximum(1.0, np.abs(merged["true_expected_profit_eur_orig"]))
    )
    merged["status_changed"] = merged["optimisation_status_label_orig"] != merged["optimisation_status_label_prop"]
    merged["gt_feas_changed"] = merged["ground_truth_feasible_orig"] != merged["ground_truth_feasible_prop"]
    merged.to_csv(OUT_DIR / "solver_comparison_row_level.csv", index=False)

    comp_scen_form = (
        merged[(merged["row_type"] == "policy") & (~merged["is_deduplicated_reuse_prop"])]
        .groupby(["scenario", "formulation", "regime"], as_index=False)
        .agg(
            n_unique=("solve_runtime_sec_prop", "count"),
            orig_solve_sec=("solve_runtime_sec_orig", "sum"),
            prop_solve_sec=("solve_runtime_sec_prop", "sum"),
            orig_timeouts=("optimisation_status_orig", lambda s: int((s == 1).sum())),
            prop_timeouts=("optimisation_status_prop", lambda s: int((s == 1).sum())),
            orig_infeasible=("optimisation_status_orig", lambda s: int((s == 2).sum())),
            prop_infeasible=("optimisation_status_prop", lambda s: int((s == 2).sum())),
            orig_missing_inc=("incumbent_available_orig", lambda s: int((~s).sum())),
            prop_missing_inc=("incumbent_available_prop", lambda s: int((~s).sum())),
            orig_max_gap=("model_mip_rel_gap_orig", "max"),
            prop_max_gap=("model_mip_rel_gap_prop", "max"),
            max_abs_model_rel_diff_pct=("model_profit_rel_diff_pct", lambda s: float(np.nanmax(np.abs(s))) if s.notna().any() else float("nan")),
            max_abs_gt_rel_diff_pct=("gt_profit_rel_diff_pct", lambda s: float(np.nanmax(np.abs(s))) if s.notna().any() else float("nan")),
        )
    )
    comp_scen_form["speedup_x"] = comp_scen_form["orig_solve_sec"] / np.maximum(1e-9, comp_scen_form["prop_solve_sec"])
    comp_scen_form.to_csv(OUT_DIR / "solver_comparison_by_scenario_formulation.csv", index=False)

    # Part E: Oracle Regret Bounds Verification across both configs
    bounds_df = pd.concat(
        [_audit_regret_bounds(orig_df, "original_60s_1e4"), _audit_regret_bounds(prop_df, "proposed_5s_5e4")],
        ignore_index=True,
    )
    bounds_df.to_csv(OUT_DIR / "regret_bounds_audit.csv", index=False)

    persistence_sec = time.perf_counter() - t_save0

    # Part F & Part G: Complete Non-Overlapping Stage 5 Runtime Projections (R=5, R=10, R=20)
    # Measured Stage 3B upstream per scenario (S1..S4) without double-counting DGP/Stage2C:
    s3b_rt = pd.read_csv(REPO_ROOT / "results" / "stage3b_pilot" / "pilot_runtime_memory_log.csv")
    stage3b_upstream_by_scen = (
        s3b_rt.set_index("scenario")[["val_est_sec", "forecast_sec"]].sum(axis=1).to_dict()
    )

    per_scen_e2e_rows = []
    for _, tr in timing_df.iterrows():
        sc = tr["scenario"]
        # Non-overlapping E2E (reusing existing Stage 2C R=50 cache; fresh val_est + forecast + stage5a opt/eval):
        up_sec = float(stage3b_upstream_by_scen[sc])
        opt_eval_sec = float(tr["dgp_sec"] + tr["stage2c_verify_sec"] + tr["input_assembly_sec"] + tr["coeff_build_sec"] + tr["milp_build_sec"] + tr["solver_sec"] + tr["evaluation_sec"])
        per_scen_e2e_rows.append(
            {
                "scenario": sc,
                "dgp_sec": float(tr["dgp_sec"]),
                "stage2c_reuse_sec": float(tr["stage2c_verify_sec"]),
                "val_est_sec": float(s3b_rt.loc[s3b_rt["scenario"] == sc, "val_est_sec"].iloc[0]),
                "forecast_sec": float(s3b_rt.loc[s3b_rt["scenario"] == sc, "forecast_sec"].iloc[0]),
                "opt_input_and_build_sec": float(tr["input_assembly_sec"] + tr["coeff_build_sec"] + tr["milp_build_sec"]),
                "solver_sec_proposed": float(tr["solver_sec"]),
                "gt_eval_sec": float(tr["evaluation_sec"]),
                "total_e2e_per_rep_sec": up_sec + opt_eval_sec,
                "total_opt_eval_only_sec": opt_eval_sec,
            }
        )
    e2e_df = pd.DataFrame(per_scen_e2e_rows)
    e2e_df.to_csv(OUT_DIR / "stage5_non_overlapping_component_times.csv", index=False)

    one_full_rep_4scen_e2e_sec = float(e2e_df["total_e2e_per_rep_sec"].sum()) + persistence_sec * 0.25
    one_full_rep_4scen_cached_fcast_sec = float(e2e_df["total_opt_eval_only_sec"].sum()) + persistence_sec * 0.25
    # Also report if Stage 2C DML weren't reused (+~25s/scen-rep from Stage 2C runtime_memory_log):
    s2c_mean_per_scen_rep = float(pd.read_csv(REPO_ROOT / "results" / "stage2c" / "runtime_memory_log.csv")["scen_rep_elapsed_sec"].mean())

    proj_rows = []
    for r_count in (5, 10, 20):
        e2e_hr = (r_count * one_full_rep_4scen_e2e_sec) / 3600.0
        cached_fcast_hr = (r_count * one_full_rep_4scen_cached_fcast_sec) / 3600.0
        fresh_incl_s2c_hr = (r_count * (one_full_rep_4scen_e2e_sec + 4.0 * s2c_mean_per_scen_rep)) / 3600.0
        proj_rows.append(
            {
                "replications_R": r_count,
                "total_scenario_reps": 4 * r_count,
                "e2e_reusing_stage2c_hours": e2e_hr,
                "e2e_fits_4h_cap": bool(e2e_hr <= 4.0),
                "opt_eval_only_cached_forecasts_hours": cached_fcast_hr,
                "cached_fcast_fits_4h_cap": bool(cached_fcast_hr <= 4.0),
                "fresh_from_scratch_incl_stage2c_hours": fresh_incl_s2c_hr,
                "fresh_fits_4h_cap": bool(fresh_incl_s2c_hr <= 4.0),
            }
        )
    proj_df = pd.DataFrame(proj_rows)
    proj_df.to_csv(OUT_DIR / "runtime_projection_r5_r10_r20.csv", index=False)

    mem_final = proc.memory_info()
    peak_mb = getattr(mem_final, "peak_wset", mem_final.rss) / (1024.0 * 1024.0)

    # Missing incumbent check explicitly for Part D (timeout_no_incumbent == status 1 & !incumbent_available)
    orig_pol = orig_df[orig_df["row_type"] == "policy"]
    orig_missing_timeout = int(((orig_pol["optimisation_status"] == 1) & (~orig_pol["incumbent_available"])).sum())
    prop_missing_timeout = int(((pol_prop["optimisation_status"] == 1) & (~pol_prop["incumbent_available"])).sum())

    summary = {
        "stage": "Stage 5A Solver Configuration Pilot",
        "proposed_config": {
            "time_limit": opt_prop.solver.time_limit,
            "mip_rel_gap": opt_prop.solver.mip_rel_gap,
            "presolve": opt_prop.solver.presolve,
        },
        "total_wall_sec_cached_fcast": float(time.perf_counter() - t_wall0),
        "peak_process_wset_mb": float(peak_mb),
        "n_policy_rows": int(len(pol_prop)),
        "n_unique_solves": int(timing_df["unique_policy_and_oracle_solves"].sum()),
        "orig_total_policy_solve_sec": float(orig_pol["solve_runtime_sec"].sum()),
        "prop_total_policy_solve_sec": float(pol_prop["solve_runtime_sec"].sum()),
        "orig_status_counts": {str(k): int(v) for k, v in orig_pol["optimisation_status_label"].value_counts().items()},
        "prop_status_counts": {str(k): int(v) for k, v in pol_prop["optimisation_status_label"].value_counts().items()},
        "orig_timeout_no_incumbent": orig_missing_timeout,
        "prop_timeout_no_incumbent": prop_missing_timeout,
        "orig_gt_feasible_policies": int(orig_pol["ground_truth_feasible"].sum()),
        "prop_gt_feasible_policies": int(pol_prop["ground_truth_feasible"].sum()),
        "regret_bounds_check": {
            label: {
                "n_eligible": int(len(grp)),
                "n_neg_L_minus_P": int(grp["neg_L_minus_P"].sum()),
                "min_L_minus_P_eur": float(grp["signed_incumbent_diff_L_minus_P_eur"].min()) if len(grp) else float("nan"),
                "n_neg_U_minus_P": int(grp["neg_U_minus_P"].sum()),
                "min_U_minus_P_eur": float(grp["upper_regret_U_minus_P_eur"].min()) if len(grp) else float("nan"),
            }
            for label, grp in bounds_df.groupby("config_label")
        },
        "one_full_rep_4scen_e2e_sec": one_full_rep_4scen_e2e_sec,
        "one_full_rep_4scen_cached_fcast_sec": one_full_rep_4scen_cached_fcast_sec,
        "projections": proj_rows,
        "persistence_sec": float(persistence_sec),
    }
    (OUT_DIR / "stage5a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
