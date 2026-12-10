"""Stage 4A Limited Development MILP Check (NO oracle regret, NO full benchmark).

Runs Dev (18x10, W_cal=92..104) on S1 & S3 rep=0 across shared_baseline (M3) and
estimator_specific (M2, M3) inputs for Basic/Coupled x L/M/T x P1/P2/P3 using strictly
registered accessible calibration limits and HiGHS solver telemetry.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import psutil

from causal_pricing.config import (
    FormulationId,
    PolicyModeId,
    RegimeId,
    load_dgp_config,
    load_estimators_config,
    load_forecasting_config,
    load_optimization_config,
)
from causal_pricing.dgp import simulate_replication
from causal_pricing.estimation import (
    fit_adjusted_ols,
    fit_doubleml_plr,
    prepare_segment_estimation_frame,
)
from causal_pricing.forecasting import (
    build_optimisation_policy_inputs,
    run_operational_forecast_tracks,
)
from causal_pricing.optimisation import (
    build_milp,
    calibrate_business_constraints,
    solve_milp,
    verify_decoded_allocation,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "stage4a_dev"


def _run_scenario(
    scenario_id: str,
    dgp_cfg,
    est_cfg,
    fcast_cfg,
    opt_cfg,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rep_id = 0
    bundle = simulate_replication(dgp_cfg, scenario_id, rep_id)
    seg_ids = [s.segment_id for s in dgp_cfg.segments]
    scen_idx = {"S1": 1, "S2": 2, "S3": 3, "S4": 4}[scenario_id]

    val_estimates: Dict[str, Dict[int, Any]] = {"M2_Adjusted_OLS": {}, "M3_DoubleML_PLR": {}}
    full_estimates: Dict[str, Dict[int, Any]] = {"M2_Adjusted_OLS": {}, "M3_DoubleML_PLR": {}}

    for sid in seg_ids:
        f_val = prepare_segment_estimation_frame(bundle.historical, sid, "train")
        f_full = prepare_segment_estimation_frame(bundle.historical, sid, "hist")
        val_estimates["M2_Adjusted_OLS"][sid] = fit_adjusted_ols(f_val, est_cfg)
        full_estimates["M2_Adjusted_OLS"][sid] = fit_adjusted_ols(f_full, est_cfg)

        dml_seed_val = int(dgp_cfg.root_seed) + scen_idx * 10_000 + rep_id * 100 + sid * 10 + 1
        dml_seed_full = int(dgp_cfg.root_seed) + scen_idx * 10_000 + rep_id * 100 + sid * 10 + 2
        val_est_m3, _, _, _ = fit_doubleml_plr(f_val, est_cfg, seed=dml_seed_val)
        full_est_m3, _, _, _ = fit_doubleml_plr(f_full, est_cfg, seed=dml_seed_full)
        val_estimates["M3_DoubleML_PLR"][sid] = val_est_m3
        full_estimates["M3_DoubleML_PLR"][sid] = full_est_m3

    suite = run_operational_forecast_tracks(
        panel=bundle.historical,
        future_planning=bundle.future_planning,
        val_estimates_by_estimator=val_estimates,
        full_estimates_by_estimator=full_estimates,
        expected_segment_ids=seg_ids,
        forecast_cfg=fcast_cfg,
        econ_bounds=est_cfg.economic_bounds,
        shared_reference_estimator="M3_DoubleML_PLR",
        random_state=int(dgp_cfg.root_seed) + scen_idx * 100 + rep_id,
    )

    tracks = [
        ("shared_baseline", "M3_DoubleML_PLR", suite.shared_baseline, full_estimates["M3_DoubleML_PLR"]),
        ("estimator_specific", "M2_Adjusted_OLS", suite.estimator_specific["M2_Adjusted_OLS"], full_estimates["M2_Adjusted_OLS"]),
        ("estimator_specific", "M3_DoubleML_PLR", suite.estimator_specific["M3_DoubleML_PLR"], full_estimates["M3_DoubleML_PLR"]),
    ]

    solve_rows: List[Dict[str, Any]] = []
    limit_rows: List[Dict[str, Any]] = []

    regimes: tuple[RegimeId, ...] = ("L", "M", "T")
    formulations: tuple[FormulationId, ...] = ("Basic", "Coupled")
    policies: tuple[PolicyModeId, ...] = ("P1", "P2", "P3")

    for track_name, est_name, fcast_res, est_map in tracks:
        inputs = build_optimisation_policy_inputs(
            dgp_cfg=dgp_cfg,
            econ_bounds=est_cfg.economic_bounds,
            scenario_id=scenario_id,
            replication_id=rep_id,
            panel=bundle.historical,
            catalog=bundle.catalog,
            future_planning=bundle.future_planning,
            forecast_result=fcast_res,
            policy_estimates=est_map,
        )
        mu0_by_p = inputs.product_market_df.groupby("product_id")["mu0_hat_quarterly"].sum().to_numpy()
        pm_cal_q = inputs.calibration.product_cal.sort_values("product_id")["q_obs_cal_i"].to_numpy()

        for regime in regimes:
            limits = calibrate_business_constraints(inputs.calibration, opt_cfg, regime)
            max_inv_ratio_d0 = float(np.max(mu0_by_p / limits.product_inventory))
            n_inv_exceed_d0 = int(np.sum(mu0_by_p > limits.product_inventory))

            limit_rows.append(
                {
                    "scenario_id": scenario_id,
                    "replication_id": rep_id,
                    "track_name": track_name,
                    "estimator_source": est_name,
                    "selected_forecast_model": fcast_res.selected_model,
                    "regime": regime,
                    "cal_start_week": limits.cal_start_week,
                    "cal_end_week": limits.cal_end_week,
                    "global_budget_eur": limits.global_budget,
                    "min_market_budget_eur": float(np.min(limits.market_budgets)),
                    "max_market_budget_eur": float(np.max(limits.market_budgets)),
                    "min_bev_share_floor": float(np.min(limits.bev_share_floors)),
                    "max_bev_share_floor": float(np.max(limits.bev_share_floors)),
                    "fleet_co2_cap": limits.fleet_co2_cap,
                    "max_mu0_hat_to_inv_ratio_d0": max_inv_ratio_d0,
                    "n_products_mu0_gt_inv_d0": n_inv_exceed_d0,
                    "max_mu0_hat_to_q_cal_ratio": float(np.max(mu0_by_p / pm_cal_q)),
                }
            )

            for formulation in formulations:
                for policy in policies:
                    built = build_milp(inputs, limits, formulation, policy, opt_cfg, est_cfg.economic_bounds)
                    solve_res = solve_milp(built, opt_cfg)
                    ver = verify_decoded_allocation(
                        solve_res, inputs, limits, built.elasticities, opt_cfg, built
                    )

                    solve_rows.append(
                        {
                            "scenario_id": scenario_id,
                            "replication_id": rep_id,
                            "track_name": track_name,
                            "estimator_source": est_name,
                            "selected_forecast_model": fcast_res.selected_model,
                            "formulation": formulation,
                            "regime": regime,
                            "policy_mode": policy,
                            "n_vars": solve_res.n_vars,
                            "n_constraints": solve_res.n_constraints,
                            "nnz": solve_res.nnz,
                            "status": solve_res.status,
                            "status_label": solve_res.status_label,
                            "incumbent_available": solve_res.incumbent_available,
                            "is_proven_optimal": solve_res.is_proven_optimal,
                            "verifier_feasible": ver.is_feasible,
                            "violated_constraints": "|".join(ver.violated_constraints),
                            "unscaled_profit_eur": solve_res.unscaled_profit_eur,
                            "verifier_profit_eur": ver.unscaled_recomputed_profit_eur,
                            "objective_diff_eur": ver.objective_diff_eur,
                            "dual_bound_eur": solve_res.dual_bound_eur,
                            "mip_rel_gap": solve_res.mip_rel_gap,
                            "node_count": solve_res.node_count,
                            "runtime_sec": solve_res.runtime_sec,
                            "rss_mb": solve_res.rss_mb,
                            "peak_wset_mb": solve_res.peak_wset_mb,
                        }
                    )

    return solve_rows, limit_rows


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dgp_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    fcast_cfg = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")

    all_solves: List[Dict[str, Any]] = []
    all_limits: List[Dict[str, Any]] = []

    for scen in ["S1", "S3"]:
        print(f"Running Stage 4A Dev check for {scen} rep=0...", flush=True)
        s_rows, l_rows = _run_scenario(scen, dgp_cfg, est_cfg, fcast_cfg, opt_cfg)
        all_solves.extend(s_rows)
        all_limits.extend(l_rows)
        print(f"Completed {scen} rep=0 ({len(s_rows)} MILP solves).", flush=True)

    solves_df = pd.DataFrame(all_solves)
    limits_df = pd.DataFrame(all_limits)

    solves_df.to_csv(OUT_DIR / "dev_optimisation_checks.csv", index=False)
    limits_df.to_csv(OUT_DIR / "dev_constraint_limits.csv", index=False)

    total_sec = time.perf_counter() - t0
    mem = psutil.Process(os.getpid()).memory_info()
    snapshot = {
        "stage": "Stage 4A Dev Optimisation Check",
        "config_tier": dgp_cfg.config_tier,
        "scenarios": ["S1", "S3"],
        "replication_id": 0,
        "n_solves": int(len(solves_df)),
        "status_counts": {str(k): int(v) for k, v in solves_df["status_label"].value_counts().items()},
        "n_verifier_feasible": int(solves_df["verifier_feasible"].sum()),
        "max_milp_solve_sec": float(solves_df["runtime_sec"].max()),
        "total_milp_solve_sec": float(solves_df["runtime_sec"].sum()),
        "total_script_elapsed_sec": float(total_sec),
        "peak_wset_mb": float(getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)),
        "p2_conservative_mode": opt_cfg.p2_conservative_mode,
        "oracle_or_regret_computed": False,
    }
    (OUT_DIR / "dev_config_snapshot.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
