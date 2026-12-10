"""Stage 3B Pilot: Fallback-Mid (n_rep=1) Forecasting & Optimisation Input Readiness Check."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    ScenarioId,
    load_dgp_config,
    load_estimators_config,
    load_forecasting_config,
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
from causal_pricing.forecasting import (
    build_optimisation_policy_inputs,
    load_and_verify_stage2c_estimates,
    run_operational_forecast_tracks,
    verify_readiness_arithmetic,
)


PILOT_SCENARIOS: tuple[ScenarioId, ...] = ("S1", "S2", "S3", "S4")
PILOT_REP = 0
ESTIMATORS: tuple[str, ...] = ("M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR")


def _compute_error_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    err = pred - truth
    denom = float(np.sum(truth))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "bias": float(np.mean(err)),
        "wape": float(np.sum(np.abs(err)) / denom) if denom > 0.0 else float("nan"),
    }


def _evaluate_against_ground_truth(res, weekly_truth: pd.DataFrame, quarterly_truth: pd.DataFrame):
    w_m = res.weekly_predictions.merge(
        weekly_truth[["product_id", "market_id", "segment_id", "week", "true_mu0"]],
        on=["product_id", "market_id", "segment_id", "week"],
        how="inner",
        validate="one_to_one",
    )
    q_m = res.quarterly_predictions.merge(
        quarterly_truth[["product_id", "market_id", "segment_id", "true_mu0_quarterly"]],
        on=["product_id", "market_id", "segment_id"],
        how="inner",
        validate="one_to_one",
    )
    wm = _compute_error_metrics(w_m["mu0_hat_weekly"].to_numpy(float), w_m["true_mu0"].to_numpy(float))
    qm = _compute_error_metrics(q_m["mu0_hat_quarterly"].to_numpy(float), q_m["true_mu0_quarterly"].to_numpy(float))

    seg_rows: List[Dict[str, Any]] = []
    for sid, w_sub in w_m.groupby("segment_id"):
        q_sub = q_m.loc[q_m["segment_id"] == sid]
        swm = _compute_error_metrics(w_sub["mu0_hat_weekly"].to_numpy(), w_sub["true_mu0"].to_numpy())
        sqm = _compute_error_metrics(q_sub["mu0_hat_quarterly"].to_numpy(), q_sub["true_mu0_quarterly"].to_numpy())
        seg_rows.append(
            {
                "segment_id": int(sid),
                "weekly_mae": swm["mae"],
                "weekly_rmse": swm["rmse"],
                "weekly_bias": swm["bias"],
                "weekly_wape": swm["wape"],
                "quarterly_mae": sqm["mae"],
                "quarterly_rmse": sqm["rmse"],
                "quarterly_bias": sqm["bias"],
                "quarterly_wape": sqm["wape"],
            }
        )

    mkt_rows: List[Dict[str, Any]] = []
    for mid, w_sub in w_m.groupby("market_id"):
        q_sub = q_m.loc[q_m["market_id"] == mid]
        mwm = _compute_error_metrics(w_sub["mu0_hat_weekly"].to_numpy(), w_sub["true_mu0"].to_numpy())
        mqm = _compute_error_metrics(q_sub["mu0_hat_quarterly"].to_numpy(), q_sub["true_mu0_quarterly"].to_numpy())
        mkt_rows.append(
            {
                "market_id": int(mid),
                "weekly_mae": mwm["mae"],
                "weekly_rmse": mwm["rmse"],
                "weekly_bias": mwm["bias"],
                "weekly_wape": mwm["wape"],
                "quarterly_mae": mqm["mae"],
                "quarterly_rmse": mqm["rmse"],
                "quarterly_bias": mqm["bias"],
                "quarterly_wape": mqm["wape"],
            }
        )

    return wm, qm, pd.DataFrame(seg_rows), pd.DataFrame(mkt_rows)


def main() -> None:
    t_wall0 = time.perf_counter()
    proc = psutil.Process(os.getpid())

    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")
    est_base = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    # Match registered Stage 2C Fallback-Mid configuration: n_rep = 1, 5 folds
    est_cfg = est_base.model_copy(
        update={"cross_fitting": est_base.cross_fitting.model_copy(update={"n_rep": 1})}
    )
    fcast_cfg = load_forecasting_config(REPO_ROOT / "configs" / "forecasting.yaml")

    catalog = build_catalog_and_markets(dgp_cfg)
    seg_ids = [s.segment_id for s in dgp_cfg.segments]
    seg_name_map = {s.segment_id: s.name for s in dgp_cfg.segments}

    out_dir = REPO_ROOT / "results" / "stage3b_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    stage2c_dir = REPO_ROOT / "results" / "stage2c"

    forecast_rows: List[Dict[str, Any]] = []
    seg_err_rows: List[Dict[str, Any]] = []
    mkt_err_rows: List[Dict[str, Any]] = []
    smear_rows: List[Dict[str, Any]] = []
    align_rows: List[Dict[str, Any]] = []
    readiness_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for scen_idx, scen in enumerate(PILOT_SCENARIOS):
        t_sr0 = time.perf_counter()

        t_dgp0 = time.perf_counter()
        bundle = simulate_replication(dgp_cfg, scen, PILOT_REP, catalog=catalog)
        dgp_sec = time.perf_counter() - t_dgp0

        # 1. Verify & load exact Stage 2C full-history (w <= 104) estimates
        t_s2c0 = time.perf_counter()
        aligned = load_and_verify_stage2c_estimates(
            stage2c_dir=stage2c_dir,
            dgp_cfg=dgp_cfg,
            est_cfg=est_cfg,
            bundle_historical=bundle.historical,
            scenario_id=scen,
            replication_id=PILOT_REP,
        )
        stage2c_verify_sec = time.perf_counter() - t_s2c0
        full_estimates = aligned.estimates_by_estimator

        # 2. Separately estimate validation-window (w <= 78) elasticities
        t_val0 = time.perf_counter()
        val_estimates: Dict[str, Dict[int, SegmentEstimate]] = {e: {} for e in ESTIMATORS}
        for sid in seg_ids:
            fr_tr = prepare_segment_estimation_frame(bundle.historical, sid, estimation_window="train")
            dml_seed = int(
                dgp_cfg.root_seed + est_cfg.seed_offset + 500000 + scen_idx * 1000 + PILOT_REP * 100 + sid
            )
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

        # Record full Stage 2C & validation alignment diagnostics
        for est_name in ESTIMATORS:
            for sid in seg_ids:
                fe = full_estimates[est_name][sid]
                ve = val_estimates[est_name][sid]
                align_rows.append(
                    {
                        "scenario": scen,
                        "replication": PILOT_REP,
                        "estimator": est_name,
                        "segment_id": sid,
                        "segment_name": seg_name_map[sid],
                        "val_status": ve.status,
                        "val_theta_hat": ve.theta_hat,
                        "val_econ_point": ve.econ_point,
                        "val_dropped_cols": "|".join(ve.dropped_nuisance_cols),
                        "val_eff_rank": ve.effective_control_rank,
                        "full_status_stage2c": fe.status,
                        "full_theta_hat": fe.theta_hat,
                        "full_se_cr": fe.se_cr,
                        "full_ci_low": fe.ci_stat_low,
                        "full_ci_high": fe.ci_stat_high,
                        "full_econ_point": fe.econ_point,
                        "full_econ_ci_low": fe.econ_ci_low,
                        "full_econ_ci_high": fe.econ_ci_high,
                        "empty_econ_intersection": fe.empty_econ_intersection,
                        "sign_violation": fe.theta_hat >= 0.0,
                        "bound_violation": (fe.theta_hat < 0.0) and (fe.theta_hat > est_cfg.economic_bounds.max_elasticity or fe.theta_hat < est_cfg.economic_bounds.min_elasticity),
                        "max_s2c_ols_theta_diff": aligned.max_ols_theta_diff,
                        "max_s2c_ols_se_diff": aligned.max_ols_se_diff,
                        "verified_dml_split_hashes": aligned.verified_dml_split_hashes,
                    }
                )

        # 3. Execute operational tracks (shared_baseline + estimator_specific)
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
            random_state=PILOT_REP,
        )
        forecast_sec = time.perf_counter() - t_fc0

        # Evaluation-only Track 1 controlled ground-truth baseline (isolated from operational inputs)
        w_truth = bundle.ground_truth.future_weekly_truth.copy()
        q_truth = (
            w_truth.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
            .sum()
            .rename(columns={"true_mu0": "true_mu0_quarterly"})
        )

        # 4. Evaluate forecast accuracy & verify Stage 4 readiness data contracts
        t_rd0 = time.perf_counter()
        track_runs = [suite.shared_baseline] + [suite.estimator_specific[e] for e in ESTIMATORS]

        # Build shared_baseline policy inputs for EACH policy estimator (M1/M2/M3) to prove identical baseline demand
        shared_policy_inputs = {}
        for pol_est in ESTIMATORS:
            pin = build_optimisation_policy_inputs(
                dgp_cfg=dgp_cfg,
                econ_bounds=est_cfg.economic_bounds,
                scenario_id=scen,
                replication_id=PILOT_REP,
                panel=bundle.historical,
                catalog=bundle.catalog,
                future_planning=bundle.future_planning,
                forecast_result=suite.shared_baseline,
                policy_estimates=full_estimates[pol_est],
            )
            stats_rd = verify_readiness_arithmetic(pin, suite.shared_baseline, dgp_cfg, full_estimates[pol_est])
            shared_policy_inputs[pol_est] = pin

            eq_diff = 0.0
            if pol_est != "M3_DoubleML_PLR" and "M3_DoubleML_PLR" in shared_policy_inputs:
                eq_diff = float(
                    np.max(
                        np.abs(
                            pin.product_market_df["mu0_hat_quarterly"].to_numpy()
                            - shared_policy_inputs["M3_DoubleML_PLR"].product_market_df["mu0_hat_quarterly"].to_numpy()
                        )
                    )
                )
            readiness_rows.append(
                {
                    "scenario": scen,
                    "replication": PILOT_REP,
                    "track": "shared_baseline",
                    "policy_estimator": pol_est,
                    "forecast_source": suite.shared_baseline.estimator_source,
                    "shared_mu0_eq_max_diff": eq_diff,
                    "deployable_segments": int(pin.segment_elasticity_df["is_deployable"].sum()),
                    **stats_rd,
                }
            )

        for res in track_runs:
            wm, qm, seg_m, mkt_m = _evaluate_against_ground_truth(res, w_truth, q_truth)
            phi_vals = list(res.smearing.phi_by_horizon.values())
            forecast_rows.append(
                {
                    "config_tier": dgp_cfg.config_tier,
                    "scenario": scen,
                    "replication": PILOT_REP,
                    "track": res.track_name,
                    "estimator_source": res.estimator_source,
                    "status": res.status,
                    "selected_model": res.selected_model,
                    "wape_f1": res.validation_wape_by_model["F1_Seasonal_Trailing_Mean"],
                    "wape_f2": res.validation_wape_by_model["F2_Panel_Ridge"],
                    "wape_f3": res.validation_wape_by_model["F3_HGB_Direct"],
                    "weekly_mae": wm["mae"],
                    "weekly_rmse": wm["rmse"],
                    "weekly_bias": wm["bias"],
                    "weekly_wape": wm["wape"],
                    "quarterly_mae": qm["mae"],
                    "quarterly_rmse": qm["rmse"],
                    "quarterly_bias": qm["bias"],
                    "quarterly_wape": qm["wape"],
                    "phi_h_mean": float(np.mean(phi_vals)),
                    "phi_h_min": float(np.min(phi_vals)),
                    "phi_h_max": float(np.max(phi_vals)),
                    "nonfinite_smear_res": res.smearing.nonfinite_residual_count,
                    "clipped_smear_res": res.smearing.clipped_residual_count,
                    "warnings": "; ".join(res.warnings),
                    "elapsed_sec": res.elapsed_sec,
                }
            )
            seg_m["scenario"] = scen
            seg_m["track"] = res.track_name
            seg_m["estimator_source"] = res.estimator_source
            seg_m["segment_name"] = seg_m["segment_id"].map(seg_name_map)
            seg_err_rows.extend(seg_m.to_dict("records"))

            mkt_m["scenario"] = scen
            mkt_m["track"] = res.track_name
            mkt_m["estimator_source"] = res.estimator_source
            mkt_err_rows.extend(mkt_m.to_dict("records"))

            for h, phi_h in res.smearing.phi_by_horizon.items():
                smear_rows.append(
                    {
                        "scenario": scen,
                        "track": res.track_name,
                        "estimator_source": res.estimator_source,
                        "horizon": int(h),
                        "phi_h": float(phi_h),
                        "sample_count": int(res.smearing.sample_count_by_horizon[h]),
                    }
                )

            if res.track_name == "estimator_specific":
                pin_sp = build_optimisation_policy_inputs(
                    dgp_cfg=dgp_cfg,
                    econ_bounds=est_cfg.economic_bounds,
                    scenario_id=scen,
                    replication_id=PILOT_REP,
                    panel=bundle.historical,
                    catalog=bundle.catalog,
                    future_planning=bundle.future_planning,
                    forecast_result=res,
                    policy_estimates=full_estimates[res.estimator_source],
                )
                stats_sp = verify_readiness_arithmetic(pin_sp, res, dgp_cfg, full_estimates[res.estimator_source])
                readiness_rows.append(
                    {
                        "scenario": scen,
                        "replication": PILOT_REP,
                        "track": "estimator_specific",
                        "policy_estimator": res.estimator_source,
                        "forecast_source": res.estimator_source,
                        "shared_mu0_eq_max_diff": 0.0,
                        "deployable_segments": int(pin_sp.segment_elasticity_df["is_deployable"].sum()),
                        **stats_sp,
                    }
                )
        readiness_verify_sec = time.perf_counter() - t_rd0

        mem = proc.memory_info()
        rss_mb = mem.rss / (1024.0 * 1024.0)
        peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)
        total_sr = time.perf_counter() - t_sr0
        runtime_rows.append(
            {
                "scenario": scen,
                "replication": PILOT_REP,
                "dgp_sec": dgp_sec,
                "stage2c_verify_sec": stage2c_verify_sec,
                "val_est_sec": val_est_sec,
                "forecast_sec": forecast_sec,
                "readiness_verify_sec": readiness_verify_sec,
                "total_sec": total_sr,
                "rss_mb": rss_mb,
                "peak_wset_mb": peak_wset_mb,
            }
        )
        m3_row = [r for r in forecast_rows if r["scenario"] == scen and r["track"] == "shared_baseline"][0]
        print(
            f"[{scen} rep=0] val_est={val_est_sec:.2f}s fcast={forecast_sec:.2f}s total={total_sr:.2f}s "
            f"| M3 q_wape={m3_row['quarterly_wape']:.4f} model={m3_row['selected_model']} peak={peak_wset_mb:.1f}MB",
            flush=True,
        )

    pd.DataFrame(forecast_rows).to_csv(out_dir / "pilot_forecast_summary.csv", index=False)
    pd.DataFrame(seg_err_rows).to_csv(out_dir / "pilot_segment_errors.csv", index=False)
    pd.DataFrame(mkt_err_rows).to_csv(out_dir / "pilot_market_errors.csv", index=False)
    pd.DataFrame(smear_rows).to_csv(out_dir / "pilot_smearing_factors.csv", index=False)
    pd.DataFrame(align_rows).to_csv(out_dir / "pilot_stage2c_alignment.csv", index=False)
    pd.DataFrame(readiness_rows).to_csv(out_dir / "pilot_readiness_verification.csv", index=False)
    rt_df = pd.DataFrame(runtime_rows)
    rt_df.to_csv(out_dir / "pilot_runtime_memory_log.csv", index=False)

    mean_sr = float(rt_df["total_sec"].mean())
    proj_tier1_h = mean_sr * 80.0 / 3600.0   # 4 scenarios x 20 reps
    proj_tier2_h = mean_sr * 200.0 / 3600.0  # 4 scenarios x 50 reps
    snap = {
        "stage": "Stage 3B Fallback-Mid Pilot",
        "dgp_config": dgp_cfg.model_dump(),
        "estimators_config": est_cfg.model_dump(),
        "forecasting_config": fcast_cfg.model_dump(),
        "total_wall_sec": time.perf_counter() - t_wall0,
        "mean_scen_rep_sec": mean_sr,
        "peak_wset_mb_max": float(rt_df["peak_wset_mb"].max()),
        "end_rss_mb": float(rt_df["rss_mb"].iloc[-1]),
        "projected_fallback_mid_tier1_r20_hours": proj_tier1_h,
        "projected_fallback_mid_tier2_r50_hours": proj_tier2_h,
        "failed_runs": int(sum(1 for r in forecast_rows if r["status"] != "ok")),
        "warning_runs": int(sum(1 for r in forecast_rows if r["warnings"])),
    }
    (out_dir / "pilot_config_snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(
        f"Stage 3B Pilot Complete in {snap['total_wall_sec']:.2f}s | "
        f"Proj R=20: {proj_tier1_h:.2f}h, Proj R=50: {proj_tier2_h:.2f}h | peak={snap['peak_wset_mb_max']:.1f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
