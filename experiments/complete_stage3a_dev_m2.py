"""Stage 3A Closure: Complete missing M2_Adjusted_OLS Dev forecasting runs and reconcile tables."""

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
    fit_naive_ols,
    prepare_segment_estimation_frame,
)
from causal_pricing.forecasting import run_baseline_forecast


SCENARIOS: tuple[ScenarioId, ...] = ("S1", "S2", "S3", "S4")


def _compute_error_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    err = pred - truth
    denom = float(np.sum(truth))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "bias": float(np.mean(err)),
        "wape": float(np.sum(np.abs(err)) / denom) if denom > 0.0 else float("nan"),
    }


def _evaluate_m2_run(
    res,
    weekly_truth: pd.DataFrame,
    quarterly_truth: pd.DataFrame,
):
    w_merged = res.weekly_predictions.merge(
        weekly_truth[["product_id", "market_id", "segment_id", "week", "true_mu0"]],
        on=["product_id", "market_id", "segment_id", "week"],
        how="inner",
        validate="one_to_one",
    )
    q_merged = res.quarterly_predictions.merge(
        quarterly_truth[["product_id", "market_id", "segment_id", "true_mu0_quarterly"]],
        on=["product_id", "market_id", "segment_id"],
        how="inner",
        validate="one_to_one",
    )
    wm = _compute_error_metrics(w_merged["mu0_hat_weekly"].to_numpy(float), w_merged["true_mu0"].to_numpy(float))
    qm = _compute_error_metrics(q_merged["mu0_hat_quarterly"].to_numpy(float), q_merged["true_mu0_quarterly"].to_numpy(float))

    seg_rows: List[Dict[str, Any]] = []
    for sid, w_sub in w_merged.groupby("segment_id"):
        q_sub = q_merged.loc[q_merged["segment_id"] == sid]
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
    for mid, w_sub in w_merged.groupby("market_id"):
        q_sub = q_merged.loc[q_merged["market_id"] == mid]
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

    return (
        {
            "weekly_mae": wm["mae"],
            "weekly_rmse": wm["rmse"],
            "weekly_bias": wm["bias"],
            "weekly_wape": wm["wape"],
            "quarterly_mae": qm["mae"],
            "quarterly_rmse": qm["rmse"],
            "quarterly_bias": qm["bias"],
            "quarterly_wape": qm["wape"],
        },
        pd.DataFrame(seg_rows),
        pd.DataFrame(mkt_rows),
    )


def main() -> None:
    t0_wall = time.perf_counter()
    proc = psutil.Process(os.getpid())

    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    fcast_cfg = load_forecasting_config(REPO_ROOT / "configs" / "forecasting.yaml")
    catalog = build_catalog_and_markets(dgp_cfg)

    seg_ids = [s.segment_id for s in dgp_cfg.segments]
    seg_name_map = {s.segment_id: s.name for s in dgp_cfg.segments}
    n_reps = int(dgp_cfg.panel.replications)

    out_dir = REPO_ROOT / "results" / "stage3a_dev"
    arch_dir = out_dir / "archive_initial_m2_failure"
    if not arch_dir.exists():
        raise FileNotFoundError("Preserved Stage 3A archive directory not found")

    # Verify M1 invariance spot-check before reusing M1/M3/shared_baseline archive
    b_check = simulate_replication(dgp_cfg, "S1", 0, catalog=catalog)
    fr_m1 = prepare_segment_estimation_frame(b_check.historical, 1, estimation_window="train")
    m1_live = fit_naive_ols(fr_m1, est_cfg)
    arch_elast = pd.read_csv(arch_dir / "dev_elasticity_statuses.csv")
    arch_m1_row = arch_elast[
        (arch_elast["scenario"] == "S1")
        & (arch_elast["replication"] == 0)
        & (arch_elast["window"] == "train")
        & (arch_elast["estimator"] == "M1_Naive_OLS")
        & (arch_elast["segment_id"] == 1)
    ].iloc[0]
    assert abs(m1_live.theta_hat - float(arch_m1_row["theta_hat"])) <= 1e-12

    m2_elast_updates: List[Dict[str, Any]] = []
    m2_run_rows: List[Dict[str, Any]] = []
    m2_seg_rows: List[Dict[str, Any]] = []
    m2_mkt_rows: List[Dict[str, Any]] = []
    m2_smear_rows: List[Dict[str, Any]] = []
    m2_rt_rows: List[Dict[str, Any]] = []

    for scen in SCENARIOS:
        for rep in range(n_reps):
            t_sr0 = time.perf_counter()
            bundle = simulate_replication(dgp_cfg, scen, rep, catalog=catalog)

            t_est0 = time.perf_counter()
            val_m2: Dict[int, SegmentEstimate] = {}
            full_m2: Dict[int, SegmentEstimate] = {}
            for sid in seg_ids:
                fr_tr = prepare_segment_estimation_frame(bundle.historical, sid, estimation_window="train")
                fr_hi = prepare_segment_estimation_frame(bundle.historical, sid, estimation_window="hist")
                val_m2[sid] = fit_adjusted_ols(fr_tr, est_cfg)
                full_m2[sid] = fit_adjusted_ols(fr_hi, est_cfg)

                for win_label, est_obj in [("train", val_m2[sid]), ("hist", full_m2[sid])]:
                    assert est_obj.status == "ok", f"M2 failed unexpectedly on {scen} rep={rep} win={win_label} seg={sid}: {est_obj.error_message}"
                    m2_elast_updates.append(
                        {
                            "scenario": scen,
                            "replication": rep,
                            "window": win_label,
                            "estimator": "M2_Adjusted_OLS",
                            "segment_id": sid,
                            "segment_name": seg_name_map[sid],
                            "status": est_obj.status,
                            "theta_hat": est_obj.theta_hat,
                            "econ_point": est_obj.econ_point,
                            "econ_sign_violation": est_obj.econ_sign_violation,
                            "econ_clipped_point": est_obj.econ_clipped_point,
                            "error_message": est_obj.error_message,
                            "dropped_nuisance_cols": "|".join(est_obj.dropped_nuisance_cols),
                            "effective_control_rank": est_obj.effective_control_rank,
                        }
                    )
            est_sec = time.perf_counter() - t_est0

            t_fc0 = time.perf_counter()
            res = run_baseline_forecast(
                panel=bundle.historical,
                future_planning=bundle.future_planning,
                val_estimates=val_m2,
                full_estimates=full_m2,
                expected_segment_ids=seg_ids,
                forecast_cfg=fcast_cfg,
                econ_bounds=est_cfg.economic_bounds,
                track_name="estimator_specific",
                estimator_source="M2_Adjusted_OLS",
                random_state=rep,
            )
            fc_sec = time.perf_counter() - t_fc0
            assert res.status == "ok", res.error_message

            w_truth = bundle.ground_truth.future_weekly_truth.copy()
            q_truth = (
                w_truth.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
                .sum()
                .rename(columns={"true_mu0": "true_mu0_quarterly"})
            )
            agg_m, seg_m, mkt_m = _evaluate_m2_run(res, w_truth, q_truth)
            phi_vals = list(res.smearing.phi_by_horizon.values())

            m2_run_rows.append(
                {
                    "config_tier": dgp_cfg.config_tier,
                    "scenario": scen,
                    "replication": rep,
                    "track": "estimator_specific",
                    "estimator_source": "M2_Adjusted_OLS",
                    "status": res.status,
                    "selected_model": res.selected_model or "",
                    "wape_f1": res.validation_wape_by_model["F1_Seasonal_Trailing_Mean"],
                    "wape_f2": res.validation_wape_by_model["F2_Panel_Ridge"],
                    "wape_f3": res.validation_wape_by_model["F3_HGB_Direct"],
                    **agg_m,
                    "phi_h_mean": float(np.mean(phi_vals)),
                    "phi_h_min": float(np.min(phi_vals)),
                    "phi_h_max": float(np.max(phi_vals)),
                    "nonfinite_smear_res": res.smearing.nonfinite_residual_count,
                    "clipped_smear_res": res.smearing.clipped_residual_count,
                    "warnings": "; ".join(res.warnings),
                    "error_message": res.error_message,
                    "elapsed_sec": res.elapsed_sec,
                }
            )
            seg_m["scenario"] = scen
            seg_m["replication"] = rep
            seg_m["track"] = "estimator_specific"
            seg_m["estimator_source"] = "M2_Adjusted_OLS"
            seg_m["segment_name"] = seg_m["segment_id"].map(seg_name_map)
            m2_seg_rows.extend(seg_m.to_dict("records"))

            mkt_m["scenario"] = scen
            mkt_m["replication"] = rep
            mkt_m["track"] = "estimator_specific"
            mkt_m["estimator_source"] = "M2_Adjusted_OLS"
            m2_mkt_rows.extend(mkt_m.to_dict("records"))

            for h, phi_h in res.smearing.phi_by_horizon.items():
                m2_smear_rows.append(
                    {
                        "scenario": scen,
                        "replication": rep,
                        "track": "estimator_specific",
                        "estimator_source": "M2_Adjusted_OLS",
                        "horizon": int(h),
                        "phi_h": float(phi_h),
                        "sample_count": int(res.smearing.sample_count_by_horizon[h]),
                    }
                )

            mem = proc.memory_info()
            rss_mb = mem.rss / (1024.0 * 1024.0)
            peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)
            m2_rt_rows.append(
                {
                    "scenario": scen,
                    "replication": rep,
                    "m2_estimation_sec": est_sec,
                    "m2_forecasting_sec": fc_sec,
                    "total_sec": time.perf_counter() - t_sr0,
                    "rss_mb": rss_mb,
                    "peak_wset_mb": peak_wset_mb,
                }
            )
            print(f"[M2 {scen} rep={rep}] model={res.selected_model} q_wape={agg_m['quarterly_wape']:.4f} elapsed={fc_sec:.2f}s", flush=True)

    # Merge M2 results cleanly with preserved non-M2 archived tables
    arch_elast_kept = arch_elast[arch_elast["estimator"] != "M2_Adjusted_OLS"].copy()
    arch_elast_kept["dropped_nuisance_cols"] = ""
    arch_elast_kept["effective_control_rank"] = np.nan
    merged_elast = pd.concat([arch_elast_kept, pd.DataFrame(m2_elast_updates)], ignore_index=True)
    merged_elast.sort_values(["scenario", "replication", "window", "estimator", "segment_id"]).to_csv(
        out_dir / "dev_elasticity_statuses.csv", index=False
    )

    arch_runs = pd.read_csv(arch_dir / "dev_forecast_run_summary.csv")
    merged_runs = pd.concat(
        [arch_runs[arch_runs["estimator_source"] != "M2_Adjusted_OLS"], pd.DataFrame(m2_run_rows)],
        ignore_index=True,
    )
    track_order = {"shared_baseline": 0, "estimator_specific": 1}
    est_order = {"M3_DoubleML_PLR": 0, "M1_Naive_OLS": 1, "M2_Adjusted_OLS": 2}
    merged_runs["_t_ord"] = merged_runs["track"].map(track_order)
    merged_runs["_e_ord"] = merged_runs["estimator_source"].map(est_order)
    merged_runs = merged_runs.sort_values(["scenario", "replication", "_t_ord", "_e_ord"]).drop(columns=["_t_ord", "_e_ord"]).reset_index(drop=True)
    merged_runs.to_csv(out_dir / "dev_forecast_run_summary.csv", index=False)

    arch_seg = pd.read_csv(arch_dir / "dev_segment_errors.csv")
    merged_seg = pd.concat([arch_seg[arch_seg["estimator_source"] != "M2_Adjusted_OLS"], pd.DataFrame(m2_seg_rows)], ignore_index=True)
    merged_seg.sort_values(["scenario", "replication", "track", "estimator_source", "segment_id"]).to_csv(
        out_dir / "dev_segment_errors.csv", index=False
    )

    arch_mkt = pd.read_csv(arch_dir / "dev_market_errors.csv")
    merged_mkt = pd.concat([arch_mkt[arch_mkt["estimator_source"] != "M2_Adjusted_OLS"], pd.DataFrame(m2_mkt_rows)], ignore_index=True)
    merged_mkt.sort_values(["scenario", "replication", "track", "estimator_source", "market_id"]).to_csv(
        out_dir / "dev_market_errors.csv", index=False
    )

    arch_smear = pd.read_csv(arch_dir / "dev_smearing_factors.csv")
    merged_smear = pd.concat([arch_smear[arch_smear["estimator_source"] != "M2_Adjusted_OLS"], pd.DataFrame(m2_smear_rows)], ignore_index=True)
    merged_smear.sort_values(["scenario", "replication", "track", "estimator_source", "horizon"]).to_csv(
        out_dir / "dev_smearing_factors.csv", index=False
    )

    # Recompute reconciled scenario, segment, and market summary tables
    scen_summary_rows: List[Dict[str, Any]] = []
    for (scen, track, est_src), grp in merged_runs.groupby(["scenario", "track", "estimator_source"], sort=False):
        ok_grp = grp[grp["status"] == "ok"]
        n_ok = len(ok_grp)
        row: Dict[str, Any] = {
            "scenario": scen,
            "track": track,
            "estimator_source": est_src,
            "n_replications": len(grp),
            "n_ok": n_ok,
            "n_failed": len(grp) - n_ok,
            "selected_models": "|".join(sorted(ok_grp["selected_model"].unique().tolist())) if n_ok else "",
        }
        for col in [
            "wape_f1", "wape_f2", "wape_f3",
            "weekly_mae", "weekly_rmse", "weekly_bias", "weekly_wape",
            "quarterly_mae", "quarterly_rmse", "quarterly_bias", "quarterly_wape",
            "phi_h_mean",
        ]:
            vals = ok_grp[col].dropna()
            row[f"mean_{col}"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"sd_{col}"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        scen_summary_rows.append(row)

    pd.DataFrame(scen_summary_rows).to_csv(out_dir / "dev_scenario_summary.csv", index=False)

    merged_seg.groupby(["scenario", "track", "estimator_source", "segment_id", "segment_name"], as_index=False).agg(
        weekly_mae=("weekly_mae", "mean"),
        weekly_wape=("weekly_wape", "mean"),
        quarterly_mae=("quarterly_mae", "mean"),
        quarterly_rmse=("quarterly_rmse", "mean"),
        quarterly_bias=("quarterly_bias", "mean"),
        quarterly_wape=("quarterly_wape", "mean"),
    ).to_csv(out_dir / "dev_segment_summary.csv", index=False)

    merged_mkt.groupby(["scenario", "track", "estimator_source", "market_id"], as_index=False).agg(
        weekly_mae=("weekly_mae", "mean"),
        weekly_wape=("weekly_wape", "mean"),
        quarterly_mae=("quarterly_mae", "mean"),
        quarterly_rmse=("quarterly_rmse", "mean"),
        quarterly_bias=("quarterly_bias", "mean"),
        quarterly_wape=("quarterly_wape", "mean"),
    ).to_csv(out_dir / "dev_market_summary.csv", index=False)

    m2_rt_df = pd.DataFrame(m2_rt_rows)
    m2_rt_df.to_csv(out_dir / "dev_m2_completion_runtime.csv", index=False)

    arch_manifest = json.loads((arch_dir / "dev_run_manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "config_tier": dgp_cfg.config_tier,
        "replications": n_reps,
        "scenarios": list(SCENARIOS),
        "estimators": ["M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR"],
        "initial_run_wall_sec": arch_manifest["total_wall_sec"],
        "m2_completion_wall_sec": time.perf_counter() - t0_wall,
        "initial_peak_wset_mb_max": arch_manifest["peak_wset_mb_max"],
        "m2_completion_peak_wset_mb_max": float(m2_rt_df["peak_wset_mb"].max()),
        "total_forecast_runs": len(merged_runs),
        "ok_forecast_runs": int((merged_runs["status"] == "ok").sum()),
        "failed_forecast_runs": int((merged_runs["status"] != "ok").sum()),
        "warning_runs": int((merged_runs["warnings"].fillna("").astype(str) != "").sum()),
        "wape_definition": "sum(|pred - true_mu0|) / sum(true_mu0)",
    }
    (out_dir / "dev_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"M2 completion done in {manifest['m2_completion_wall_sec']:.2f}s | total_ok={manifest['ok_forecast_runs']}/{manifest['total_forecast_runs']}")


if __name__ == "__main__":
    main()
