"""Stage 3A Development Benchmark: Quarterly Baseline Demand Forecasting on Dev (R=3, S1-S4)."""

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
    ForecastRunResult,
    run_operational_forecast_tracks,
)


SCENARIOS: tuple[ScenarioId, ...] = ("S1", "S2", "S3", "S4")
ESTIMATORS: tuple[str, ...] = ("M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR")


def _fit_all_estimators_for_window(
    bundle,
    dgp_cfg,
    est_cfg,
    scen_idx: int,
    rep: int,
    window: str,
) -> Dict[str, Dict[int, SegmentEstimate]]:
    """Fit M1, M2, and M3 strictly on historical estimation window ('train' or 'hist')."""
    out: Dict[str, Dict[int, SegmentEstimate]] = {e: {} for e in ESTIMATORS}
    win_offset = 0 if window == "hist" else 50
    for sid in sorted(bundle.catalog.products["segment_id"].unique().tolist()):
        frame = prepare_segment_estimation_frame(
            bundle.historical,
            segment_id=int(sid),
            estimation_window=window,
        )
        dml_seed = int(
            dgp_cfg.root_seed
            + est_cfg.seed_offset
            + win_offset * 10000
            + scen_idx * 1000
            + rep * 100
            + int(sid)
        )
        splits = generate_repeated_market_splits(
            clusters=frame.clusters,
            n_folds=est_cfg.cross_fitting.n_folds,
            n_rep=est_cfg.cross_fitting.n_rep,
            seed=dml_seed,
        )
        out["M1_Naive_OLS"][int(sid)] = fit_naive_ols(frame, est_cfg)
        out["M2_Adjusted_OLS"][int(sid)] = fit_adjusted_ols(frame, est_cfg)
        est_m3, _, _, _ = fit_doubleml_plr(
            frame=frame,
            cfg=est_cfg,
            seed=dml_seed,
            splits=splits,
        )
        out["M3_DoubleML_PLR"][int(sid)] = est_m3
    return out


def _compute_error_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, signed bias (pred - truth), and WAPE = sum|e| / sum(truth)."""
    err = pred - truth
    denom = float(np.sum(truth))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "bias": float(np.mean(err)),
        "wape": float(np.sum(np.abs(err)) / denom) if denom > 0.0 else float("nan"),
        "mean_truth": float(np.mean(truth)),
        "mean_pred": float(np.mean(pred)),
    }


def _evaluate_forecast_run(
    res: ForecastRunResult,
    weekly_truth: pd.DataFrame,
    quarterly_truth: pd.DataFrame,
) -> tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate one operational forecast run against evaluation-only true_mu0."""
    if res.status != "ok":
        return (
            {
                "weekly_mae": float("nan"),
                "weekly_rmse": float("nan"),
                "weekly_bias": float("nan"),
                "weekly_wape": float("nan"),
                "quarterly_mae": float("nan"),
                "quarterly_rmse": float("nan"),
                "quarterly_bias": float("nan"),
                "quarterly_wape": float("nan"),
            },
            pd.DataFrame(),
            pd.DataFrame(),
        )

    w_merged = res.weekly_predictions.merge(
        weekly_truth[["product_id", "market_id", "segment_id", "week", "true_mu0"]],
        on=["product_id", "market_id", "segment_id", "week"],
        how="inner",
        validate="one_to_one",
    )
    if len(w_merged) != len(weekly_truth):
        raise AssertionError(
            f"Weekly evaluation merge count mismatch: {len(w_merged)} vs {len(weekly_truth)}"
        )
    w_metrics = _compute_error_metrics(
        w_merged["mu0_hat_weekly"].to_numpy(dtype=float),
        w_merged["true_mu0"].to_numpy(dtype=float),
    )

    q_merged = res.quarterly_predictions.merge(
        quarterly_truth[["product_id", "market_id", "segment_id", "true_mu0_quarterly"]],
        on=["product_id", "market_id", "segment_id"],
        how="inner",
        validate="one_to_one",
    )
    if len(q_merged) != len(quarterly_truth):
        raise AssertionError(
            f"Quarterly evaluation merge count mismatch: {len(q_merged)} vs {len(quarterly_truth)}"
        )
    q_metrics = _compute_error_metrics(
        q_merged["mu0_hat_quarterly"].to_numpy(dtype=float),
        q_merged["true_mu0_quarterly"].to_numpy(dtype=float),
    )

    # Segment-level and market-level errors (both weekly and quarterly)
    seg_rows: List[Dict[str, Any]] = []
    for sid, w_sub in w_merged.groupby("segment_id"):
        q_sub = q_merged.loc[q_merged["segment_id"] == sid]
        wm = _compute_error_metrics(w_sub["mu0_hat_weekly"].to_numpy(), w_sub["true_mu0"].to_numpy())
        qm = _compute_error_metrics(q_sub["mu0_hat_quarterly"].to_numpy(), q_sub["true_mu0_quarterly"].to_numpy())
        seg_rows.append(
            {
                "segment_id": int(sid),
                "weekly_mae": wm["mae"],
                "weekly_rmse": wm["rmse"],
                "weekly_bias": wm["bias"],
                "weekly_wape": wm["wape"],
                "quarterly_mae": qm["mae"],
                "quarterly_rmse": qm["rmse"],
                "quarterly_bias": qm["bias"],
                "quarterly_wape": qm["wape"],
            }
        )

    mkt_rows: List[Dict[str, Any]] = []
    for mid, w_sub in w_merged.groupby("market_id"):
        q_sub = q_merged.loc[q_merged["market_id"] == mid]
        wm = _compute_error_metrics(w_sub["mu0_hat_weekly"].to_numpy(), w_sub["true_mu0"].to_numpy())
        qm = _compute_error_metrics(q_sub["mu0_hat_quarterly"].to_numpy(), q_sub["true_mu0_quarterly"].to_numpy())
        mkt_rows.append(
            {
                "market_id": int(mid),
                "weekly_mae": wm["mae"],
                "weekly_rmse": wm["rmse"],
                "weekly_bias": wm["bias"],
                "weekly_wape": wm["wape"],
                "quarterly_mae": qm["mae"],
                "quarterly_rmse": qm["rmse"],
                "quarterly_bias": qm["bias"],
                "quarterly_wape": qm["wape"],
            }
        )

    return (
        {
            "weekly_mae": w_metrics["mae"],
            "weekly_rmse": w_metrics["rmse"],
            "weekly_bias": w_metrics["bias"],
            "weekly_wape": w_metrics["wape"],
            "quarterly_mae": q_metrics["mae"],
            "quarterly_rmse": q_metrics["rmse"],
            "quarterly_bias": q_metrics["bias"],
            "quarterly_wape": q_metrics["wape"],
        },
        pd.DataFrame(seg_rows),
        pd.DataFrame(mkt_rows),
    )


def main() -> None:
    t_wall_start = time.perf_counter()
    proc = psutil.Process(os.getpid())

    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    fcast_cfg = load_forecasting_config(REPO_ROOT / "configs" / "forecasting.yaml")
    catalog = build_catalog_and_markets(dgp_cfg)

    seg_ids = [s.segment_id for s in dgp_cfg.segments]
    seg_name_map = {s.segment_id: s.name for s in dgp_cfg.segments}
    n_reps = int(dgp_cfg.panel.replications)  # 3

    out_dir = REPO_ROOT / "results" / "stage3a_dev"
    out_dir.mkdir(parents=True, exist_ok=True)

    elast_rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    seg_err_rows: List[Dict[str, Any]] = []
    mkt_err_rows: List[Dict[str, Any]] = []
    smear_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for scen_idx, scen in enumerate(SCENARIOS):
        for rep in range(n_reps):
            t_sr0 = time.perf_counter()
            bundle = simulate_replication(dgp_cfg, scen, rep, catalog=catalog)

            # Fit both train-boundary (w<=78) and hist-boundary (w<=104) elasticities
            t_est0 = time.perf_counter()
            val_estimates = _fit_all_estimators_for_window(bundle, dgp_cfg, est_cfg, scen_idx, rep, "train")
            full_estimates = _fit_all_estimators_for_window(bundle, dgp_cfg, est_cfg, scen_idx, rep, "hist")
            est_sec = time.perf_counter() - t_est0

            for win_label, est_dict in [("train", val_estimates), ("hist", full_estimates)]:
                for est_name in ESTIMATORS:
                    for sid in seg_ids:
                        e = est_dict[est_name][sid]
                        elast_rows.append(
                            {
                                "scenario": scen,
                                "replication": rep,
                                "window": win_label,
                                "estimator": est_name,
                                "segment_id": sid,
                                "segment_name": seg_name_map[sid],
                                "status": e.status,
                                "theta_hat": e.theta_hat,
                                "econ_point": e.econ_point,
                                "econ_sign_violation": e.econ_sign_violation,
                                "econ_clipped_point": e.econ_clipped_point,
                                "error_message": e.error_message,
                            }
                        )

            # Run operational forecasting tracks (Shared-Baseline + Estimator-Specific)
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
                random_state=rep,
            )
            fc_sec = time.perf_counter() - t_fc0

            # Evaluation-only Track 1 ground truth baseline (strictly outside forecaster)
            w_truth = bundle.ground_truth.future_weekly_truth.copy()
            q_truth = (
                w_truth.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
                .sum()
                .rename(columns={"true_mu0": "true_mu0_quarterly"})
            )

            mem = proc.memory_info()
            rss_mb = mem.rss / (1024.0 * 1024.0)
            peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)

            all_track_runs: List[ForecastRunResult] = [suite.shared_baseline] + [
                suite.estimator_specific[e] for e in ESTIMATORS
            ]
            for res in all_track_runs:
                agg_m, seg_m, mkt_m = _evaluate_forecast_run(res, w_truth, q_truth)
                phi_vals = list(res.smearing.phi_by_horizon.values()) if res.smearing else []
                run_rows.append(
                    {
                        "config_tier": dgp_cfg.config_tier,
                        "scenario": scen,
                        "replication": rep,
                        "track": res.track_name,
                        "estimator_source": res.estimator_source,
                        "status": res.status,
                        "selected_model": res.selected_model or "",
                        "wape_f1": res.validation_wape_by_model.get("F1_Seasonal_Trailing_Mean", float("nan")),
                        "wape_f2": res.validation_wape_by_model.get("F2_Panel_Ridge", float("nan")),
                        "wape_f3": res.validation_wape_by_model.get("F3_HGB_Direct", float("nan")),
                        **agg_m,
                        "phi_h_mean": float(np.mean(phi_vals)) if phi_vals else float("nan"),
                        "phi_h_min": float(np.min(phi_vals)) if phi_vals else float("nan"),
                        "phi_h_max": float(np.max(phi_vals)) if phi_vals else float("nan"),
                        "nonfinite_smear_res": res.smearing.nonfinite_residual_count if res.smearing else 0,
                        "clipped_smear_res": res.smearing.clipped_residual_count if res.smearing else 0,
                        "warnings": "; ".join(res.warnings),
                        "error_message": res.error_message,
                        "elapsed_sec": res.elapsed_sec,
                    }
                )
                if not seg_m.empty:
                    seg_m["scenario"] = scen
                    seg_m["replication"] = rep
                    seg_m["track"] = res.track_name
                    seg_m["estimator_source"] = res.estimator_source
                    seg_m["segment_name"] = seg_m["segment_id"].map(seg_name_map)
                    seg_err_rows.extend(seg_m.to_dict("records"))
                if not mkt_m.empty:
                    mkt_m["scenario"] = scen
                    mkt_m["replication"] = rep
                    mkt_m["track"] = res.track_name
                    mkt_m["estimator_source"] = res.estimator_source
                    mkt_err_rows.extend(mkt_m.to_dict("records"))
                if res.smearing is not None:
                    for h, phi_h in res.smearing.phi_by_horizon.items():
                        smear_rows.append(
                            {
                                "scenario": scen,
                                "replication": rep,
                                "track": res.track_name,
                                "estimator_source": res.estimator_source,
                                "horizon": int(h),
                                "phi_h": float(phi_h),
                                "sample_count": int(res.smearing.sample_count_by_horizon[h]),
                            }
                        )

            total_sr = time.perf_counter() - t_sr0
            runtime_rows.append(
                {
                    "scenario": scen,
                    "replication": rep,
                    "estimation_sec": est_sec,
                    "forecasting_sec": fc_sec,
                    "total_sec": total_sr,
                    "rss_mb": rss_mb,
                    "peak_wset_mb": peak_wset_mb,
                }
            )
            print(
                f"[{scen} rep={rep}] est={est_sec:.2f}s fcast={fc_sec:.2f}s "
                f"M3_q_wape={run_rows[-1]['quarterly_wape']:.4f} M2_status={run_rows[-2]['status']} "
                f"peak_wset={peak_wset_mb:.1f}MB",
                flush=True,
            )

    elast_df = pd.DataFrame(elast_rows)
    runs_df = pd.DataFrame(run_rows)
    seg_df = pd.DataFrame(seg_err_rows)
    mkt_df = pd.DataFrame(mkt_err_rows)
    smear_df = pd.DataFrame(smear_rows)
    rt_df = pd.DataFrame(runtime_rows)

    elast_df.to_csv(out_dir / "dev_elasticity_statuses.csv", index=False)
    runs_df.to_csv(out_dir / "dev_forecast_run_summary.csv", index=False)
    seg_df.to_csv(out_dir / "dev_segment_errors.csv", index=False)
    mkt_df.to_csv(out_dir / "dev_market_errors.csv", index=False)
    smear_df.to_csv(out_dir / "dev_smearing_factors.csv", index=False)
    rt_df.to_csv(out_dir / "dev_runtime_memory_log.csv", index=False)

    # Scenario-level summary
    scen_summary_rows: List[Dict[str, Any]] = []
    for (scen, track, est_src), grp in runs_df.groupby(["scenario", "track", "estimator_source"], sort=False):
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

    scen_summary_df = pd.DataFrame(scen_summary_rows)
    scen_summary_df.to_csv(out_dir / "dev_scenario_summary.csv", index=False)

    # Also save segment-averaged & market-averaged error tables by scenario for ok estimator runs
    if not seg_df.empty:
        seg_agg = (
            seg_df.groupby(["scenario", "track", "estimator_source", "segment_id", "segment_name"], as_index=False)
            .agg(
                weekly_mae=("weekly_mae", "mean"),
                weekly_wape=("weekly_wape", "mean"),
                quarterly_mae=("quarterly_mae", "mean"),
                quarterly_rmse=("quarterly_rmse", "mean"),
                quarterly_bias=("quarterly_bias", "mean"),
                quarterly_wape=("quarterly_wape", "mean"),
            )
        )
        seg_agg.to_csv(out_dir / "dev_segment_summary.csv", index=False)
    if not mkt_df.empty:
        mkt_agg = (
            mkt_df.groupby(["scenario", "track", "estimator_source", "market_id"], as_index=False)
            .agg(
                weekly_mae=("weekly_mae", "mean"),
                weekly_wape=("weekly_wape", "mean"),
                quarterly_mae=("quarterly_mae", "mean"),
                quarterly_rmse=("quarterly_rmse", "mean"),
                quarterly_bias=("quarterly_bias", "mean"),
                quarterly_wape=("quarterly_wape", "mean"),
            )
        )
        mkt_agg.to_csv(out_dir / "dev_market_summary.csv", index=False)

    mem_end = proc.memory_info()
    manifest = {
        "config_tier": dgp_cfg.config_tier,
        "replications": n_reps,
        "scenarios": list(SCENARIOS),
        "estimators": list(ESTIMATORS),
        "total_wall_sec": time.perf_counter() - t_wall_start,
        "peak_wset_mb_max": float(rt_df["peak_wset_mb"].max()),
        "end_rss_mb": mem_end.rss / (1024.0 * 1024.0),
        "failed_forecast_runs": int((runs_df["status"] != "ok").sum()),
        "warning_runs": int((runs_df["warnings"] != "").sum()),
        "wape_definition": "sum(|pred - true_mu0|) / sum(true_mu0)",
    }
    (out_dir / "dev_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Stage 3A Dev complete in {manifest['total_wall_sec']:.2f}s | failed={manifest['failed_forecast_runs']}", flush=True)


if __name__ == "__main__":
    main()
