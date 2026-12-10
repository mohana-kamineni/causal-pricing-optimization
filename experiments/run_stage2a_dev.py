"""Sequential Stage 2A Dev benchmark runner (S1-S4 x R=3 x 6 segments x M1-M3)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Enforce single-threaded BLAS/OpenMP to avoid 16-core thread contention on small folds
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import psutil

from causal_pricing.config import ScenarioId, load_dgp_config, load_estimators_config
from causal_pricing.dgp import build_catalog_and_markets, simulate_replication
from causal_pricing.estimation import (
    SegmentEstimate,
    fit_adjusted_ols,
    fit_doubleml_plr,
    fit_naive_ols,
    generate_repeated_market_splits,
    prepare_segment_estimation_frame,
)


def _evaluate_estimate_row(
    scenario: str,
    replication: int,
    seg_name: str,
    est: SegmentEstimate,
    estimand_row: pd.Series,
    rss_mb: float,
    peak_wset_mb: float,
) -> Dict[str, Any]:
    theta_plr_struct = float(estimand_row["theta_plr_struct_hist"])
    theta_ape = float(estimand_row["theta_ape_hist"])
    theta_plr_obs = float(estimand_row["theta_plr_obs_hist"])

    th = est.theta_hat
    lo = est.ci_stat_low
    hi = est.ci_stat_high

    return {
        "scenario": scenario,
        "replication": replication,
        "segment_id": est.segment_id,
        "segment_name": seg_name,
        "estimator": est.estimator_name,
        "status": est.status,
        "theta_hat": th,
        "se_cr": est.se_cr,
        "ci_stat_low": lo,
        "ci_stat_high": hi,
        "df_clusters": est.df_clusters,
        "n_obs": est.n_obs,
        "n_clusters": est.n_clusters,
        "theta_plr_struct": theta_plr_struct,
        "theta_ape": theta_ape,
        "theta_plr_obs": theta_plr_obs,
        "bias_vs_plr_struct": th - theta_plr_struct,
        "abs_err_vs_plr_struct": abs(th - theta_plr_struct),
        "bias_vs_ape": th - theta_ape,
        "abs_err_vs_ape": abs(th - theta_ape),
        "bias_vs_plr_obs": th - theta_plr_obs,
        "abs_err_vs_plr_obs": abs(th - theta_plr_obs),
        "covered_plr_struct": int(lo <= theta_plr_struct <= hi) if np.isfinite(lo) else 0,
        "covered_ape": int(lo <= theta_ape <= hi) if np.isfinite(lo) else 0,
        "covered_plr_obs": int(lo <= theta_plr_obs <= hi) if np.isfinite(lo) else 0,
        "resid_treat_var": est.resid_treat_var,
        "nuisance_r2_y": est.nuisance_r2_y,
        "nuisance_r2_d": est.nuisance_r2_d,
        "doubleml_native_se": est.doubleml_native_se,
        "econ_point": est.econ_point,
        "econ_ci_low": est.econ_ci_low,
        "econ_ci_high": est.econ_ci_high,
        "empty_econ_intersection": est.empty_econ_intersection,
        "econ_sign_violation": est.econ_sign_violation,
        "econ_clipped_point": est.econ_clipped_point,
        "split_manifest_hash": est.split_manifest_hash,
        "elapsed_sec": est.elapsed_sec,
        "rss_mb": rss_mb,
        "peak_wset_mb": peak_wset_mb,
        "error_message": est.error_message,
    }


def run_dev_benchmark() -> None:
    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")

    if dgp_cfg.config_tier != "dev":
        raise RuntimeError("Stage 2A benchmark must run strictly on dgp_dev.yaml")

    proc = psutil.Process()
    t_total_start = time.perf_counter()

    catalog = build_catalog_and_markets(dgp_cfg)
    scenarios: List[ScenarioId] = ["S1", "S2", "S3", "S4"]
    rows: List[Dict[str, Any]] = []
    rep_timings: List[Dict[str, Any]] = []

    for scen_idx, scen in enumerate(scenarios):
        for rep in range(dgp_cfg.panel.replications):
            t_rep_start = time.perf_counter()
            bundle = simulate_replication(dgp_cfg, scen, rep, catalog=catalog)
            estimands_df = bundle.ground_truth.segment_estimands

            for seg in dgp_cfg.segments:
                frame = prepare_segment_estimation_frame(
                    bundle.historical,
                    segment_id=seg.segment_id,
                    estimation_window=est_cfg.estimation_window,
                )
                est_row = estimands_df.loc[estimands_df["segment_id"] == seg.segment_id].iloc[0]

                # Deterministic per-(scenario, replication, segment) DML seed
                dml_seed = int(
                    dgp_cfg.root_seed
                    + est_cfg.seed_offset
                    + scen_idx * 1000
                    + rep * 100
                    + seg.segment_id
                )
                splits = generate_repeated_market_splits(
                    clusters=frame.clusters,
                    n_folds=est_cfg.cross_fitting.n_folds,
                    n_rep=est_cfg.cross_fitting.n_rep,
                    seed=dml_seed,
                )

                est_m1 = fit_naive_ols(frame, est_cfg)
                est_m2 = fit_adjusted_ols(frame, est_cfg)
                est_m3, _, _, _ = fit_doubleml_plr(frame, est_cfg, seed=dml_seed, splits=splits)

                mem = proc.memory_info()
                rss_mb = mem.rss / (1024**2)
                peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024**2)

                for est in (est_m1, est_m2, est_m3):
                    rows.append(
                        _evaluate_estimate_row(
                            scenario=scen,
                            replication=rep,
                            seg_name=seg.name,
                            est=est,
                            estimand_row=est_row,
                            rss_mb=rss_mb,
                            peak_wset_mb=peak_wset_mb,
                        )
                    )

            rep_timings.append(
                {
                    "scenario": scen,
                    "replication": rep,
                    "rep_elapsed_sec": time.perf_counter() - t_rep_start,
                }
            )
            print(
                f"Completed {scen} rep={rep} in {rep_timings[-1]['rep_elapsed_sec']:.2f}s",
                flush=True,
            )

    total_elapsed = time.perf_counter() - t_total_start
    results_df = pd.DataFrame(rows)

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_path = reports_dir / "stage2a_dev_results.csv"
    results_df.to_csv(results_path, index=False)

    summary = {
        "config_tier": dgp_cfg.config_tier,
        "total_rows": int(len(results_df)),
        "total_elapsed_sec": float(total_elapsed),
        "peak_wset_mb": float(results_df["peak_wset_mb"].max()),
        "failed_count": int((results_df["status"] != "ok").sum()),
        "rep_timings": rep_timings,
        "by_scenario_estimator": [],
    }

    for (scen, est_name), grp in results_df.groupby(["scenario", "estimator"], sort=False):
        # Replication-level averaging across the 6 dependent segments
        rep_grp = grp.groupby("replication").mean(numeric_only=True)
        summary["by_scenario_estimator"].append(
            {
                "scenario": scen,
                "estimator": est_name,
                "mean_bias_vs_plr_struct": float(rep_grp["bias_vs_plr_struct"].mean()),
                "mean_abs_err_vs_plr_struct": float(rep_grp["abs_err_vs_plr_struct"].mean()),
                "mean_bias_vs_ape": float(rep_grp["bias_vs_ape"].mean()),
                "mean_abs_err_vs_ape": float(rep_grp["abs_err_vs_ape"].mean()),
                "mean_bias_vs_plr_obs": float(rep_grp["bias_vs_plr_obs"].mean()),
                "mean_abs_err_vs_plr_obs": float(rep_grp["abs_err_vs_plr_obs"].mean()),
                "mean_se_cr": float(rep_grp["se_cr"].mean()),
                "mean_covered_plr_struct": float(rep_grp["covered_plr_struct"].mean()),
                "mean_covered_plr_obs": float(rep_grp["covered_plr_obs"].mean()),
                "mean_resid_treat_var": float(rep_grp["resid_treat_var"].mean()),
                "mean_elapsed_sec_per_seg": float(grp["elapsed_sec"].mean()),
            }
        )

    summary_path = reports_dir / "stage2a_dev_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nSaved {results_path} ({len(results_df)} rows) and {summary_path}")
    print(f"Total Dev Benchmark Elapsed: {total_elapsed:.2f}s, Peak WSet: {summary['peak_wset_mb']:.2f} MB")


if __name__ == "__main__":
    run_dev_benchmark()
