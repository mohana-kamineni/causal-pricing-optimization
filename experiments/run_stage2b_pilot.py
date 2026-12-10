"""Stage 2B Main Configuration Pilot: S3, replication=0, all 6 segments, M1-M3."""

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

from causal_pricing.config import load_dgp_config, load_estimators_config
from causal_pricing.dgp import build_catalog_and_markets, simulate_replication
from causal_pricing.estimation import (
    SegmentEstimate,
    fit_adjusted_ols,
    fit_doubleml_plr,
    fit_naive_ols,
    generate_repeated_market_splits,
    prepare_segment_estimation_frame,
)


def run_main_pilot() -> None:
    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_main.yaml")
    est_cfg = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")

    if dgp_cfg.config_tier != "main":
        raise RuntimeError("Stage 2B pilot must run strictly on dgp_main.yaml")

    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024**2)

    t_pilot_start = time.perf_counter()
    t_dgp_start = time.perf_counter()
    catalog = build_catalog_and_markets(dgp_cfg)
    bundle = simulate_replication(dgp_cfg, "S3", 0, catalog=catalog)
    dgp_elapsed_sec = time.perf_counter() - t_dgp_start

    estimands_df = bundle.ground_truth.segment_estimands
    scen_idx = 2  # S1=0, S2=1, S3=2, S4=3
    rep = 0

    rows: List[Dict[str, Any]] = []
    n_nuisance_fits_per_seg = 2 * est_cfg.cross_fitting.n_folds * est_cfg.cross_fitting.n_rep

    for seg in dgp_cfg.segments:
        frame = prepare_segment_estimation_frame(
            bundle.historical,
            segment_id=seg.segment_id,
            estimation_window=est_cfg.estimation_window,
        )
        est_row = estimands_df.loc[estimands_df["segment_id"] == seg.segment_id].iloc[0]
        dml_seed = int(
            dgp_cfg.root_seed + est_cfg.seed_offset + scen_idx * 1000 + rep * 100 + seg.segment_id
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

        theta_plr_struct = float(est_row["theta_plr_struct_hist"])
        theta_ape = float(est_row["theta_ape_hist"])
        theta_plr_obs = float(est_row["theta_plr_obs_hist"])

        for est in (est_m1, est_m2, est_m3):
            th = est.theta_hat
            lo = est.ci_stat_low
            hi = est.ci_stat_high
            rows.append(
                {
                    "scenario": "S3",
                    "replication": rep,
                    "segment_id": est.segment_id,
                    "segment_name": seg.name,
                    "estimator": est.estimator_name,
                    "status": est.status,
                    "n_obs_seg": est.n_obs,
                    "n_markets": est.n_clusters,
                    "df_clusters": est.df_clusters,
                    "n_nuisance_fits": n_nuisance_fits_per_seg if est.estimator_name == "M3_DoubleML_PLR" else 0,
                    "theta_hat": th,
                    "se_cr": est.se_cr,
                    "ci_stat_low": lo,
                    "ci_stat_high": hi,
                    "theta_plr_struct": theta_plr_struct,
                    "theta_ape": theta_ape,
                    "theta_plr_obs": theta_plr_obs,
                    "bias_vs_plr_struct": th - theta_plr_struct,
                    "abs_err_vs_plr_struct": abs(th - theta_plr_struct),
                    "bias_vs_ape": th - theta_ape,
                    "abs_err_vs_ape": abs(th - theta_ape),
                    "bias_vs_plr_obs": th - theta_plr_obs,
                    "covered_plr_struct": int(lo <= theta_plr_struct <= hi) if np.isfinite(lo) else 0,
                    "covered_ape": int(lo <= theta_ape <= hi) if np.isfinite(lo) else 0,
                    "resid_treat_var": est.resid_treat_var,
                    "nuisance_r2_y": est.nuisance_r2_y,
                    "nuisance_r2_d": est.nuisance_r2_d,
                    "doubleml_native_se": est.doubleml_native_se,
                    "econ_point": est.econ_point,
                    "econ_ci_low": est.econ_ci_low,
                    "econ_ci_high": est.econ_ci_high,
                    "empty_econ_intersection": est.empty_econ_intersection,
                    "econ_sign_violation": est.econ_sign_violation,
                    "split_manifest_hash": est.split_manifest_hash,
                    "elapsed_sec": est.elapsed_sec,
                    "rss_mb": rss_mb,
                    "peak_wset_mb": peak_wset_mb,
                    "error_message": est.error_message,
                }
            )
        print(
            f"Segment {seg.segment_id} ({seg.name}): M1={est_m1.elapsed_sec:.4f}s, "
            f"M2={est_m2.elapsed_sec:.4f}s, M3={est_m3.elapsed_sec:.2f}s (theta={est_m3.theta_hat:.4f})",
            flush=True,
        )

    total_pilot_sec = time.perf_counter() - t_pilot_start
    results_df = pd.DataFrame(rows)

    out_dir = REPO_ROOT / "results" / "stage2b_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "main_s3_rep0_results.csv"
    results_df.to_csv(results_path, index=False)

    est_totals = results_df.groupby("estimator")["elapsed_sec"].sum().to_dict()
    mem_final = proc.memory_info()
    peak_wset_final = float(max(results_df["peak_wset_mb"].max(), getattr(mem_final, "peak_wset", mem_final.rss) / (1024**2)))

    summary = {
        "config_tier": dgp_cfg.config_tier,
        "scenario": "S3",
        "replication": rep,
        "total_panel_rows_with_future": int(len(bundle.historical.df) + len(bundle.future_planning.df)),
        "historical_estimation_rows": int(len(bundle.historical.df)),
        "future_planning_rows": int(len(bundle.future_planning.df)),
        "n_markets": int(dgp_cfg.panel.n_markets),
        "n_obs_per_segment": int(len(bundle.historical.df) // dgp_cfg.panel.n_segments),
        "n_folds": int(est_cfg.cross_fitting.n_folds),
        "n_rep": int(est_cfg.cross_fitting.n_rep),
        "n_nuisance_fits_per_segment_m3": int(n_nuisance_fits_per_seg),
        "total_nuisance_fits_m3": int(n_nuisance_fits_per_seg * dgp_cfg.panel.n_segments),
        "dgp_elapsed_sec": float(dgp_elapsed_sec),
        "estimator_elapsed_by_type_sec": {k: float(v) for k, v in est_totals.items()},
        "total_scenario_rep_elapsed_sec": float(total_pilot_sec),
        "rss_start_mb": float(rss_start_mb),
        "peak_wset_mb": peak_wset_final,
        "failed_count": int((results_df["status"] != "ok").sum()),
        "by_estimator": results_df.groupby("estimator", sort=False)[
            [
                "theta_hat",
                "se_cr",
                "bias_vs_plr_struct",
                "abs_err_vs_plr_struct",
                "bias_vs_ape",
                "covered_plr_struct",
                "resid_treat_var",
                "nuisance_r2_y",
                "nuisance_r2_d",
                "doubleml_native_se",
                "elapsed_sec",
            ]
        ]
        .mean()
        .round(6)
        .to_dict(orient="index"),
    }

    summary_path = out_dir / "main_s3_rep0_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPilot complete in {total_pilot_sec:.2f}s | Peak WSet: {peak_wset_final:.2f} MB")
    print(f"Saved {results_path} and {summary_path}")


if __name__ == "__main__":
    run_main_pilot()
