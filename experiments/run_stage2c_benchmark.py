"""Resumable Stage 2C Monte Carlo Elasticity Benchmark (R=50 across S1-S4)."""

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


TARGET_REPS = 50
INTERIM_CHECKPOINT_REP = 20
RUNTIME_CAP_HOURS = 4.0
EXPECTED_ROWS_PER_SCEN_REP = 18  # 6 segments x 3 estimators


def _build_row(
    config_tier: str,
    n_rep: int,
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

    err_struct = th - theta_plr_struct
    err_ape = th - theta_ape
    err_obs = th - theta_plr_obs

    return {
        "config_tier": config_tier,
        "n_rep": n_rep,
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
        "ci_stat_width": (hi - lo) if (np.isfinite(lo) and np.isfinite(hi)) else float("nan"),
        "df_clusters": est.df_clusters,
        "n_obs": est.n_obs,
        "n_clusters": est.n_clusters,
        "theta_plr_struct": theta_plr_struct,
        "theta_ape": theta_ape,
        "theta_plr_obs": theta_plr_obs,
        "bias_vs_plr_struct": err_struct,
        "abs_err_vs_plr_struct": abs(err_struct),
        "sq_err_vs_plr_struct": err_struct**2,
        "bias_vs_ape": err_ape,
        "abs_err_vs_ape": abs(err_ape),
        "sq_err_vs_ape": err_ape**2,
        "bias_vs_plr_obs": err_obs,
        "abs_err_vs_plr_obs": abs(err_obs),
        "sq_err_vs_plr_obs": err_obs**2,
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


def _compute_aggregates(df: pd.DataFrame, out_dir: Path) -> None:
    """Compute replication-level, scenario-level, segment-level, and paired metrics."""
    # 1. Replication-level aggregates (averaged over 6 dependent segments per replication)
    rep_agg = (
        df.groupby(["scenario", "replication", "estimator"], sort=False)
        .agg(
            mean_bias_plr_struct=("bias_vs_plr_struct", "mean"),
            mae_plr_struct=("abs_err_vs_plr_struct", "mean"),
            mse_plr_struct=("sq_err_vs_plr_struct", "mean"),
            mean_bias_ape=("bias_vs_ape", "mean"),
            mae_ape=("abs_err_vs_ape", "mean"),
            mse_ape=("sq_err_vs_ape", "mean"),
            mean_bias_plr_obs=("bias_vs_plr_obs", "mean"),
            mae_plr_obs=("abs_err_vs_plr_obs", "mean"),
            mse_plr_obs=("sq_err_vs_plr_obs", "mean"),
            cov_plr_struct=("covered_plr_struct", "mean"),
            cov_ape=("covered_ape", "mean"),
            cov_plr_obs=("covered_plr_obs", "mean"),
            mean_se_cr=("se_cr", "mean"),
            mean_ci_width=("ci_stat_width", "mean"),
            failure_rate=("status", lambda s: float((s != "ok").mean())),
            econ_sign_violation_rate=("econ_sign_violation", "mean"),
            empty_econ_intersection_rate=("empty_econ_intersection", "mean"),
            mean_resid_treat_var=("resid_treat_var", "mean"),
            mean_nuisance_r2_y=("nuisance_r2_y", "mean"),
            mean_nuisance_r2_d=("nuisance_r2_d", "mean"),
            total_elapsed_sec=("elapsed_sec", "sum"),
        )
        .reset_index()
    )
    rep_agg["rmse_plr_struct"] = np.sqrt(rep_agg["mse_plr_struct"])
    rep_agg["rmse_ape"] = np.sqrt(rep_agg["mse_ape"])
    rep_agg["rmse_plr_obs"] = np.sqrt(rep_agg["mse_plr_obs"])
    rep_agg.to_csv(out_dir / "replication_aggregates.csv", index=False)

    # 2. Scenario-level summary using independent replication-level units (N = R)
    scen_rows: List[Dict[str, Any]] = []
    for (scen, est_name), grp in rep_agg.groupby(["scenario", "estimator"], sort=False):
        r_count = len(grp)
        sq_rt = np.sqrt(r_count)
        rmse_struct = float(np.sqrt(grp["mse_plr_struct"].mean()))
        rmse_ape = float(np.sqrt(grp["mse_ape"].mean()))
        rmse_obs = float(np.sqrt(grp["mse_plr_obs"].mean()))
        scen_rows.append(
            {
                "scenario": scen,
                "estimator": est_name,
                "n_replications": r_count,
                "mean_bias_plr_struct": float(grp["mean_bias_plr_struct"].mean()),
                "mcse_bias_plr_struct": float(grp["mean_bias_plr_struct"].std(ddof=1) / sq_rt),
                "mae_plr_struct": float(grp["mae_plr_struct"].mean()),
                "mcse_mae_plr_struct": float(grp["mae_plr_struct"].std(ddof=1) / sq_rt),
                "rmse_plr_struct": rmse_struct,
                "mcse_rep_rmse_plr_struct": float(grp["rmse_plr_struct"].std(ddof=1) / sq_rt),
                "mean_bias_ape": float(grp["mean_bias_ape"].mean()),
                "mae_ape": float(grp["mae_ape"].mean()),
                "rmse_ape": rmse_ape,
                "mean_bias_plr_obs": float(grp["mean_bias_plr_obs"].mean()),
                "mcse_bias_plr_obs": float(grp["mean_bias_plr_obs"].std(ddof=1) / sq_rt),
                "mae_plr_obs": float(grp["mae_plr_obs"].mean()),
                "mcse_mae_plr_obs": float(grp["mae_plr_obs"].std(ddof=1) / sq_rt),
                "rmse_plr_obs": rmse_obs,
                "cov_plr_struct": float(grp["cov_plr_struct"].mean()),
                "mcse_cov_plr_struct": float(grp["cov_plr_struct"].std(ddof=1) / sq_rt),
                "cov_ape": float(grp["cov_ape"].mean()),
                "mcse_cov_ape": float(grp["cov_ape"].std(ddof=1) / sq_rt),
                "cov_plr_obs": float(grp["cov_plr_obs"].mean()),
                "mcse_cov_plr_obs": float(grp["cov_plr_obs"].std(ddof=1) / sq_rt),
                "mean_se_cr": float(grp["mean_se_cr"].mean()),
                "mean_ci_width": float(grp["mean_ci_width"].mean()),
                "mcse_ci_width": float(grp["mean_ci_width"].std(ddof=1) / sq_rt),
                "failure_rate": float(grp["failure_rate"].mean()),
                "econ_sign_violation_rate": float(grp["econ_sign_violation_rate"].mean()),
                "empty_econ_intersection_rate": float(grp["empty_econ_intersection_rate"].mean()),
                "mean_resid_treat_var": float(grp["mean_resid_treat_var"].mean()),
                "mean_nuisance_r2_y": float(grp["mean_nuisance_r2_y"].mean()),
                "mean_nuisance_r2_d": float(grp["mean_nuisance_r2_d"].mean()),
                "mean_elapsed_sec_per_rep": float(grp["total_elapsed_sec"].mean()),
            }
        )
    pd.DataFrame(scen_rows).to_csv(out_dir / "scenario_summary.csv", index=False)

    # 3. Segment-level summary (across R independent replications per fixed segment)
    seg_rows: List[Dict[str, Any]] = []
    for (scen, seg_id, seg_name, est_name), grp in df.groupby(
        ["scenario", "segment_id", "segment_name", "estimator"], sort=False
    ):
        r_count = len(grp)
        sq_rt = np.sqrt(r_count)
        p_cov = float(grp["covered_plr_struct"].mean())
        p_cov_obs = float(grp["covered_plr_obs"].mean())
        seg_rows.append(
            {
                "scenario": scen,
                "segment_id": int(seg_id),
                "segment_name": seg_name,
                "estimator": est_name,
                "n_replications": r_count,
                "mean_theta_hat": float(grp["theta_hat"].mean()),
                "emp_sd_theta_hat": float(grp["theta_hat"].std(ddof=1)),
                "mean_se_cr": float(grp["se_cr"].mean()),
                "mean_bias_plr_struct": float(grp["bias_vs_plr_struct"].mean()),
                "mcse_bias_plr_struct": float(grp["bias_vs_plr_struct"].std(ddof=1) / sq_rt),
                "mae_plr_struct": float(grp["abs_err_vs_plr_struct"].mean()),
                "mcse_mae_plr_struct": float(grp["abs_err_vs_plr_struct"].std(ddof=1) / sq_rt),
                "rmse_plr_struct": float(np.sqrt(grp["sq_err_vs_plr_struct"].mean())),
                "mean_bias_plr_obs": float(grp["bias_vs_plr_obs"].mean()),
                "mae_plr_obs": float(grp["abs_err_vs_plr_obs"].mean()),
                "cov_plr_struct": p_cov,
                "mcse_cov_plr_struct": float(np.sqrt(p_cov * (1.0 - p_cov) / r_count)),
                "cov_plr_obs": p_cov_obs,
                "mcse_cov_plr_obs": float(np.sqrt(p_cov_obs * (1.0 - p_cov_obs) / r_count)),
                "mean_ci_width": float(grp["ci_stat_width"].mean()),
                "econ_sign_violation_rate": float(grp["econ_sign_violation"].mean()),
            }
        )
    pd.DataFrame(seg_rows).to_csv(out_dir / "segment_summary.csv", index=False)

    # 4. Paired estimator differences at replication level (M3 vs M2, M3 vs M1)
    paired_rows: List[Dict[str, Any]] = []
    piv_mae = rep_agg.pivot(index=["scenario", "replication"], columns="estimator", values="mae_plr_struct")
    piv_mse = rep_agg.pivot(index=["scenario", "replication"], columns="estimator", values="mse_plr_struct")
    piv_cov = rep_agg.pivot(index=["scenario", "replication"], columns="estimator", values="cov_plr_struct")
    for scen in ["S1", "S2", "S3", "S4"]:
        for other in ["M2_Adjusted_OLS", "M1_Naive_OLS"]:
            d_mae = (piv_mae.loc[scen, "M3_DoubleML_PLR"] - piv_mae.loc[scen, other]).to_numpy()
            d_rmse = (
                np.sqrt(piv_mse.loc[scen, "M3_DoubleML_PLR"]) - np.sqrt(piv_mse.loc[scen, other])
            ).to_numpy()
            d_cov = (piv_cov.loc[scen, "M3_DoubleML_PLR"] - piv_cov.loc[scen, other]).to_numpy()
            r_cnt = len(d_mae)
            paired_rows.append(
                {
                    "scenario": scen,
                    "comparison": f"M3_DoubleML_PLR - {other}",
                    "n_replications": r_cnt,
                    "mean_diff_mae_struct": float(d_mae.mean()),
                    "mcse_diff_mae_struct": float(d_mae.std(ddof=1) / np.sqrt(r_cnt)),
                    "m3_lower_mae_share": float((d_mae < 0.0).mean()),
                    "mean_diff_rep_rmse_struct": float(d_rmse.mean()),
                    "mcse_diff_rep_rmse_struct": float(d_rmse.std(ddof=1) / np.sqrt(r_cnt)),
                    "mean_diff_cov_struct": float(d_cov.mean()),
                    "mcse_diff_cov_struct": float(d_cov.std(ddof=1) / np.sqrt(r_cnt)),
                }
            )
    pd.DataFrame(paired_rows).to_csv(out_dir / "paired_comparisons.csv", index=False)


def run_benchmark() -> None:
    # Registered fallback configuration per Part B stopping-rule check:
    # Main (n_rep=1) measured 49.19s DML (> 45s threshold) -> Fallback-Mid (n_rep=1)
    dgp_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")
    est_cfg_base = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    est_cfg = est_cfg_base.model_copy(
        update={"cross_fitting": est_cfg_base.cross_fitting.model_copy(update={"n_rep": 1})}
    )

    out_dir = REPO_ROOT / "results" / "stage2c"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save exact configuration snapshot
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(
            {
                "selected_config": "fallback_mid_nrep1",
                "reason": "Main (n_rep=1) measured 49.19s DML (> 45s registered threshold) on S3 rep=0; engaged Fallback-Mid (n_rep=1, T_hist=104) per research_protocol.md §3.2.",
                "target_replications": TARGET_REPS,
                "dgp": dgp_cfg.model_dump(),
                "estimators": est_cfg.model_dump(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    proc = psutil.Process()
    catalog = build_catalog_and_markets(dgp_cfg)
    scenarios: List[ScenarioId] = ["S1", "S2", "S3", "S4"]

    t_bench_start = time.perf_counter()
    runtime_log: List[Dict[str, Any]] = []
    interim_logged = False

    # Execute replication-by-replication across all 4 scenarios so R=20 forms a complete interim checkpoint
    for rep in range(TARGET_REPS):
        for scen_idx, scen in enumerate(scenarios):
            ckpt_path = ckpt_dir / f"{scen}_rep{rep:03d}.csv"
            if ckpt_path.exists():
                existing = pd.read_csv(ckpt_path)
                if len(existing) == EXPECTED_ROWS_PER_SCEN_REP:
                    runtime_log.append(
                        {
                            "scenario": scen,
                            "replication": rep,
                            "resumed": True,
                            "scen_rep_elapsed_sec": float(existing["elapsed_sec"].sum()),
                            "rss_mb": float(existing["rss_mb"].max()),
                            "peak_wset_mb": float(existing["peak_wset_mb"].max()),
                        }
                    )
                    continue

            t_sr_start = time.perf_counter()
            bundle = simulate_replication(dgp_cfg, scen, rep, catalog=catalog)
            estimands_df = bundle.ground_truth.segment_estimands

            sr_rows: List[Dict[str, Any]] = []
            for seg in dgp_cfg.segments:
                frame = prepare_segment_estimation_frame(
                    bundle.historical,
                    segment_id=seg.segment_id,
                    estimation_window=est_cfg.estimation_window,
                )
                est_row = estimands_df.loc[estimands_df["segment_id"] == seg.segment_id].iloc[0]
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
                    sr_rows.append(
                        _build_row(
                            config_tier=dgp_cfg.config_tier,
                            n_rep=est_cfg.cross_fitting.n_rep,
                            scenario=scen,
                            replication=rep,
                            seg_name=seg.name,
                            est=est,
                            estimand_row=est_row,
                            rss_mb=rss_mb,
                            peak_wset_mb=peak_wset_mb,
                        )
                    )

            sr_df = pd.DataFrame(sr_rows)
            tmp_path = ckpt_path.with_suffix(".tmp")
            sr_df.to_csv(tmp_path, index=False)
            tmp_path.replace(ckpt_path)

            sr_elapsed = time.perf_counter() - t_sr_start
            mem_end = proc.memory_info()
            runtime_log.append(
                {
                    "scenario": scen,
                    "replication": rep,
                    "resumed": False,
                    "scen_rep_elapsed_sec": sr_elapsed,
                    "rss_mb": mem_end.rss / (1024**2),
                    "peak_wset_mb": getattr(mem_end, "peak_wset", mem_end.rss) / (1024**2),
                }
            )
            print(
                f"[rep={rep:02d}/{TARGET_REPS-1} {scen}] {sr_elapsed:.2f}s | "
                f"peak_wset={runtime_log[-1]['peak_wset_mb']:.1f} MB",
                flush=True,
            )

        # Interim R=20 computational checkpoint
        if (rep + 1) == INTERIM_CHECKPOINT_REP and not interim_logged:
            elapsed_h = (time.perf_counter() - t_bench_start) / 3600.0
            proj_r50_h = elapsed_h * (TARGET_REPS / INTERIM_CHECKPOINT_REP)
            interim_info = {
                "completed_replications": INTERIM_CHECKPOINT_REP,
                "elapsed_hours": elapsed_h,
                "projected_r50_hours": proj_r50_h,
                "runtime_cap_hours": RUNTIME_CAP_HOURS,
                "continue_to_r50": bool(proj_r50_h <= RUNTIME_CAP_HOURS),
            }
            (out_dir / "interim_r20_checkpoint.json").write_text(
                json.dumps(interim_info, indent=2), encoding="utf-8"
            )
            print(
                f"\n=== INTERIM R=20 CHECKPOINT === elapsed={elapsed_h:.3f}h, "
                f"projected_R50={proj_r50_h:.3f}h (cap={RUNTIME_CAP_HOURS}h) -> "
                f"continue={interim_info['continue_to_r50']}\n",
                flush=True,
            )
            interim_logged = True
            if proj_r50_h > RUNTIME_CAP_HOURS:
                print("Stopping at R=20 due to registered 4.0h runtime cap.", flush=True)
                break

    # Assemble complete results from checkpoints
    frames = []
    for rep in range(TARGET_REPS):
        for scen in scenarios:
            p = ckpt_dir / f"{scen}_rep{rep:03d}.csv"
            if p.exists():
                frames.append(pd.read_csv(p))
    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_csv(out_dir / "fallback_mid_results.csv", index=False)

    # Preserve split manifests, runtime/memory log, failure/warning log
    manifests = full_df.loc[
        full_df["estimator"] == "M3_DoubleML_PLR",
        ["scenario", "replication", "segment_id", "split_manifest_hash"],
    ]
    manifests.to_csv(out_dir / "split_manifests.csv", index=False)

    pd.DataFrame(runtime_log).to_csv(out_dir / "runtime_memory_log.csv", index=False)

    failures = full_df.loc[
        (full_df["status"] != "ok")
        | (full_df["econ_sign_violation"])
        | (full_df["empty_econ_intersection"])
        | (full_df["econ_clipped_point"]),
        [
            "scenario",
            "replication",
            "segment_id",
            "segment_name",
            "estimator",
            "status",
            "theta_hat",
            "ci_stat_low",
            "ci_stat_high",
            "resid_treat_var",
            "econ_sign_violation",
            "empty_econ_intersection",
            "econ_clipped_point",
            "error_message",
        ],
    ]
    failures.to_csv(out_dir / "failure_warning_log.csv", index=False)

    _compute_aggregates(full_df, out_dir)
    total_wall = time.perf_counter() - t_bench_start
    print(f"\nStage 2C Complete: {len(full_df)} rows saved in {total_wall/60:.2f} min ({total_wall/3600:.3f} h).")


if __name__ == "__main__":
    run_benchmark()
