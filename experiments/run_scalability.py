"""Stage 6 Computational Scalability & Solver Performance Benchmark (Scale-XS to Scale-L).

Executes the registered research_protocol.md Section 6 grid sequentially under
controlled threading, verifying every available incumbent against unscaled constraints
without modifying Stage 5B benchmarks or extrapolating censored time limits.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import psutil
import scipy
import yaml

from causal_pricing.config import (
    FormulationId,
    load_dgp_config,
    load_estimators_config,
    load_optimization_config,
    load_scalability_config,
)
from causal_pricing.optimisation.coefficients import compute_discount_coefficient_grid
from causal_pricing.optimisation.contracts import (
    extract_policy_elasticities,
    validate_optimisation_inputs,
)
from causal_pricing.optimisation.milp_builder import build_milp_from_components
from causal_pricing.optimisation.scalability import (
    build_scalability_instance,
    derive_scalability_instance_seed,
)
from causal_pricing.optimisation.solver import solve_milp
from causal_pricing.optimisation.verifier import verify_decoded_allocation

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "stage6"
CKPT_DIR = OUT_DIR / "checkpoints"
WALL_CAP_SEC = 4.0 * 3600.0


def _collect_environment_metadata() -> Dict[str, Any]:
    vmem = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "total_ram_gb": float(vmem.total / (1024.0**3)),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "psutil_version": psutil.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def _build_planned_matrix(scal_cfg) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for t_idx, t_cfg in enumerate(scal_cfg.tiers):
        for iid in range(t_cfg.instances):
            seed = derive_scalability_instance_seed(
                scal_cfg.root_seed, scal_cfg.seed_offset, t_idx, iid
            )
            for form in scal_cfg.formulations:
                for tl in t_cfg.time_limits:
                    for gap in t_cfg.mip_rel_gaps:
                        rows.append(
                            {
                                "tier_index": t_idx,
                                "scale_tier": t_cfg.scale_tier,
                                "instance_id": iid,
                                "instance_seed": seed,
                                "formulation": form,
                                "policy_mode": scal_cfg.policy_mode,
                                "regime": scal_cfg.regime,
                                "n_products": t_cfg.n_products,
                                "n_markets": t_cfg.n_markets,
                                "n_tiers": t_cfg.n_tiers,
                                "expected_vars": t_cfg.expected_vars,
                                "expected_trim_pairs": t_cfg.expected_trim_pairs,
                                "expected_coupling_rows": t_cfg.expected_coupling_rows,
                                "time_limit_sec": float(tl),
                                "mip_rel_gap_target": float(gap),
                            }
                        )
    return pd.DataFrame(rows)


def _ckpt_path(tier: str, iid: int, form: str, tl: float, gap: float) -> Path:
    tl_str = f"{tl:g}".replace(".", "p")
    gap_str = f"{gap:.0e}".replace("-", "m").replace("+", "p")
    return CKPT_DIR / f"{tier}_inst{iid}_{form}_tl{tl_str}_gap{gap_str}.json"


def _run_single_cell(
    *,
    plan_row: pd.Series,
    pkg,
    opt_cfg,
    econ_bounds,
    proc: psutil.Process,
) -> Dict[str, Any]:
    tier = str(plan_row["scale_tier"])
    iid = int(plan_row["instance_id"])
    form: FormulationId = str(plan_row["formulation"])  # type: ignore[assignment]
    tl = float(plan_row["time_limit_sec"])
    gap = float(plan_row["mip_rel_gap_target"])
    ckpt = _ckpt_path(tier, iid, form, tl, gap)

    if ckpt.exists():
        data = json.loads(ckpt.read_text(encoding="utf-8"))
        if data.get("done"):
            return data

    gc.collect()
    mem_before = proc.memory_info()
    rss_before_mb = float(mem_before.rss / (1024.0 * 1024.0))
    peak_before_mb = float(getattr(mem_before, "peak_wset", mem_before.rss) / (1024.0 * 1024.0))

    t_wall0 = time.perf_counter()
    coeff_sec = float("nan")
    build_sec = float("nan")
    solve_sec = float("nan")
    ver_sec = float("nan")

    built = None
    solve_res = None
    failure_mode = "none"
    error_message = ""

    n_eq = pkg.n_products * pkg.n_markets
    n_ineq = -1
    n_constraints = -1
    nnz = -1
    density = float("nan")

    try:
        t_c0 = time.perf_counter()
        validate_optimisation_inputs(pkg.policy_inputs, opt_cfg)
        elasticities = extract_policy_elasticities(pkg.policy_inputs, pkg.policy_inputs.track_name and str(plan_row["policy_mode"]), opt_cfg, econ_bounds)
        coeffs = compute_discount_coefficient_grid(pkg.policy_inputs, elasticities, pkg.limits, opt_cfg)
        coeff_sec = time.perf_counter() - t_c0

        t_b0 = time.perf_counter()
        built = build_milp_from_components(pkg.policy_inputs, coeffs, elasticities, pkg.limits, form, opt_cfg)
        build_sec = time.perf_counter() - t_b0

        mem_after_build = proc.memory_info()
        rss_after_build_mb = float(mem_after_build.rss / (1024.0 * 1024.0))
        n_eq = int(np.sum(built.lb == built.ub))
        n_constraints = int(built.n_constraints)
        n_ineq = int(n_constraints - n_eq)
        nnz = int(built.nnz)
        density = float(nnz / (n_constraints * built.n_vars))

        solve_res = solve_milp(
            built,
            opt_cfg,
            time_limit=tl,
            mip_rel_gap=gap,
            presolve=True,
        )
        solve_sec = float(solve_res.runtime_sec)
        mem_after_solve = proc.memory_info()
        rss_after_solve_mb = float(mem_after_solve.rss / (1024.0 * 1024.0))
        peak_wset_mb = float(getattr(mem_after_solve, "peak_wset", mem_after_solve.rss) / (1024.0 * 1024.0))

        t_v0 = time.perf_counter()
        ver = verify_decoded_allocation(
            solve_res, pkg.policy_inputs, pkg.limits, elasticities, opt_cfg, built=built
        )
        ver_sec = time.perf_counter() - t_v0

        status_label = solve_res.status_label
        censored = bool(solve_res.status == 1)
        inc_avail = bool(solve_res.incumbent_available)
        is_opt = bool(solve_res.is_proven_optimal)
        primal_eur = float(solve_res.unscaled_profit_eur)
        dual_eur = float(solve_res.dual_bound_eur)
        achieved_gap = float(solve_res.mip_rel_gap)
        node_count = solve_res.node_count
        verified_feas = bool(ver.is_feasible)
        max_viol_eur = float(ver.max_abs_violation_eur)
        max_viol_units = float(ver.max_abs_violation_units)
        max_rel_viol = float(ver.max_rel_violation)
        obj_diff_eur = float(ver.objective_diff_eur)
        violated_str = "|".join(ver.violated_constraints)
        solver_status = int(solve_res.status)

    except MemoryError as exc:
        failure_mode = "memory_failure"
        error_message = str(exc)
        mem_now = proc.memory_info()
        rss_after_build_mb = float(mem_now.rss / (1024.0 * 1024.0))
        rss_after_solve_mb = rss_after_build_mb
        peak_wset_mb = float(getattr(mem_now, "peak_wset", mem_now.rss) / (1024.0 * 1024.0))
        status_label = "memory_failure"
        censored = False
        inc_avail = False
        is_opt = False
        primal_eur = float("nan")
        dual_eur = float("nan")
        achieved_gap = float("nan")
        node_count = None
        verified_feas = False
        max_viol_eur = float("nan")
        max_viol_units = float("nan")
        max_rel_viol = float("nan")
        obj_diff_eur = float("nan")
        violated_str = "memory_failure"
        solver_status = -2
    except Exception as exc:
        failure_mode = "numerical_or_execution_failure"
        error_message = str(exc)
        mem_now = proc.memory_info()
        rss_after_build_mb = float(mem_now.rss / (1024.0 * 1024.0))
        rss_after_solve_mb = rss_after_build_mb
        peak_wset_mb = float(getattr(mem_now, "peak_wset", mem_now.rss) / (1024.0 * 1024.0))
        status_label = "numerical_or_other_error"
        censored = False
        inc_avail = False
        is_opt = False
        primal_eur = float("nan")
        dual_eur = float("nan")
        achieved_gap = float("nan")
        node_count = None
        verified_feas = False
        max_viol_eur = float("nan")
        max_viol_units = float("nan")
        max_rel_viol = float("nan")
        obj_diff_eur = float("nan")
        violated_str = "execution_error"
        solver_status = -1

    total_wall_sec = time.perf_counter() - t_wall0
    ref_rep = pkg.ref_basic_report if form == "Basic" else pkg.ref_coupled_report

    record: Dict[str, Any] = {
        "done": True,
        "tier_index": int(plan_row["tier_index"]),
        "scale_tier": tier,
        "instance_id": iid,
        "instance_seed": int(plan_row["instance_seed"]),
        "formulation": form,
        "policy_mode": str(plan_row["policy_mode"]),
        "regime": str(plan_row["regime"]),
        "time_limit_sec": tl,
        "mip_rel_gap_target": gap,
        "presolve": True,
        "n_products": int(pkg.n_products),
        "n_markets": int(pkg.n_markets),
        "n_segments": int(pkg.n_segments),
        "n_tiers": int(pkg.n_tiers),
        "n_trim_pairs": int(pkg.n_trim_pairs),
        "n_vars": int(pkg.n_products * pkg.n_markets * pkg.n_tiers),
        "n_eq_constraints": n_eq,
        "n_ineq_constraints": n_ineq,
        "n_constraints": n_constraints,
        "nnz": nnz,
        "matrix_density": density,
        "coeff_build_sec": float(coeff_sec),
        "milp_build_sec": float(build_sec),
        "solver_runtime_sec": float(solve_sec),
        "verification_runtime_sec": float(ver_sec),
        "total_wall_sec": float(total_wall_sec),
        "rss_before_mb": rss_before_mb,
        "rss_after_build_mb": rss_after_build_mb,
        "rss_after_solve_mb": rss_after_solve_mb,
        "delta_rss_build_mb": float(rss_after_build_mb - rss_before_mb),
        "delta_rss_solve_mb": float(rss_after_solve_mb - rss_before_mb),
        "peak_wset_before_mb": peak_before_mb,
        "peak_wset_mb": peak_wset_mb,
        "incumbent_available": inc_avail,
        "solver_status": solver_status,
        "solver_status_label": status_label,
        "is_proven_optimal": is_opt,
        "censored_at_time_limit": censored,
        "primal_objective_eur": primal_eur,
        "dual_bound_eur": dual_eur,
        "mip_rel_gap": achieved_gap,
        "node_count": node_count,
        "verified_feasible": verified_feas,
        "max_abs_violation_eur": max_viol_eur,
        "max_abs_violation_units": max_viol_units,
        "max_rel_violation": max_rel_viol,
        "objective_diff_eur": obj_diff_eur,
        "violated_constraints": violated_str,
        "ref_verified_feasible": bool(ref_rep.is_feasible),
        "ref_profit_eur": float(ref_rep.unscaled_recomputed_profit_eur),
        "failure_mode": failure_mode,
        "error_message": error_message,
    }

    del built, solve_res
    gc.collect()
    ckpt.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _save_summaries(
    records: List[Dict[str, Any]],
    inst_rows: List[Dict[str, Any]],
    plan_df: pd.DataFrame,
    env_meta: Dict[str, Any],
    scal_cfg,
    opt_cfg,
    total_wall_sec: float,
    stopped_early: bool,
) -> None:
    df = pd.DataFrame(records).sort_values(
        ["tier_index", "instance_id", "formulation", "time_limit_sec", "mip_rel_gap_target"]
    ).reset_index(drop=True)
    df.to_csv(OUT_DIR / "stage6_scalability_results.csv", index=False)

    inst_df = pd.DataFrame(inst_rows)
    inst_df.to_csv(OUT_DIR / "stage6_instance_telemetry.csv", index=False)

    # Scale-level aggregate summaries
    agg = (
        df.groupby(
            ["tier_index", "scale_tier", "formulation", "time_limit_sec", "mip_rel_gap_target"],
            as_index=False,
        )
        .agg(
            n_instances=("instance_id", "count"),
            n_vars=("n_vars", "first"),
            n_constraints=("n_constraints", "first"),
            nnz=("nnz", "first"),
            matrix_density=("matrix_density", "first"),
            n_proven_optimal=("is_proven_optimal", "sum"),
            n_censored_timeout=("censored_at_time_limit", "sum"),
            n_incumbent=("incumbent_available", "sum"),
            n_verified_feasible=("verified_feasible", "sum"),
            mean_coeff_sec=("coeff_build_sec", "mean"),
            mean_build_sec=("milp_build_sec", "mean"),
            mean_solver_sec=("solver_runtime_sec", "mean"),
            max_solver_sec=("solver_runtime_sec", "max"),
            mean_ver_sec=("verification_runtime_sec", "mean"),
            mean_delta_rss_solve_mb=("delta_rss_solve_mb", "mean"),
            max_peak_wset_mb=("peak_wset_mb", "max"),
            median_mip_gap=("mip_rel_gap", "median"),
            max_mip_gap=("mip_rel_gap", "max"),
        )
        .sort_values(["tier_index", "formulation", "time_limit_sec", "mip_rel_gap_target"])
    )
    agg.to_csv(OUT_DIR / "stage6_scale_aggregates.csv", index=False)

    # Paired Basic vs Coupled comparison
    b_df = df[df["formulation"] == "Basic"]
    c_df = df[df["formulation"] == "Coupled"]
    join_cols = ["tier_index", "scale_tier", "instance_id", "time_limit_sec", "mip_rel_gap_target"]
    pair_m = b_df.merge(c_df, on=join_cols, suffixes=("_basic", "_coupled"))
    pair_m["constraint_ratio_coupled_to_basic"] = pair_m["n_constraints_coupled"] / pair_m["n_constraints_basic"]
    pair_m["nnz_ratio_coupled_to_basic"] = pair_m["nnz_coupled"] / pair_m["nnz_basic"]
    pair_m["solver_sec_diff_coupled_minus_basic"] = pair_m["solver_runtime_sec_coupled"] - pair_m["solver_runtime_sec_basic"]
    pair_m["primal_diff_coupled_minus_basic_eur"] = pair_m["primal_objective_eur_coupled"] - pair_m["primal_objective_eur_basic"]
    pair_m.to_csv(OUT_DIR / "stage6_basic_vs_coupled_comparison.csv", index=False)

    # Status summary
    st_sum = (
        df.groupby(["tier_index", "scale_tier", "formulation", "solver_status_label"], as_index=False)
        .agg(
            n_runs=("instance_id", "count"),
            n_verified_feasible=("verified_feasible", "sum"),
            mean_solver_sec=("solver_runtime_sec", "mean"),
            max_mip_gap=("mip_rel_gap", "max"),
        )
    )
    st_sum.to_csv(OUT_DIR / "stage6_solver_status_summary.csv", index=False)

    # Largest verified milestones
    opt_rows = df[df["is_proven_optimal"] & df["verified_feasible"]]
    feas_rows = df[df["verified_feasible"]]
    built_rows = df[df["n_constraints"] > 0]
    summary = {
        "stage": "Stage 6 Computational Scalability & Solver Performance Benchmark",
        "planned_runs": int(len(plan_df)),
        "completed_runs": int(len(df)),
        "stopped_early_4h_cap": bool(stopped_early),
        "total_wall_sec": float(total_wall_sec),
        "sum_cell_wall_sec": float(df["total_wall_sec"].sum()),
        "sum_solver_sec": float(df["solver_runtime_sec"].sum()),
        "peak_process_wset_mb": float(df["peak_wset_mb"].max()),
        "status_counts": {str(k): int(v) for k, v in df["solver_status_label"].value_counts().items()},
        "largest_constructed_vars": int(built_rows["n_vars"].max()) if len(built_rows) else 0,
        "largest_verified_feasible_vars": int(feas_rows["n_vars"].max()) if len(feas_rows) else 0,
        "largest_proven_optimal_vars_basic": int(opt_rows[opt_rows["formulation"] == "Basic"]["n_vars"].max()) if len(opt_rows[opt_rows["formulation"] == "Basic"]) else 0,
        "largest_proven_optimal_vars_coupled": int(opt_rows[opt_rows["formulation"] == "Coupled"]["n_vars"].max()) if len(opt_rows[opt_rows["formulation"] == "Coupled"]) else 0,
        "environment": env_meta,
    }
    (OUT_DIR / "stage6_runtime_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    snap = {
        "scalability_config": scal_cfg.model_dump(),
        "optimization_reference_config": str("configs/optimization.yaml"),
        "regime": scal_cfg.regime,
        "policy_mode": scal_cfg.policy_mode,
        "synthetic_calibration_rule": "d_cal=0.04 on ICE/PHEV and 0.00 on BEV; known feasible reference d_ref=0.02 on BEV and 0.00 on ICE/PHEV; Stage 5B Regime M multipliers unmodified",
        "solver_settings_source": "research_protocol.md Section 6",
        "presolve": True,
        "tolerances": opt_cfg.tolerances.model_dump(),
    }
    (OUT_DIR / "stage6_config_snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())

    dgp_ref_cfg = load_dgp_config(REPO_ROOT / "configs" / "dgp_main.yaml")
    est_cfg = load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml")
    opt_cfg = load_optimization_config(REPO_ROOT / "configs" / "optimization.yaml")
    scal_cfg = load_scalability_config(REPO_ROOT / "configs" / "scalability.yaml")

    env_meta = _collect_environment_metadata()
    (OUT_DIR / "stage6_environment.json").write_text(json.dumps(env_meta, indent=2), encoding="utf-8")

    plan_df = _build_planned_matrix(scal_cfg)
    plan_df.to_csv(OUT_DIR / "stage6_planned_matrix.csv", index=False)
    seed_df = (
        plan_df[["tier_index", "scale_tier", "instance_id", "instance_seed", "n_products", "n_markets", "expected_vars", "expected_coupling_rows"]]
        .drop_duplicates()
        .sort_values(["tier_index", "instance_id"])
        .reset_index(drop=True)
    )
    seed_df.to_csv(OUT_DIR / "stage6_seed_manifest.csv", index=False)

    print(f"=== Stage 6 Planned Matrix: {len(plan_df)} runs across {len(seed_df)} instances ===", flush=True)
    for t_cfg in scal_cfg.tiers:
        sub = plan_df[plan_df["scale_tier"] == t_cfg.scale_tier]
        print(
            f"  {t_cfg.scale_tier:8s}: {t_cfg.n_products}x{t_cfg.n_markets}x{t_cfg.n_tiers} ({t_cfg.expected_vars:,} vars, {t_cfg.expected_coupling_rows:,} pairs), "
            f"tl={t_cfg.time_limits}, gap={t_cfg.mip_rel_gaps}, R={t_cfg.instances} -> {len(sub)} solves",
            flush=True,
        )

    records: List[Dict[str, Any]] = []
    inst_rows: List[Dict[str, Any]] = []
    stopped_early = False

    # Build once per (tier_index, instance_id) cleanly and execute all cells for that instance
    for (t_idx, iid), grp in plan_df.groupby(["tier_index", "instance_id"], sort=True):
        t_cfg = scal_cfg.tiers[int(t_idx)]
        t_gen0 = time.perf_counter()
        pkg = build_scalability_instance(
            tier_cfg=t_cfg,
            tier_index=int(t_idx),
            instance_id=int(iid),
            scal_cfg=scal_cfg,
            dgp_ref_cfg=dgp_ref_cfg,
            opt_cfg=opt_cfg,
            econ_bounds=est_cfg.economic_bounds,
        )
        inst_gen_sec = time.perf_counter() - t_gen0
        inst_rows.append(
            {
                "tier_index": int(t_idx),
                "scale_tier": t_cfg.scale_tier,
                "instance_id": int(iid),
                "instance_seed": int(pkg.instance_seed),
                "n_products": int(pkg.n_products),
                "n_markets": int(pkg.n_markets),
                "n_trim_pairs": int(pkg.n_trim_pairs),
                "n_vars": int(pkg.n_products * pkg.n_markets * pkg.n_tiers),
                "inst_gen_and_ref_verify_sec": float(inst_gen_sec),
                "ref_basic_feasible": bool(pkg.ref_basic_report.is_feasible),
                "ref_coupled_feasible": bool(pkg.ref_coupled_report.is_feasible),
                "ref_profit_eur": float(pkg.ref_coupled_report.unscaled_recomputed_profit_eur),
            }
        )
        print(
            f"[INSTANCE] {t_cfg.scale_tier} inst={iid} (seed={pkg.instance_seed}) "
            f"ref_ok=({pkg.ref_basic_report.is_feasible},{pkg.ref_coupled_report.is_feasible}) gen={inst_gen_sec:.2f}s",
            flush=True,
        )

        for _, prow in grp.iterrows():
            if time.perf_counter() - t0 > WALL_CAP_SEC - 150.0:
                print(f"[STOP] 4.0h wall cap reached; stopping cleanly before {prow['scale_tier']} inst={iid}.", flush=True)
                stopped_early = True
                break
            rec = _run_single_cell(
                plan_row=prow, pkg=pkg, opt_cfg=opt_cfg, econ_bounds=est_cfg.economic_bounds, proc=proc
            )
            records.append(rec)
            print(
                f"  [{rec['solver_status_label']}] {rec['scale_tier']} inst={iid} {rec['formulation']:7s} "
                f"tl={rec['time_limit_sec']:5.1f}s gap={rec['mip_rel_gap_target']:.0e} -> "
                f"solve={rec['solver_runtime_sec']:.2f}s, ach_gap={rec['mip_rel_gap']:.2e}, feas={rec['verified_feasible']}, "
                f"peak_ram={rec['peak_wset_mb']:.1f}MB",
                flush=True,
            )
        del pkg
        gc.collect()
        if stopped_early:
            break

    _save_summaries(
        records=records,
        inst_rows=inst_rows,
        plan_df=plan_df,
        env_meta=env_meta,
        scal_cfg=scal_cfg,
        opt_cfg=opt_cfg,
        total_wall_sec=time.perf_counter() - t0,
        stopped_early=stopped_early,
    )


if __name__ == "__main__":
    main()
