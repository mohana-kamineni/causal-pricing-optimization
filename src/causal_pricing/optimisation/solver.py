"""SciPy/HiGHS MILP solver wrapper, status taxonomy, and solution decoding."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import psutil
from scipy.optimize import Bounds, LinearConstraint, milp

from causal_pricing.config import OptimizationConfig
from causal_pricing.optimisation.milp_builder import BuiltMILP


@dataclass(frozen=True)
class SolveMILPResult:
    """Structured SciPy/HiGHS solve outcome and decoded binary discount allocation."""

    formulation: str
    policy_mode: str
    regime: str
    status: int
    status_label: str
    solver_message: str
    incumbent_available: bool
    is_proven_optimal: bool
    runtime_sec: float
    scaled_obj: float
    unscaled_profit_eur: float
    dual_bound_scaled: float
    dual_bound_eur: float
    mip_rel_gap: float
    node_count: Optional[int]
    n_vars: int
    n_constraints: int
    nnz: int
    rss_mb: float
    peak_wset_mb: float
    z_raw: Optional[np.ndarray]               # (n_vars,) float
    selected_tiers: Optional[np.ndarray]      # (n_p, n_m) int
    decisions_df: pd.DataFrame


def _classify_highs_status(status: int, has_incumbent: bool) -> str:
    if status == 0:
        return "proven_optimal"
    if status == 1:
        return "feasible_timeout_incumbent" if has_incumbent else "timeout_no_incumbent"
    if status == 2:
        return "infeasible"
    if status == 3:
        return "unbounded"
    return "numerical_or_other_error"


def decode_solution_vector(
    z_raw: np.ndarray,
    built: BuiltMILP,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Decode raw MILP binary solution into unique (product_id, market_id) tier table."""
    n_p = built.n_products
    n_m = built.n_markets
    n_k = built.n_tiers
    z_3d = np.asarray(z_raw, dtype=float).reshape(n_p, n_m, n_k)
    selected_tiers = np.argmax(z_3d, axis=2).astype(int)

    d_grid = built.coeffs.discount_grid
    rows = []
    for i in range(n_p):
        sid = int(built.coeffs.product_segments[i])
        p0 = float(built.coeffs.list_price[i])
        c0 = float(built.coeffs.unit_cost[i])
        for m in range(n_m):
            k = int(selected_tiers[i, m])
            d_rate = float(d_grid[k])
            p_eff = float(built.coeffs.effective_price[i, m, k])
            u_marg = float(built.coeffs.unit_margin[i, m, k])
            rows.append(
                {
                    "product_id": i,
                    "market_id": m,
                    "segment_id": sid,
                    "tier_k": k,
                    "discount_rate": d_rate,
                    "list_price": p0,
                    "unit_cost": c0,
                    "effective_price": p_eff,
                    "unit_margin": u_marg,
                    "mu0_quarterly": float(built.coeffs.mu0_quarterly[i, m]),
                }
            )
    return selected_tiers, pd.DataFrame(rows)


def solve_milp(
    built: BuiltMILP,
    opt_cfg: OptimizationConfig,
    time_limit: Optional[float] = None,
    mip_rel_gap: Optional[float] = None,
    presolve: Optional[bool] = None,
) -> SolveMILPResult:
    """Solve sparse BuiltMILP via scipy.optimize.milp (HiGHS) without silent relaxation."""
    t_limit = float(opt_cfg.solver.time_limit if time_limit is None else time_limit)
    gap_tol = float(opt_cfg.solver.mip_rel_gap if mip_rel_gap is None else mip_rel_gap)
    use_presolve = bool(opt_cfg.solver.presolve if presolve is None else presolve)
    m_scale = float(opt_cfg.scaling.monetary_scale)

    t0 = time.perf_counter()
    res = milp(
        c=built.c,
        integrality=built.integrality,
        bounds=Bounds(built.var_lb, built.var_ub),
        constraints=LinearConstraint(built.A, built.lb, built.ub),
        options={
            "time_limit": t_limit,
            "mip_rel_gap": gap_tol,
            "presolve": use_presolve,
        },
    )
    elapsed = time.perf_counter() - t0

    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    rss_mb = mem.rss / (1024.0 * 1024.0)
    peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)

    status = int(res.status)
    has_x = res.x is not None
    status_label = _classify_highs_status(status, has_x)
    msg = str(getattr(res, "message", ""))

    # Never mark timeout incumbent as proven optimal
    is_optimal = bool(status == 0 and has_x)

    if has_x:
        z_raw = np.asarray(res.x, dtype=float)
        scaled_obj = float(res.fun)
        unscaled_profit_eur = -scaled_obj / m_scale
        selected_tiers, dec_df = decode_solution_vector(z_raw, built)
    else:
        z_raw = None
        scaled_obj = float("nan")
        unscaled_profit_eur = float("nan")
        selected_tiers = None
        dec_df = pd.DataFrame()

    raw_dual = getattr(res, "mip_dual_bound", None)
    if raw_dual is not None and np.isfinite(float(raw_dual)):
        dual_scaled = float(raw_dual)
        dual_eur = -dual_scaled / m_scale
    else:
        dual_scaled = float("nan")
        dual_eur = float("nan")

    raw_gap = getattr(res, "mip_gap", None)
    mip_gap_val = float(raw_gap) if raw_gap is not None else float("nan")

    raw_nodes = getattr(res, "mip_node_count", None)
    node_count = int(raw_nodes) if raw_nodes is not None else None

    return SolveMILPResult(
        formulation=built.formulation,
        policy_mode=built.policy_mode,
        regime=built.regime,
        status=status,
        status_label=status_label,
        solver_message=msg,
        incumbent_available=has_x,
        is_proven_optimal=is_optimal,
        runtime_sec=elapsed,
        scaled_obj=scaled_obj,
        unscaled_profit_eur=unscaled_profit_eur,
        dual_bound_scaled=dual_scaled,
        dual_bound_eur=dual_eur,
        mip_rel_gap=mip_gap_val,
        node_count=node_count,
        n_vars=built.n_vars,
        n_constraints=built.n_constraints,
        nnz=built.nnz,
        rss_mb=rss_mb,
        peak_wset_mb=peak_wset_mb,
        z_raw=z_raw,
        selected_tiers=selected_tiers,
        decisions_df=dec_df,
    )
