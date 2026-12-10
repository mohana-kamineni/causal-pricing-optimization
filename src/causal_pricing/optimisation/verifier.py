"""Independent unscaled primal feasibility, objective, and robust endpoint verification.

Recomputes every business constraint and profit directly from decoded discount tiers
and unscaled limits without trusting the solver's scaled matrix A or c.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from causal_pricing.config import OptimizationConfig
from causal_pricing.forecasting.readiness import OptimisationPolicyInputs
from causal_pricing.optimisation.calibration import CalibratedConstraints
from causal_pricing.optimisation.contracts import PolicyElasticityVectors
from causal_pricing.optimisation.milp_builder import BuiltMILP
from causal_pricing.optimisation.solver import SolveMILPResult


@dataclass(frozen=True)
class IndependentVerificationReport:
    """Complete unscaled primal verification report for a decoded allocation."""

    is_feasible: bool
    has_incumbent: bool
    max_integrality_error: float
    max_one_hot_error: float
    ineligible_margin_selections: int
    unscaled_recomputed_profit_eur: float
    solver_unscaled_profit_eur: float
    objective_diff_eur: float
    total_revenue_eur: float
    total_discount_spend_eur: float
    realized_portfolio_margin_ratio: float
    realized_min_market_bev_share: float
    realized_fleet_co2_g_km: float
    max_abs_violation_eur: float
    max_abs_violation_units: float
    max_rel_violation: float
    violated_constraints: Tuple[str, ...]
    constraint_summary: Dict[str, Dict[str, float]]


def _within_tol(violation: float, scale_ref: float, rel_tol: float, abs_tol: float) -> bool:
    return violation <= (abs_tol + rel_tol * max(1.0, abs(scale_ref)))


def verify_decoded_allocation(
    solve_result: SolveMILPResult,
    inputs: OptimisationPolicyInputs,
    limits: CalibratedConstraints,
    elasticities: PolicyElasticityVectors,
    opt_cfg: OptimizationConfig,
    built: Optional[BuiltMILP] = None,
) -> IndependentVerificationReport:
    """Independently verify decoded solution directly from raw inputs and unscaled limits."""
    if not solve_result.incumbent_available or solve_result.selected_tiers is None:
        return IndependentVerificationReport(
            is_feasible=False,
            has_incumbent=False,
            max_integrality_error=float("nan"),
            max_one_hot_error=float("nan"),
            ineligible_margin_selections=0,
            unscaled_recomputed_profit_eur=float("nan"),
            solver_unscaled_profit_eur=float("nan"),
            objective_diff_eur=float("nan"),
            total_revenue_eur=float("nan"),
            total_discount_spend_eur=float("nan"),
            realized_portfolio_margin_ratio=float("nan"),
            realized_min_market_bev_share=float("nan"),
            realized_fleet_co2_g_km=float("nan"),
            max_abs_violation_eur=float("nan"),
            max_abs_violation_units=float("nan"),
            max_rel_violation=float("nan"),
            violated_constraints=("no_incumbent",),
            constraint_summary={},
        )

    tol_cfg = opt_cfg.tolerances
    pm = inputs.product_market_df.sort_values(["product_id", "market_id"]).reset_index(drop=True)
    n_p = int(pm["product_id"].nunique())
    n_m = int(pm["market_id"].nunique())
    d_grid = np.asarray(inputs.discount_grid, dtype=float)
    n_k = len(d_grid)

    # 1. Integrality and one-hot check directly on unrounded solver z_raw
    z_raw = np.asarray(solve_result.z_raw, dtype=float).reshape(n_p, n_m, n_k)
    max_int_err = float(np.max(np.abs(z_raw - np.rint(z_raw))))
    row_sums = np.sum(z_raw, axis=2)
    max_oh_err = float(np.max(np.abs(row_sums - 1.0)))

    tiers = solve_result.selected_tiers
    if tiers.shape != (n_p, n_m):
        raise ValueError(f"tiers shape {tiers.shape} != ({n_p}, {n_m})")

    p0 = pm["list_price"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    c0 = pm["unit_cost"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    seg_ids = pm["segment_id"].to_numpy(dtype=int).reshape(n_p, n_m)[:, 0]
    co2 = pm["co2_g_km"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    is_bev = (pm["powertrain"].to_numpy().reshape(n_p, n_m)[:, 0] == "BEV").astype(float)
    mu0 = pm["mu0_hat_quarterly"].to_numpy(dtype=float).reshape(n_p, n_m)

    d_sel = d_grid[tiers]  # (n_p, n_m)
    p_sel = p0[:, None] * (1.0 - d_sel)
    m_sel = p_sel - c0[:, None]
    min_marg_ratio = float(limits.unit_margin_min_ratio)
    inelig_count = int(np.sum(m_sel < (min_marg_ratio * p0[:, None] - 1e-12)))

    # Independent demand calculation from elasticities (and interval endpoints for P3)
    seg_idx = seg_ids - 1
    eps_act = elasticities.active_point_elasticity[seg_idx][:, None]
    eps_lo = elasticities.robust_low_elasticity[seg_idx][:, None]
    eps_hi = elasticities.robust_high_elasticity[seg_idx][:, None]

    q_act = mu0 * np.power(1.0 - d_sel, eps_act)
    q_low = mu0 * np.power(1.0 - d_sel, eps_hi)
    q_high = mu0 * np.power(1.0 - d_sel, eps_lo)

    # Worst-case policy profit vs active-point revenue/spend
    q_obj = np.where(m_sel >= 0.0, q_low, q_high)
    recomputed_profit = float(np.sum(m_sel * q_obj))
    total_rev = float(np.sum(p_sel * q_act))
    total_spend_act = float(np.sum((d_sel * p0[:, None]) * q_act))

    # Worst-case consumption under P3 (identical to point under P1/P2)
    spend_wc = (d_sel * p0[:, None]) * q_high
    inv_wc = q_high

    violated: List[str] = []
    summary: Dict[str, Dict[str, float]] = {}
    max_viol_eur = 0.0
    max_viol_units = 0.0
    max_rel_viol = 0.0

    def _record_eur(name: str, val: float, limit: float, is_upper: bool, ref_scale: float) -> None:
        nonlocal max_viol_eur, max_rel_viol
        viol = max(0.0, val - limit) if is_upper else max(0.0, limit - val)
        rel = viol / max(1.0, abs(ref_scale))
        ok = _within_tol(viol, ref_scale, tol_cfg.rel_tol, tol_cfg.abs_tol_eur)
        if not ok:
            violated.append(name)
        max_viol_eur = max(max_viol_eur, viol)
        max_rel_viol = max(max_rel_viol, rel)
        summary[name] = {"value": float(val), "limit": float(limit), "violation": float(viol), "feasible": float(ok)}

    def _record_units(name: str, val: float, limit: float, is_upper: bool, ref_scale: float) -> None:
        nonlocal max_viol_units, max_rel_viol
        viol = max(0.0, val - limit) if is_upper else max(0.0, limit - val)
        rel = viol / max(1.0, abs(ref_scale))
        ok = _within_tol(viol, ref_scale, tol_cfg.rel_tol, tol_cfg.abs_tol_units)
        if not ok:
            violated.append(name)
        max_viol_units = max(max_viol_units, viol)
        max_rel_viol = max(max_rel_viol, rel)
        summary[name] = {"value": float(val), "limit": float(limit), "violation": float(viol), "feasible": float(ok)}

    if max_int_err > tol_cfg.integrality_tol:
        violated.append("integrality")
    if max_oh_err > tol_cfg.one_hot_tol:
        violated.append("one_hot")
    if inelig_count > 0:
        violated.append("unit_margin_eligibility")

    # Budgets (EUR)
    g_spend = float(np.sum(spend_wc))
    _record_eur("global_budget", g_spend, limits.global_budget, True, limits.global_budget)

    mkt_spends = np.sum(spend_wc, axis=0)
    worst_m_viol = float(np.max(np.maximum(0.0, mkt_spends - limits.market_budgets)))
    idx_wm = int(np.argmax(mkt_spends - limits.market_budgets))
    _record_eur(
        "market_budgets", float(mkt_spends[idx_wm]), float(limits.market_budgets[idx_wm]),
        True, float(limits.market_budgets[idx_wm]),
    )
    for m in range(n_m):
        v_m = max(0.0, float(mkt_spends[m] - limits.market_budgets[m]))
        if not _within_tol(v_m, float(limits.market_budgets[m]), tol_cfg.rel_tol, tol_cfg.abs_tol_eur):
            if f"market_budget_m{m}" not in violated:
                violated.append(f"market_budget_m{m}")
            max_viol_eur = max(max_viol_eur, v_m)

    for s_idx, sid in enumerate(elasticities.segment_ids):
        mask_s = seg_ids == int(sid)
        s_spend = float(np.sum(spend_wc[mask_s, :]))
        _record_eur(
            f"segment_budget_s{int(sid)}", s_spend, float(limits.segment_budgets[s_idx]),
            True, float(limits.segment_budgets[s_idx]),
        )

    # Inventory (units)
    prod_inv = np.sum(inv_wc, axis=1)
    for i in range(n_p):
        _record_units(
            f"product_inventory_p{i}", float(prod_inv[i]), float(limits.product_inventory[i]),
            True, float(limits.product_inventory[i]),
        )

    # Portfolio margin floor (EUR >= 0, conservative inner approximation under P3)
    a_pm = m_sel - float(limits.portfolio_margin_floor) * p_sel
    q_pm = np.where(a_pm >= 0.0, q_low, q_high)
    pm_lhs = float(np.sum(a_pm * q_pm))
    pm_ref_rev = float(np.sum(p_sel * q_pm))
    _record_eur("portfolio_margin_floor", pm_lhs, 0.0, False, pm_ref_rev)
    realized_pm_ratio = float(np.sum(m_sel * q_act) / total_rev) if total_rev > 0.0 else 0.0

    # Coupled constraints (verified whenever formulation == 'Coupled' or always reported cleanly)
    bev_shares_act = np.sum(is_bev[:, None] * q_act, axis=0) / np.maximum(1e-12, np.sum(q_act, axis=0))
    min_bev_share = float(np.min(bev_shares_act))
    fleet_co2_act = float(np.sum(co2[:, None] * q_act) / max(1e-12, float(np.sum(q_act))))

    if solve_result.formulation == "Coupled":
        for m in range(n_m):
            a_bev_m = is_bev - float(limits.bev_share_floors[m])
            q_bev_m = np.where(a_bev_m >= 0.0, q_low[:, m], q_high[:, m])
            bev_lhs_m = float(np.sum(a_bev_m * q_bev_m))
            _record_units(
                f"market_bev_floor_m{m}", bev_lhs_m, 0.0, False, float(np.sum(q_bev_m))
            )

        a_co2 = (co2 - float(limits.fleet_co2_cap))[:, None]
        q_co2 = np.where(a_co2 >= 0.0, q_high, q_low)
        co2_lhs = float(np.sum(a_co2 * q_co2))
        _record_units(
            "fleet_co2_cap", co2_lhs, 0.0, True, float(limits.fleet_co2_cap * np.sum(q_co2))
        )

        pairs_df = inputs.related_pairs_df.sort_values("pair_id").reset_index(drop=True)
        for _, prow in pairs_df.iterrows():
            pid = int(prow["pair_id"])
            i1 = int(prow["base_product_id"])
            i2 = int(prow["high_product_id"])
            d_min = float(prow["delta_min"])
            d_max = float(prow["delta_max"])
            for m in range(n_m):
                gap = float(p_sel[i2, m] - p_sel[i1, m])
                _record_eur(f"price_gap_low_pair{pid}_m{m}", gap, d_min, False, max(1.0, abs(d_min)))
                _record_eur(f"price_gap_high_pair{pid}_m{m}", gap, d_max, True, max(1.0, abs(d_max)))

    # Also verify solver unscaled objective consistency
    obj_diff = abs(recomputed_profit - float(solve_result.unscaled_profit_eur))
    if not _within_tol(obj_diff, recomputed_profit, tol_cfg.rel_tol, tol_cfg.abs_tol_eur):
        violated.append("objective_consistency")

    # Deduplicate while preserving order
    violated_unique = tuple(dict.fromkeys(violated))
    is_feasible = len(violated_unique) == 0

    return IndependentVerificationReport(
        is_feasible=is_feasible,
        has_incumbent=True,
        max_integrality_error=max_int_err,
        max_one_hot_error=max_oh_err,
        ineligible_margin_selections=inelig_count,
        unscaled_recomputed_profit_eur=recomputed_profit,
        solver_unscaled_profit_eur=float(solve_result.unscaled_profit_eur),
        objective_diff_eur=obj_diff,
        total_revenue_eur=total_rev,
        total_discount_spend_eur=total_spend_act,
        realized_portfolio_margin_ratio=realized_pm_ratio,
        realized_min_market_bev_share=min_bev_share,
        realized_fleet_co2_g_km=fleet_co2_act,
        max_abs_violation_eur=max_viol_eur,
        max_abs_violation_units=max_viol_units,
        max_rel_violation=max_rel_viol,
        violated_constraints=violated_unique,
        constraint_summary=summary,
    )
