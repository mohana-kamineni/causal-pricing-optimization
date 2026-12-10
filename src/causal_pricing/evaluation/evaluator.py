"""Independent ground-truth evaluator under the exact heterogeneous weekly DGP.

Never reuses estimated elasticities or constant-elasticity policy demand grids.
Independently sums weekly mu0_{imw}^{true} * (1 - d)^{beta_{imw}} over w in Q*
and verifies numerical identity against stored future_quarterly_counterfactuals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from causal_pricing.config import FormulationId, OptimizationConfig
from causal_pricing.dgp.boundaries import GeneratedDatasetBundle
from causal_pricing.optimisation.calibration import CalibratedConstraints


@dataclass(frozen=True)
class PreparedGroundTruthEvalData:
    """Pre-sorted weekly truth tensors for fast repeated exact policy evaluation."""

    n_products: int
    n_markets: int
    n_tiers: int
    t_plan: int
    discount_grid: np.ndarray            # (n_k,)
    list_price: np.ndarray               # (n_p,)
    unit_cost: np.ndarray                # (n_p,)
    co2_g_km: np.ndarray                 # (n_p,)
    is_bev: np.ndarray                   # (n_p,)
    product_segments: np.ndarray         # (n_p,) 1..n_s
    segment_ids: np.ndarray              # (n_s,) sorted
    mu0_weekly: np.ndarray               # (n_p, n_m, t_plan)
    beta_weekly: np.ndarray              # (n_p, n_m, t_plan)
    q_counterfactual_grid: np.ndarray    # (n_p, n_m, n_k)
    related_pairs_df: pd.DataFrame


@dataclass(frozen=True)
class GroundTruthEvaluationReport:
    """Complete independent heterogeneous ground-truth outcomes and constraint audit."""

    has_incumbent: bool
    formulation: FormulationId
    regime: str
    gt_basic_feasible: bool
    gt_coupled_feasible: bool
    gt_feasible_for_formulation: bool
    ineligible_margin_selections: int
    true_expected_demand_units: float
    true_expected_profit_eur: float
    true_expected_revenue_eur: float
    true_expected_discount_spend_eur: float
    global_budget_utilization_ratio: float
    max_market_budget_utilization_ratio: float
    max_segment_budget_utilization_ratio: float
    max_inventory_utilization_ratio: float
    realized_portfolio_margin_ratio: float
    realized_min_market_bev_share: float
    realized_fleet_co2_g_km: float
    min_related_price_gap_eur: float
    max_related_price_gap_eur: float
    price_gap_violations: int
    gt_max_abs_violation_eur: float
    gt_max_abs_violation_units: float
    gt_max_rel_violation: float
    gt_violated_constraints: Tuple[str, ...]
    weekly_verification_max_diff: float
    constraint_details: Dict[str, Dict[str, float]]


def prepare_ground_truth_eval_data(bundle: GeneratedDatasetBundle) -> PreparedGroundTruthEvalData:
    """Extract and sort weekly truth arrays once per scenario-replication."""
    prods = bundle.catalog.products.sort_values("product_id").reset_index(drop=True)
    n_p = len(prods)
    n_m = int(bundle.catalog.markets["market_id"].nunique())
    d_grid = np.asarray(bundle.catalog.discount_grid, dtype=float)
    n_k = len(d_grid)
    t_plan = int(bundle.future_planning.t_plan)

    wt = bundle.ground_truth.future_weekly_truth.sort_values(
        ["product_id", "market_id", "week"]
    ).reset_index(drop=True)
    mu0_w = wt["true_mu0"].to_numpy(dtype=float).reshape(n_p, n_m, t_plan)
    beta_w = wt["beta_imw"].to_numpy(dtype=float).reshape(n_p, n_m, t_plan)

    cf = bundle.ground_truth.future_quarterly_counterfactuals.sort_values(
        ["product_id", "market_id", "tier_k"]
    ).reset_index(drop=True)
    q_cf = cf["q_true_expected"].to_numpy(dtype=float).reshape(n_p, n_m, n_k)
    seg_ids = np.sort(bundle.ground_truth.segment_estimands["segment_id"].to_numpy(dtype=int))

    return PreparedGroundTruthEvalData(
        n_products=n_p,
        n_markets=n_m,
        n_tiers=n_k,
        t_plan=t_plan,
        discount_grid=d_grid,
        list_price=prods["list_price"].to_numpy(dtype=float),
        unit_cost=prods["unit_cost"].to_numpy(dtype=float),
        co2_g_km=prods["co2_g_km"].to_numpy(dtype=float),
        is_bev=(prods["powertrain"].to_numpy() == "BEV").astype(float),
        product_segments=prods["segment_id"].to_numpy(dtype=int),
        segment_ids=seg_ids,
        mu0_weekly=mu0_w,
        beta_weekly=beta_w,
        q_counterfactual_grid=q_cf,
        related_pairs_df=bundle.catalog.related_pairs.sort_values("pair_id").reset_index(drop=True),
    )


def _within_tol(violation: float, scale_ref: float, rel_tol: float, abs_tol: float) -> bool:
    return violation <= (abs_tol + rel_tol * max(1.0, abs(scale_ref)))


def evaluate_allocation_ground_truth(
    selected_tiers: Optional[np.ndarray],
    formulation: FormulationId,
    bundle: GeneratedDatasetBundle,
    limits: CalibratedConstraints,
    opt_cfg: OptimizationConfig,
    prepared: Optional[PreparedGroundTruthEvalData] = None,
) -> GroundTruthEvaluationReport:
    """Evaluate a discrete tier matrix strictly under exact heterogeneous weekly truth."""
    if selected_tiers is None:
        return GroundTruthEvaluationReport(
            has_incumbent=False,
            formulation=formulation,
            regime=limits.regime,
            gt_basic_feasible=False,
            gt_coupled_feasible=False,
            gt_feasible_for_formulation=False,
            ineligible_margin_selections=0,
            true_expected_demand_units=float("nan"),
            true_expected_profit_eur=float("nan"),
            true_expected_revenue_eur=float("nan"),
            true_expected_discount_spend_eur=float("nan"),
            global_budget_utilization_ratio=float("nan"),
            max_market_budget_utilization_ratio=float("nan"),
            max_segment_budget_utilization_ratio=float("nan"),
            max_inventory_utilization_ratio=float("nan"),
            realized_portfolio_margin_ratio=float("nan"),
            realized_min_market_bev_share=float("nan"),
            realized_fleet_co2_g_km=float("nan"),
            min_related_price_gap_eur=float("nan"),
            max_related_price_gap_eur=float("nan"),
            price_gap_violations=0,
            gt_max_abs_violation_eur=float("nan"),
            gt_max_abs_violation_units=float("nan"),
            gt_max_rel_violation=float("nan"),
            gt_violated_constraints=("no_incumbent",),
            weekly_verification_max_diff=float("nan"),
            constraint_details={},
        )

    data = prepared if prepared is not None else prepare_ground_truth_eval_data(bundle)
    tiers = np.asarray(selected_tiers, dtype=int)
    n_p, n_m = data.n_products, data.n_markets
    if tiers.shape != (n_p, n_m):
        raise ValueError(f"selected_tiers shape {tiers.shape} != ({n_p}, {n_m})")
    if np.any((tiers < 0) | (tiers >= data.n_tiers)):
        raise ValueError("selected_tiers contains out-of-range tier indices")

    d_sel = data.discount_grid[tiers]  # (n_p, n_m)
    # Exact weekly reconstruction: q_true_{im} = sum_{w in Q*} true_mu0_{imw} * (1 - d_{im})^{beta_{imw}}
    one_minus_d_w = (1.0 - d_sel)[:, :, None]
    q_weekly = data.mu0_weekly * np.power(one_minus_d_w, data.beta_weekly)
    q_true = np.sum(q_weekly, axis=2)  # (n_p, n_m)

    # Cross-check exact arithmetic against future_quarterly_counterfactuals
    p_idx, m_idx = np.meshgrid(np.arange(n_p), np.arange(n_m), indexing="ij")
    q_cf_sel = data.q_counterfactual_grid[p_idx, m_idx, tiers]
    weekly_diff = float(np.max(np.abs(q_true - q_cf_sel)))
    if weekly_diff > 1e-8:
        raise AssertionError(f"Weekly ground-truth demand mismatch vs counterfactuals: {weekly_diff}")

    p_sel = data.list_price[:, None] * (1.0 - d_sel)
    m_sel = p_sel - data.unit_cost[:, None]
    spend_sel = (d_sel * data.list_price[:, None]) * q_true
    profit_sel = m_sel * q_true
    rev_sel = p_sel * q_true

    total_demand = float(np.sum(q_true))
    total_profit = float(np.sum(profit_sel))
    total_rev = float(np.sum(rev_sel))
    total_spend = float(np.sum(spend_sel))

    inelig_count = int(np.sum(m_sel < (float(limits.unit_margin_min_ratio) * data.list_price[:, None] - 1e-12)))

    tol_cfg = opt_cfg.tolerances
    violated_basic: List[str] = []
    violated_coupled_only: List[str] = []
    details: Dict[str, Dict[str, float]] = {}

    if inelig_count > 0:
        violated_basic.append("unit_margin_eligibility")

    def _audit(name: str, val: float, limit: float, is_upper: bool, ref_scale: float, is_eur: bool, is_coupled: bool) -> float:
        viol = max(0.0, val - limit) if is_upper else max(0.0, limit - val)
        abs_tol = tol_cfg.abs_tol_eur if is_eur else tol_cfg.abs_tol_units
        ok = _within_tol(viol, ref_scale, tol_cfg.rel_tol, abs_tol)
        if not ok:
            (violated_coupled_only if is_coupled else violated_basic).append(name)
        details[name] = {
            "value": float(val),
            "limit": float(limit),
            "violation": float(viol),
            "rel_violation": float(viol / max(1.0, abs(ref_scale))),
            "feasible": float(ok),
            "is_eur": float(is_eur),
            "is_coupled_only": float(is_coupled),
        }
        return viol

    # 1. Global budget
    _audit("global_budget", total_spend, limits.global_budget, True, limits.global_budget, True, False)
    global_bud_util = float(total_spend / limits.global_budget) if limits.global_budget > 0 else float("inf")

    # 2. Market budgets
    mkt_spends = np.sum(spend_sel, axis=0)
    for m in range(n_m):
        _audit(f"market_budget_m{m}", float(mkt_spends[m]), float(limits.market_budgets[m]), True, float(limits.market_budgets[m]), True, False)
    max_mkt_bud_util = float(np.max(mkt_spends / np.maximum(1e-12, limits.market_budgets)))

    # 3. Segment budgets
    seg_utils = []
    for s_idx, sid in enumerate(data.segment_ids):
        mask = data.product_segments == int(sid)
        s_spend = float(np.sum(spend_sel[mask, :]))
        _audit(f"segment_budget_s{int(sid)}", s_spend, float(limits.segment_budgets[s_idx]), True, float(limits.segment_budgets[s_idx]), True, False)
        seg_utils.append(s_spend / max(1e-12, float(limits.segment_budgets[s_idx])))
    max_seg_bud_util = float(max(seg_utils)) if seg_utils else 0.0

    # 4. Product inventories
    prod_units = np.sum(q_true, axis=1)
    for i in range(n_p):
        _audit(f"product_inventory_p{i}", float(prod_units[i]), float(limits.product_inventory[i]), True, float(limits.product_inventory[i]), False, False)
    max_inv_util = float(np.max(prod_units / np.maximum(1e-12, limits.product_inventory)))

    # 5. Portfolio margin floor (>= 0 EUR)
    pm_lhs = float(np.sum((m_sel - float(limits.portfolio_margin_floor) * p_sel) * q_true))
    _audit("portfolio_margin_floor", pm_lhs, 0.0, False, total_rev, True, False)
    realized_pm_ratio = float(total_profit / total_rev) if total_rev > 0.0 else 0.0

    # 6. Coupled constraints (always computed for diagnostic transparency; gated on formulation for gt_feasible_for_formulation)
    mkt_totals = np.sum(q_true, axis=0)
    mkt_bevs = np.sum(data.is_bev[:, None] * q_true, axis=0)
    bev_shares = mkt_bevs / np.maximum(1e-12, mkt_totals)
    min_bev_share = float(np.min(bev_shares))
    for m in range(n_m):
        bev_lhs_m = float(mkt_bevs[m] - float(limits.bev_share_floors[m]) * mkt_totals[m])
        _audit(f"market_bev_floor_m{m}", bev_lhs_m, 0.0, False, float(mkt_totals[m]), False, True)

    co2_mass = float(np.sum(data.co2_g_km[:, None] * q_true))
    co2_lhs = float(co2_mass - float(limits.fleet_co2_cap) * total_demand)
    _audit("fleet_co2_cap", co2_lhs, 0.0, True, float(limits.fleet_co2_cap * total_demand), False, True)
    realized_co2 = float(co2_mass / max(1e-12, total_demand))

    gaps: List[float] = []
    pg_viols = 0
    for _, prow in data.related_pairs_df.iterrows():
        pid = int(prow["pair_id"])
        i1 = int(prow["base_product_id"])
        i2 = int(prow["high_product_id"])
        d_min = float(prow["delta_min"])
        d_max = float(prow["delta_max"])
        for m in range(n_m):
            gap = float(p_sel[i2, m] - p_sel[i1, m])
            gaps.append(gap)
            v_lo = _audit(f"price_gap_low_pair{pid}_m{m}", gap, d_min, False, max(1.0, abs(d_min)), True, True)
            v_hi = _audit(f"price_gap_high_pair{pid}_m{m}", gap, d_max, True, max(1.0, abs(d_max)), True, True)
            if not _within_tol(v_lo, max(1.0, abs(d_min)), tol_cfg.rel_tol, tol_cfg.abs_tol_eur) or not _within_tol(
                v_hi, max(1.0, abs(d_max)), tol_cfg.rel_tol, tol_cfg.abs_tol_eur
            ):
                pg_viols += 1

    min_gap = float(min(gaps)) if gaps else float("nan")
    max_gap = float(max(gaps)) if gaps else float("nan")

    gt_basic_ok = len(violated_basic) == 0
    gt_coupled_ok = gt_basic_ok and (len(violated_coupled_only) == 0)
    gt_form_ok = gt_coupled_ok if formulation == "Coupled" else gt_basic_ok

    active_violated = (
        tuple(dict.fromkeys(violated_basic + violated_coupled_only))
        if formulation == "Coupled"
        else tuple(dict.fromkeys(violated_basic))
    )
    active_details = [
        d for d in details.values() if (formulation == "Coupled" or d["is_coupled_only"] == 0.0)
    ]
    max_eur_viol = max((d["violation"] for d in active_details if d["is_eur"] == 1.0), default=0.0)
    max_unit_viol = max((d["violation"] for d in active_details if d["is_eur"] == 0.0), default=0.0)
    max_rel_viol = max((d["rel_violation"] for d in active_details), default=0.0)

    return GroundTruthEvaluationReport(
        has_incumbent=True,
        formulation=formulation,
        regime=limits.regime,
        gt_basic_feasible=gt_basic_ok,
        gt_coupled_feasible=gt_coupled_ok,
        gt_feasible_for_formulation=gt_form_ok,
        ineligible_margin_selections=inelig_count,
        true_expected_demand_units=total_demand,
        true_expected_profit_eur=total_profit,
        true_expected_revenue_eur=total_rev,
        true_expected_discount_spend_eur=total_spend,
        global_budget_utilization_ratio=global_bud_util,
        max_market_budget_utilization_ratio=max_mkt_bud_util,
        max_segment_budget_utilization_ratio=max_seg_bud_util,
        max_inventory_utilization_ratio=max_inv_util,
        realized_portfolio_margin_ratio=realized_pm_ratio,
        realized_min_market_bev_share=min_bev_share,
        realized_fleet_co2_g_km=realized_co2,
        min_related_price_gap_eur=min_gap,
        max_related_price_gap_eur=max_gap,
        price_gap_violations=pg_viols,
        gt_max_abs_violation_eur=float(max_eur_viol),
        gt_max_abs_violation_units=float(max_unit_viol),
        gt_max_rel_violation=float(max_rel_viol),
        gt_violated_constraints=active_violated,
        weekly_verification_max_diff=weekly_diff,
        constraint_details=details,
    )
