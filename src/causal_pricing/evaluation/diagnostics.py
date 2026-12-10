"""Non-invasive Stage 4B infeasibility diagnostics (strictly diagnostic_only).

Computes arithmetic minimum-inventory certificates, constraint-family ablations,
separately-labelled Phase-I diagnostic slack MILPs, and multi-cause root classifications.
Never alters or substitutes registered policy outcomes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.sparse import csc_matrix, hstack
from scipy.optimize import Bounds, LinearConstraint, milp

from causal_pricing.config import OptimizationConfig
from causal_pricing.optimisation.calibration import CalibratedConstraints
from causal_pricing.optimisation.milp_builder import BuiltMILP


def compute_min_inventory_certificates(
    inventory_units: np.ndarray,
    margin_eligible: np.ndarray,
    limits: CalibratedConstraints,
    opt_cfg: OptimizationConfig,
) -> Dict[str, Any]:
    """Compute exact per-product minimum possible unit demand across margin-eligible tiers."""
    n_p, n_m, n_k = inventory_units.shape
    no_elig_pairs = int(np.sum(~np.any(margin_eligible, axis=2)))
    if no_elig_pairs > 0:
        return {
            "diagnostic_only": True,
            "has_no_eligible_tier_certificate": True,
            "no_eligible_pairs": no_elig_pairs,
            "has_inventory_certificate": False,
            "n_cert_products": 0,
            "cert_product_ids": "",
            "max_min_elig_to_inv_ratio": float("nan"),
            "total_min_elig_excess_units": float("nan"),
        }

    masked_q = np.where(margin_eligible, inventory_units, np.inf)
    min_q_im = np.min(masked_q, axis=2)            # (n_p, n_m)
    min_q_prod = np.sum(min_q_im, axis=1)          # (n_p,)
    inv_caps = limits.product_inventory
    ratios = min_q_prod / np.maximum(1e-12, inv_caps)

    tol_cfg = opt_cfg.tolerances
    tols = tol_cfg.abs_tol_units + tol_cfg.rel_tol * np.maximum(1.0, np.abs(inv_caps))
    cert_mask = min_q_prod > (inv_caps + tols)
    cert_ids = np.where(cert_mask)[0].tolist()
    excess = np.maximum(0.0, min_q_prod - inv_caps)

    return {
        "diagnostic_only": True,
        "has_no_eligible_tier_certificate": False,
        "no_eligible_pairs": 0,
        "has_inventory_certificate": len(cert_ids) > 0,
        "n_cert_products": len(cert_ids),
        "cert_product_ids": "|".join(str(i) for i in cert_ids),
        "max_min_elig_to_inv_ratio": float(np.max(ratios)),
        "total_min_elig_excess_units": float(np.sum(excess)),
    }


def _check_subset_feasible(built: BuiltMILP, excluded_groups: Sequence[str], time_limit: float = 10.0) -> bool:
    """Solve feasibility check on built MILP dropping specified non-structural constraint groups."""
    keep_mask = np.array([g not in excluded_groups for g in built.constraint_groups], dtype=bool)
    A_sub = built.A[keep_mask, :]
    lb_sub = built.lb[keep_mask]
    ub_sub = built.ub[keep_mask]
    res = milp(
        c=np.zeros(built.n_vars, dtype=float),
        integrality=built.integrality,
        bounds=Bounds(built.var_lb, built.var_ub),
        constraints=LinearConstraint(A_sub, lb_sub, ub_sub),
        options={"time_limit": time_limit, "presolve": True},
    )
    return bool(res.status in (0, 1) and res.x is not None)


def run_non_invasive_slack_diagnosis(
    built: BuiltMILP,
    limits: CalibratedConstraints,
    opt_cfg: OptimizationConfig,
    time_limit: float = 5.0,
    run_ablations: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run non-invasive constraint-family ablations and minimal Phase-I slack MILP."""
    cert = compute_min_inventory_certificates(
        built.coeffs.inventory_units,
        built.coeffs.margin_eligible,
        limits,
        opt_cfg,
    )

    families = [
        ("budgets", ("global_budget", "market_budget", "segment_budget")),
        ("inventory", ("product_inventory",)),
        ("portfolio_margin", ("portfolio_margin",)),
    ]
    if built.formulation == "Coupled":
        families.extend(
            [
                ("bev_floor", ("bev_floor",)),
                ("fleet_co2", ("fleet_co2",)),
                ("price_gap", ("price_gap",)),
            ]
        )

    do_ablations = (not cert["has_inventory_certificate"]) if run_ablations is None else bool(run_ablations)
    drop_one_restores: List[str] = []
    individually_infeasible: List[str] = ["inventory"] if cert["has_inventory_certificate"] else []

    if do_ablations:
        # 1. Drop-one-family ablations: does removing just family F restore feasibility?
        for fname, grp_tuple in families:
            if _check_subset_feasible(built, grp_tuple, time_limit=time_limit):
                drop_one_restores.append(fname)

        # 2. Isolate-family checks: is (one_hot + F) alone feasible?
        all_groups = {g for _, tup in families for g in tup}
        individually_infeasible = []
        for fname, grp_tuple in families:
            other = tuple(sorted(all_groups - set(grp_tuple)))
            if not _check_subset_feasible(built, other, time_limit=time_limit):
                individually_infeasible.append(fname)
    else:
        individually_infeasible = ["inventory"]

    # 3. Joint Phase-I minimal normalized slack MILP (diagnostic_only=True)
    # Continuous slacks: 0=s_budgets, 1=s_inventory, 2=s_pm, 3=s_bev, 4=s_co2, 5=s_pg_lo, 6=s_pg_hi
    n_slacks = 7
    n_rows = built.n_constraints
    s_rows: List[int] = []
    s_cols: List[int] = []
    s_vals: List[float] = []

    u_scale = float(opt_cfg.scaling.unit_scale)
    p_scale = float(opt_cfg.scaling.price_gap_scale)
    pm_ref = max(1.0, float(np.sum(np.abs(built.c))))
    mkt_unit_ref = max(1.0, u_scale * float(np.sum(limits.product_inventory)) / max(1, built.n_markets))
    co2_ref = max(1.0, u_scale * float(limits.fleet_co2_cap) * float(np.sum(limits.product_inventory)))

    # Price gap slack requires splitting bilateral lb <= Ax <= ub into separate >= lb - s_lo and <= ub + s_hi
    # whenever price_gap rows exist; simply augment those rows cleanly by duplicating price_gap rows!
    pg_indices = [idx for idx, g in enumerate(built.constraint_groups) if g == "price_gap"]
    non_pg_mask = np.array([g != "price_gap" for g in built.constraint_groups], dtype=bool)
    A_base = built.A[non_pg_mask, :]
    lb_base = built.lb[non_pg_mask]
    ub_base = built.ub[non_pg_mask]
    groups_base = [g for g in built.constraint_groups if g != "price_gap"]

    for r_idx, g in enumerate(groups_base):
        if g in ("global_budget", "market_budget", "segment_budget"):
            s_rows.append(r_idx)
            s_cols.append(0)
            s_vals.append(-max(1e-3, abs(float(ub_base[r_idx]))))
        elif g == "product_inventory":
            s_rows.append(r_idx)
            s_cols.append(1)
            s_vals.append(-max(1e-3, abs(float(ub_base[r_idx]))))
        elif g == "portfolio_margin":
            s_rows.append(r_idx)
            s_cols.append(2)
            s_vals.append(pm_ref)
        elif g == "bev_floor":
            s_rows.append(r_idx)
            s_cols.append(3)
            s_vals.append(mkt_unit_ref)
        elif g == "fleet_co2":
            s_rows.append(r_idx)
            s_cols.append(4)
            s_vals.append(-co2_ref)

    if len(pg_indices) > 0:
        A_pg = built.A[pg_indices, :]
        lb_pg = built.lb[pg_indices]
        ub_pg = built.ub[pg_indices]
        n_pg = len(pg_indices)
        pg_width_ref = max(1.0, p_scale * float(np.median(np.maximum(1.0, (ub_pg - lb_pg) / max(1e-12, p_scale)))))

        from scipy.sparse import vstack
        A_aug_left = vstack([A_base, A_pg, A_pg], format="csc")
        lb_aug = np.concatenate([lb_base, lb_pg, np.full(n_pg, -np.inf)])
        ub_aug = np.concatenate([ub_base, np.full(n_pg, np.inf), ub_pg])
        base_n = A_base.shape[0]
        for k_pg in range(n_pg):
            # Lower bound >= lb_pg - width * s_pg_lo  => row + width * s_pg_lo >= lb_pg
            s_rows.append(base_n + k_pg)
            s_cols.append(5)
            s_vals.append(pg_width_ref)
            # Upper bound <= ub_pg + width * s_pg_hi  => row - width * s_pg_hi <= ub_pg
            s_rows.append(base_n + n_pg + k_pg)
            s_cols.append(6)
            s_vals.append(-pg_width_ref)
    else:
        A_aug_left = A_base
        lb_aug = lb_base
        ub_aug = ub_base

    S_mat = csc_matrix((s_vals, (s_rows, s_cols)), shape=(A_aug_left.shape[0], n_slacks))
    A_slack = hstack([A_aug_left, S_mat], format="csc")
    c_slack = np.concatenate([np.zeros(built.n_vars, dtype=float), np.ones(n_slacks, dtype=float)])
    int_slack = np.concatenate([built.integrality, np.zeros(n_slacks, dtype=int)])
    v_lb = np.concatenate([built.var_lb, np.zeros(n_slacks, dtype=float)])
    v_ub = np.concatenate([built.var_ub, np.full(n_slacks, np.inf)])

    res_s = milp(
        c=c_slack,
        integrality=int_slack,
        bounds=Bounds(v_lb, v_ub),
        constraints=LinearConstraint(A_slack, lb_aug, ub_aug),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-2, "presolve": True},
    )

    if res_s.x is not None:
        slacks = res_s.x[-n_slacks:]
        s_bud, s_inv, s_pm, s_bev, s_co2, s_pg_lo, s_pg_hi = [float(v) for v in slacks]
        s_pg = s_pg_lo + s_pg_hi
        active_slack_fams = []
        if s_bud > 1e-6:
            active_slack_fams.append("budgets")
        if s_inv > 1e-6:
            active_slack_fams.append("inventory")
        if s_pm > 1e-6:
            active_slack_fams.append("portfolio_margin")
        if s_bev > 1e-6:
            active_slack_fams.append("bev_floor")
        if s_co2 > 1e-6:
            active_slack_fams.append("fleet_co2")
        if s_pg > 1e-6:
            active_slack_fams.append("price_gap")
    else:
        s_bud = s_inv = s_pm = s_bev = s_co2 = s_pg = float("nan")
        active_slack_fams = ["slack_solve_failed"]

    return {
        **cert,
        "slack_status": int(res_s.status),
        "drop_one_restores_families": "|".join(drop_one_restores),
        "individually_infeasible_families": "|".join(individually_infeasible),
        "joint_slack_active_families": "|".join(active_slack_fams),
        "slack_budgets_rel": s_bud,
        "slack_inventory_rel": s_inv,
        "slack_portfolio_margin_norm": s_pm,
        "slack_bev_floor_norm": s_bev,
        "slack_fleet_co2_rel": s_co2,
        "slack_price_gap_norm": s_pg,
    }
