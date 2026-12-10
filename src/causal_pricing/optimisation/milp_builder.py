"""Sparse CSC matrix builders for Basic and Coupled MILP discount formulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.sparse import csc_matrix

from causal_pricing.config import FormulationId, OptimizationConfig, PolicyModeId
from causal_pricing.forecasting.readiness import OptimisationPolicyInputs
from causal_pricing.optimisation.calibration import CalibratedConstraints
from causal_pricing.optimisation.coefficients import (
    DiscountCoefficientGrid,
    compute_discount_coefficient_grid,
)
from causal_pricing.optimisation.contracts import (
    PolicyElasticityVectors,
    extract_policy_elasticities,
    validate_optimisation_inputs,
)


@dataclass(frozen=True)
class BuiltMILP:
    """Complete sparse SciPy/HiGHS MILP representation and metadata."""

    formulation: FormulationId
    policy_mode: PolicyModeId
    regime: str
    n_products: int
    n_markets: int
    n_segments: int
    n_tiers: int
    n_vars: int
    n_constraints: int
    nnz: int
    c: np.ndarray                          # (n_vars,) minimization objective = -scaled_profit
    integrality: np.ndarray                # (n_vars,) ones
    var_lb: np.ndarray                     # (n_vars,) 0.0
    var_ub: np.ndarray                     # (n_vars,) 1.0 if eligible else 0.0
    A: csc_matrix                          # (n_constraints, n_vars)
    lb: np.ndarray                         # (n_constraints,) scaled lower bounds
    ub: np.ndarray                         # (n_constraints,) scaled upper bounds
    constraint_names: Tuple[str, ...]
    constraint_groups: Tuple[str, ...]
    coeffs: DiscountCoefficientGrid
    elasticities: PolicyElasticityVectors
    limits: CalibratedConstraints


def build_milp_from_components(
    inputs: OptimisationPolicyInputs,
    coeffs: DiscountCoefficientGrid,
    elasticities: PolicyElasticityVectors,
    limits: CalibratedConstraints,
    formulation: FormulationId,
    opt_cfg: OptimizationConfig,
) -> BuiltMILP:
    """Assemble sparse CSC linear constraint matrix for Basic or Coupled MILP."""
    n_p = coeffs.n_products
    n_m = coeffs.n_markets
    n_s = coeffs.n_segments
    n_k = coeffs.n_tiers
    n_vars = n_p * n_m * n_k

    m_scale = float(opt_cfg.scaling.monetary_scale)
    u_scale = float(opt_cfg.scaling.unit_scale)
    p_scale = float(opt_cfg.scaling.price_gap_scale)

    # Objective: maximize sum(obj_profit * z) <=> minimize (-m_scale * obj_profit)^T z
    c_vec = -(m_scale * coeffs.obj_profit.ravel())
    integrality = np.ones(n_vars, dtype=int)
    var_lb = np.zeros(n_vars, dtype=float)
    var_ub = np.where(coeffs.margin_eligible.ravel(), 1.0, 0.0)

    # Helper arrays to map (i, m, k) -> linear column index
    idx_grid = np.arange(n_vars, dtype=int).reshape(n_p, n_m, n_k)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    data_list: List[np.ndarray] = []
    lb_list: List[float] = []
    ub_list: List[float] = []
    names: List[str] = []
    groups: List[str] = []
    row_cursor = 0

    def _add_block(
        r_idx: np.ndarray,
        c_idx: np.ndarray,
        vals: np.ndarray,
        row_lbs: np.ndarray,
        row_ubs: np.ndarray,
        row_names: List[str],
        group_name: str,
    ) -> None:
        nonlocal row_cursor
        n_rows = len(row_names)
        if n_rows == 0:
            return
        rows_list.append(r_idx + row_cursor)
        cols_list.append(c_idx)
        data_list.append(vals)
        lb_list.extend(row_lbs.tolist())
        ub_list.extend(row_ubs.tolist())
        names.extend(row_names)
        groups.extend([group_name] * n_rows)
        row_cursor += n_rows

    # 1. Exactly-one-discount per (i, m): sum_k z_imk == 1  [N_p * N_m rows]
    n_pairs = n_p * n_m
    r_oh = np.repeat(np.arange(n_pairs, dtype=int), n_k)
    c_oh = idx_grid.ravel()
    v_oh = np.ones(n_vars, dtype=float)
    _add_block(
        r_oh, c_oh, v_oh,
        np.ones(n_pairs, dtype=float),
        np.ones(n_pairs, dtype=float),
        [f"one_hot_p{i}_m{m}" for i in range(n_p) for m in range(n_m)],
        "one_hot",
    )

    # 2. Global Discount Budget: m_scale * sum_{i,m,k} spend_imk z_imk <= m_scale * B_global
    _add_block(
        np.zeros(n_vars, dtype=int),
        idx_grid.ravel(),
        (m_scale * coeffs.budget_spend.ravel()),
        np.array([-np.inf]),
        np.array([m_scale * limits.global_budget]),
        ["global_budget"],
        "global_budget",
    )

    # 3. Market Discount Budgets [N_m rows]
    r_mkt = np.broadcast_to(np.arange(n_m, dtype=int)[None, :, None], (n_p, n_m, n_k)).ravel()
    _add_block(
        r_mkt,
        idx_grid.ravel(),
        (m_scale * coeffs.budget_spend.ravel()),
        np.full(n_m, -np.inf),
        m_scale * limits.market_budgets,
        [f"market_budget_m{m}" for m in range(n_m)],
        "market_budget",
    )

    # 4. Segment Discount Budgets [N_s rows]
    r_seg = np.broadcast_to((coeffs.product_segments - 1)[:, None, None], (n_p, n_m, n_k)).ravel()
    _add_block(
        r_seg,
        idx_grid.ravel(),
        (m_scale * coeffs.budget_spend.ravel()),
        np.full(n_s, -np.inf),
        m_scale * limits.segment_budgets,
        [f"segment_budget_s{s}" for s in range(1, n_s + 1)],
        "segment_budget",
    )

    # 5. Global Product Inventory Caps [N_p rows]
    r_inv = np.broadcast_to(np.arange(n_p, dtype=int)[:, None, None], (n_p, n_m, n_k)).ravel()
    _add_block(
        r_inv,
        idx_grid.ravel(),
        (u_scale * coeffs.inventory_units.ravel()),
        np.full(n_p, -np.inf),
        u_scale * limits.product_inventory,
        [f"product_inventory_p{i}" for i in range(n_p)],
        "product_inventory",
    )

    # 6. Portfolio Margin Ratio Floor (>= 0) [1 row]
    _add_block(
        np.zeros(n_vars, dtype=int),
        idx_grid.ravel(),
        (m_scale * coeffs.portfolio_margin_lhs.ravel()),
        np.array([0.0]),
        np.array([np.inf]),
        ["portfolio_margin_floor"],
        "portfolio_margin",
    )

    if formulation == "Coupled":
        # 7. Market BEV Share Floors (>= 0) [N_m rows]
        _add_block(
            r_mkt,
            idx_grid.ravel(),
            (u_scale * coeffs.bev_mix_lhs.ravel()),
            np.zeros(n_m, dtype=float),
            np.full(n_m, np.inf),
            [f"market_bev_floor_m{m}" for m in range(n_m)],
            "bev_floor",
        )

        # 8. Fleet Sales-Weighted CO2 Cap (<= 0) [1 row]
        _add_block(
            np.zeros(n_vars, dtype=int),
            idx_grid.ravel(),
            (u_scale * coeffs.fleet_co2_lhs.ravel()),
            np.array([-np.inf]),
            np.array([0.0]),
            ["fleet_co2_cap"],
            "fleet_co2",
        )

        # 9. Pairwise Related-Model Trim Price Gaps: delta_min <= p_{i2,m} - p_{i1,m} <= delta_max
        pairs_df = inputs.related_pairs_df.sort_values("pair_id").reset_index(drop=True)
        n_pairs_rel = len(pairs_df)
        if n_pairs_rel > 0:
            r_pg_list: List[int] = []
            c_pg_list: List[int] = []
            v_pg_list: List[float] = []
            lb_pg: List[float] = []
            ub_pg: List[float] = []
            pg_names: List[str] = []
            pg_row = 0
            for _, prow in pairs_df.iterrows():
                pid = int(prow["pair_id"])
                i_base = int(prow["base_product_id"])
                i_high = int(prow["high_product_id"])
                d_min = float(prow["delta_min"])
                d_max = float(prow["delta_max"])
                for m in range(n_m):
                    c_high = idx_grid[i_high, m, :]
                    c_base = idx_grid[i_base, m, :]
                    v_high = p_scale * coeffs.effective_price[i_high, m, :]
                    v_base = -p_scale * coeffs.effective_price[i_base, m, :]
                    r_pg_list.extend([pg_row] * (2 * n_k))
                    c_pg_list.extend(c_high.tolist() + c_base.tolist())
                    v_pg_list.extend(v_high.tolist() + v_base.tolist())
                    lb_pg.append(p_scale * d_min)
                    ub_pg.append(p_scale * d_max)
                    pg_names.append(f"price_gap_pair{pid}_m{m}")
                    pg_row += 1
            _add_block(
                np.asarray(r_pg_list, dtype=int),
                np.asarray(c_pg_list, dtype=int),
                np.asarray(v_pg_list, dtype=float),
                np.asarray(lb_pg, dtype=float),
                np.asarray(ub_pg, dtype=float),
                pg_names,
                "price_gap",
            )

    all_r = np.concatenate(rows_list)
    all_c = np.concatenate(cols_list)
    all_v = np.concatenate(data_list)
    A = csc_matrix((all_v, (all_r, all_c)), shape=(row_cursor, n_vars))
    lb = np.asarray(lb_list, dtype=float)
    ub = np.asarray(ub_list, dtype=float)

    return BuiltMILP(
        formulation=formulation,
        policy_mode=elasticities.policy_mode,
        regime=limits.regime,
        n_products=n_p,
        n_markets=n_m,
        n_segments=n_s,
        n_tiers=n_k,
        n_vars=n_vars,
        n_constraints=row_cursor,
        nnz=int(A.nnz),
        c=c_vec,
        integrality=integrality,
        var_lb=var_lb,
        var_ub=var_ub,
        A=A,
        lb=lb,
        ub=ub,
        constraint_names=tuple(names),
        constraint_groups=tuple(groups),
        coeffs=coeffs,
        elasticities=elasticities,
        limits=limits,
    )


def build_milp(
    inputs: OptimisationPolicyInputs,
    limits: CalibratedConstraints,
    formulation: FormulationId,
    policy_mode: PolicyModeId,
    opt_cfg: OptimizationConfig,
    econ_bounds,
) -> BuiltMILP:
    """Validate inputs, extract policy elasticities, compute coefficients, and build sparse MILP."""
    validate_optimisation_inputs(inputs, opt_cfg)
    elasticities = extract_policy_elasticities(inputs, policy_mode, opt_cfg, econ_bounds)
    coeffs = compute_discount_coefficient_grid(inputs, elasticities, limits, opt_cfg)
    return build_milp_from_components(inputs, coeffs, elasticities, limits, formulation, opt_cfg)


def build_basic_milp(
    inputs: OptimisationPolicyInputs,
    limits: CalibratedConstraints,
    policy_mode: PolicyModeId,
    opt_cfg: OptimizationConfig,
    econ_bounds,
) -> BuiltMILP:
    """Build less-coupled Basic MILP."""
    return build_milp(inputs, limits, "Basic", policy_mode, opt_cfg, econ_bounds)


def build_coupled_milp(
    inputs: OptimisationPolicyInputs,
    limits: CalibratedConstraints,
    policy_mode: PolicyModeId,
    opt_cfg: OptimizationConfig,
    econ_bounds,
) -> BuiltMILP:
    """Build full Coupled MILP."""
    return build_milp(inputs, limits, "Coupled", policy_mode, opt_cfg, econ_bounds)
