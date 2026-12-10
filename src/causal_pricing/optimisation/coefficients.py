"""Discount-option demand, revenue, profit, spend, emissions, and robust endpoint arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_pricing.config import OptimizationConfig
from causal_pricing.forecasting.readiness import OptimisationPolicyInputs
from causal_pricing.optimisation.calibration import CalibratedConstraints
from causal_pricing.optimisation.contracts import PolicyElasticityVectors


@dataclass(frozen=True)
class DiscountCoefficientGrid:
    """Deterministic (n_p, n_m, n_k) coefficient tensors at a point or robust box."""

    n_products: int
    n_markets: int
    n_segments: int
    n_tiers: int
    discount_grid: np.ndarray          # (n_k,)
    product_segments: np.ndarray       # (n_p,) 1..n_s
    is_bev_product: np.ndarray         # (n_p,) float in {0.0, 1.0}
    co2_g_km: np.ndarray               # (n_p,)
    list_price: np.ndarray             # (n_p,)
    unit_cost: np.ndarray              # (n_p,)
    mu0_quarterly: np.ndarray          # (n_p, n_m)
    effective_price: np.ndarray        # (n_p, n_m, n_k)
    unit_margin: np.ndarray            # (n_p, n_m, n_k)
    margin_eligible: np.ndarray        # (n_p, n_m, n_k) bool
    # Demand tensors: identical (q_low == q_high == q_nominal) for P1/P2;
    # q_low (at eps_U) <= q_high (at eps_L) for P3 interval robustness.
    q_low: np.ndarray                  # (n_p, n_m, n_k)
    q_high: np.ndarray                 # (n_p, n_m, n_k)
    q_nominal: np.ndarray              # (n_p, n_m, n_k)
    # Objective & constraint worst-case tensors under registered policy
    obj_profit: np.ndarray             # (n_p, n_m, n_k) worst-case contribution profit
    budget_spend: np.ndarray           # (n_p, n_m, n_k) worst-case discount spend
    inventory_units: np.ndarray        # (n_p, n_m, n_k) worst-case unit consumption
    portfolio_margin_lhs: np.ndarray   # (n_p, n_m, n_k) inner-approx >= 0 terms
    bev_mix_lhs: np.ndarray            # (n_p, n_m, n_k) inner-approx >= 0 terms
    fleet_co2_lhs: np.ndarray          # (n_p, n_m, n_k) inner-approx <= 0 terms


def compute_discount_coefficient_grid(
    inputs: OptimisationPolicyInputs,
    elasticities: PolicyElasticityVectors,
    limits: CalibratedConstraints,
    opt_cfg: OptimizationConfig,
) -> DiscountCoefficientGrid:
    """Compute exact product-market-discount coefficients and P3 signed endpoints without rounding."""
    pm = inputs.product_market_df.sort_values(["product_id", "market_id"]).reset_index(drop=True)
    n_p = int(pm["product_id"].nunique())
    n_m = int(pm["market_id"].nunique())
    n_s = int(len(elasticities.segment_ids))
    d_grid = np.asarray(inputs.discount_grid, dtype=float)
    n_k = len(d_grid)

    pm_p0 = pm["list_price"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    pm_c0 = pm["unit_cost"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    pm_seg = pm["segment_id"].to_numpy(dtype=int).reshape(n_p, n_m)[:, 0]
    pm_co2 = pm["co2_g_km"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    pm_bev = (pm["powertrain"].to_numpy().reshape(n_p, n_m)[:, 0] == "BEV").astype(float)
    mu0 = pm["mu0_hat_quarterly"].to_numpy(dtype=float).reshape(n_p, n_m)

    # Effective selling prices and unit contribution margins across K tiers
    one_minus_d = (1.0 - d_grid)[None, None, :]
    p_eff = np.broadcast_to(pm_p0[:, None, None] * one_minus_d, (n_p, n_m, n_k)).copy()
    m_unit = np.broadcast_to(p_eff - pm_c0[:, None, None], (n_p, n_m, n_k)).copy()
    eligible = m_unit >= (float(opt_cfg.unit_margin_min_ratio) * pm_p0[:, None, None] - 1e-12)

    # Map segment elasticities (index segment_id - 1) to each product i
    seg_idx = pm_seg - 1
    eps_act = elasticities.active_point_elasticity[seg_idx][:, None, None]
    eps_low = elasticities.robust_low_elasticity[seg_idx][:, None, None]    # more negative -> higher q on d>0
    eps_high = elasticities.robust_high_elasticity[seg_idx][:, None, None]  # less negative -> lower q on d>0

    # Because d_k in [0, 1) implies ln(1-d_k) <= 0:
    #   q_low  = mu0 * (1 - d_k)^eps_U  <=  q_high = mu0 * (1 - d_k)^eps_L
    q_nom = mu0[:, :, None] * np.power(one_minus_d, eps_act)
    q_low = mu0[:, :, None] * np.power(one_minus_d, eps_high)
    q_high = mu0[:, :, None] * np.power(one_minus_d, eps_low)

    if np.any(q_low > q_high + 1e-9):
        raise AssertionError("Signed elasticity monotonicity violated: q_low > q_high")

    # 1. Objective worst-case profit: min over [q_low, q_high]
    obj_profit = np.where(m_unit >= 0.0, m_unit * q_low, m_unit * q_high)

    # 2. Discount budgets (d_k * P_i^0 >= 0) & Inventory (+1 > 0): max over [q_low, q_high] -> q_high
    spend_coeff = d_grid[None, None, :] * pm_p0[:, None, None]
    budget_spend = spend_coeff * q_high
    inventory_units = q_high.copy()

    # 3. Portfolio Margin Floor (>= 0 mixed-sign inner approximation):
    #    a_pm = m_imk - rho_min * p_imk; a_pm >= 0 -> q_low, a_pm < 0 -> q_high
    a_pm = m_unit - float(limits.portfolio_margin_floor) * p_eff
    portfolio_margin_lhs = np.where(a_pm >= 0.0, a_pm * q_low, a_pm * q_high)

    # 4. Market BEV Share Floor (>= 0 mixed-sign inner approximation):
    #    a_bev = I(BEV)_i - rho_bev_m; a_bev >= 0 -> q_low, a_bev < 0 -> q_high
    a_bev = pm_bev[:, None, None] - limits.bev_share_floors[None, :, None]
    bev_mix_lhs = np.where(a_bev >= 0.0, a_bev * q_low, a_bev * q_high)

    # 5. Fleet CO2 Cap (<= 0 mixed-sign inner approximation):
    #    a_co2 = e_i - e_target; max <= 0 -> a_co2 >= 0 -> q_high, a_co2 < 0 -> q_low
    a_co2 = np.broadcast_to((pm_co2 - limits.fleet_co2_cap)[:, None, None], (n_p, n_m, n_k))
    fleet_co2_lhs = np.where(a_co2 >= 0.0, a_co2 * q_high, a_co2 * q_low)

    return DiscountCoefficientGrid(
        n_products=n_p,
        n_markets=n_m,
        n_segments=n_s,
        n_tiers=n_k,
        discount_grid=d_grid,
        product_segments=pm_seg,
        is_bev_product=pm_bev,
        co2_g_km=pm_co2,
        list_price=pm_p0,
        unit_cost=pm_c0,
        mu0_quarterly=mu0,
        effective_price=p_eff,
        unit_margin=m_unit,
        margin_eligible=eligible,
        q_low=q_low,
        q_high=q_high,
        q_nominal=q_nom,
        obj_profit=obj_profit,
        budget_spend=budget_spend,
        inventory_units=inventory_units,
        portfolio_margin_lhs=portfolio_margin_lhs,
        bev_mix_lhs=bev_mix_lhs,
        fleet_co2_lhs=fleet_co2_lhs,
    )
