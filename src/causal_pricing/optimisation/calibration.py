"""Accessible business-constraint calibration (Loose, Moderate, Tight regimes)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_pricing.config import OptimizationConfig, RegimeId
from causal_pricing.forecasting.readiness import AccessibleCalibrationInputs


@dataclass(frozen=True)
class CalibratedConstraints:
    """Identical unscaled RHS business-constraint limits shared by all policies and oracles."""

    regime: RegimeId
    cal_start_week: int
    cal_end_week: int
    global_budget: float               # EUR
    market_budgets: np.ndarray         # (n_m,) EUR
    segment_budgets: np.ndarray        # (n_s,) EUR (ordered by segment_id 1..n_s)
    product_inventory: np.ndarray      # (n_p,) units
    bev_share_floors: np.ndarray       # (n_m,) dimensionless share in [0, 1]
    fleet_co2_cap: float               # g CO2 / km
    unit_margin_min_ratio: float
    portfolio_margin_floor: float


def calibrate_business_constraints(
    calibration: AccessibleCalibrationInputs,
    opt_cfg: OptimizationConfig,
    regime: RegimeId,
) -> CalibratedConstraints:
    """Derive L/M/T constraint limits strictly from accessible historical sales Q^obs,cal.

    Never reads GroundTruth or policy identities; emits identical limits for P1/P2/P3,
    fixed references, and oracles.
    """
    mult = opt_cfg.regimes[regime]

    mkt_cal = calibration.market_cal.sort_values("market_id").reset_index(drop=True)
    seg_cal = calibration.segment_cal.sort_values("segment_id").reset_index(drop=True)
    prod_cal = calibration.product_cal.sort_values("product_id").reset_index(drop=True)

    global_budget = float(mult.global_budget_mult * calibration.global_revenue_cal)
    market_budgets = (mult.market_budget_mult * mkt_cal["r_obs_cal_m"].to_numpy(dtype=float)).astype(float)
    segment_budgets = (mult.segment_budget_mult * seg_cal["r_obs_cal_s"].to_numpy(dtype=float)).astype(float)
    product_inventory = (mult.inventory_mult * prod_cal["q_obs_cal_i"].to_numpy(dtype=float)).astype(float)
    bev_share_floors = np.minimum(
        1.0, mult.bev_share_mult * mkt_cal["s_bev_obs_cal_m"].to_numpy(dtype=float)
    ).astype(float)
    fleet_co2_cap = float(mult.co2_cap_mult * calibration.fleet_co2_obs_cal)

    return CalibratedConstraints(
        regime=regime,
        cal_start_week=int(calibration.cal_start_week),
        cal_end_week=int(calibration.cal_end_week),
        global_budget=global_budget,
        market_budgets=market_budgets,
        segment_budgets=segment_budgets,
        product_inventory=product_inventory,
        bev_share_floors=bev_share_floors,
        fleet_co2_cap=fleet_co2_cap,
        unit_margin_min_ratio=float(opt_cfg.unit_margin_min_ratio),
        portfolio_margin_floor=float(opt_cfg.portfolio_margin_floor),
    )
