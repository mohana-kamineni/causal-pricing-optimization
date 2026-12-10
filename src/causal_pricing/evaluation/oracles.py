"""Evaluation-only Heterogeneous Oracle, Segment Oracle, and Controlled-Track input builders.

Information Set Documentation:
- Evaluation-only: reads bundle.ground_truth (weekly true_mu0, weekly heterogeneous
  beta_imw, segment_estimands theta_ape_hist, future_quarterly_counterfactuals).
- Strictly isolated from src/causal_pricing/optimisation/ and operational forecasting.
- Both oracles share identical accessible CalibratedConstraints RHS limits derived
  solely from historical W_cal sales (bundle.historical).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Mapping, Optional

import numpy as np
import pandas as pd

from causal_pricing.config import (
    DGPConfig,
    EconomicBoundsConfig,
    FormulationId,
    OptimizationConfig,
)
from causal_pricing.dgp.boundaries import GeneratedDatasetBundle
from causal_pricing.estimation.inference import SegmentEstimate
from causal_pricing.forecasting.readiness import (
    AccessibleCalibrationInputs,
    OptimisationPolicyInputs,
    build_segment_elasticity_contract_table,
    compute_accessible_calibration_inputs,
)
from causal_pricing.optimisation.calibration import CalibratedConstraints
from causal_pricing.optimisation.coefficients import (
    DiscountCoefficientGrid,
    compute_discount_coefficient_grid,
)
from causal_pricing.optimisation.contracts import PolicyElasticityVectors
from causal_pricing.optimisation.milp_builder import BuiltMILP, build_milp_from_components
from causal_pricing.optimisation.solver import SolveMILPResult, solve_milp


@dataclass(frozen=True)
class OracleSolveOutput:
    """Complete oracle coefficient grid, built MILP, HiGHS solve output, and reference info."""

    oracle_type: Literal["oracle_het", "oracle_seg"]
    formulation: FormulationId
    regime: str
    built: BuiltMILP
    solve_result: SolveMILPResult
    true_mu0_quarterly: np.ndarray            # (n_p, n_m)
    segment_theta_ape: np.ndarray             # (n_s,)
    weekly_counterfactual_max_diff: float


@dataclass(frozen=True)
class _RelatedPairsRef:
    """Minimal structural wrapper supplying related_pairs_df to build_milp_from_components."""

    related_pairs_df: pd.DataFrame


def _extract_true_quarterly_mu0(bundle: GeneratedDatasetBundle) -> tuple[np.ndarray, pd.DataFrame]:
    """Sum weekly true_mu0 over Q* strictly from ground_truth.future_weekly_truth."""
    wt = bundle.ground_truth.future_weekly_truth
    q_df = (
        wt.groupby(["product_id", "market_id", "segment_id"], as_index=False)["true_mu0"]
        .sum()
        .rename(columns={"true_mu0": "true_mu0_quarterly"})
        .sort_values(["product_id", "market_id"])
        .reset_index(drop=True)
    )
    n_p = int(bundle.catalog.products["product_id"].nunique())
    n_m = int(bundle.catalog.markets["market_id"].nunique())
    mu0_q = q_df["true_mu0_quarterly"].to_numpy(dtype=float).reshape(n_p, n_m)
    return mu0_q, q_df


def _extract_segment_theta_ape(bundle: GeneratedDatasetBundle) -> np.ndarray:
    """Return segment-level structural APE elasticities (theta_ape_hist) sorted by segment_id."""
    seg_est = bundle.ground_truth.segment_estimands.sort_values("segment_id").reset_index(drop=True)
    return seg_est["theta_ape_hist"].to_numpy(dtype=float)


def build_controlled_policy_inputs(
    dgp_cfg: DGPConfig,
    econ_bounds: EconomicBoundsConfig,
    bundle: GeneratedDatasetBundle,
    policy_estimates: Mapping[int, SegmentEstimate],
    calibration: Optional[AccessibleCalibrationInputs] = None,
) -> OptimisationPolicyInputs:
    """Build Controlled-Track OptimisationPolicyInputs (true_mu0_quarterly + estimated elasticities).

    Note: mu0_hat_quarterly carries true_mu0_quarterly purely as the registered Controlled
    evaluation track input; calibration still derives strictly from accessible historical W_cal.
    """
    cal = (
        calibration
        if calibration is not None
        else compute_accessible_calibration_inputs(
            bundle.historical, bundle.catalog, t_plan=bundle.future_planning.t_plan
        )
    )
    _, q_true_df = _extract_true_quarterly_mu0(bundle)

    prods = bundle.catalog.products.copy()
    prods["contribution_margin_d0"] = prods["list_price"] - prods["unit_cost"]
    mkts = bundle.catalog.markets[["market_id"]].copy()
    prods["_key"] = 1
    mkts["_key"] = 1
    pm_base = prods.merge(mkts, on="_key").drop(columns=["_key"])

    pm_df = (
        pm_base.merge(
            q_true_df.rename(columns={"true_mu0_quarterly": "mu0_hat_quarterly"}),
            on=["product_id", "market_id", "segment_id"],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            cal.product_market_cal[["product_id", "market_id", "q_obs_cal_im", "r_obs_cal_im"]],
            on=["product_id", "market_id"],
            how="inner",
            validate="one_to_one",
        )
        .sort_values(["product_id", "market_id"])
        .reset_index(drop=True)
    )

    seg_df = build_segment_elasticity_contract_table(policy_estimates, bundle.catalog, econ_bounds)

    d_rows = []
    for _, prow in prods.sort_values("product_id").iterrows():
        p0 = float(prow["list_price"])
        c0 = float(prow["unit_cost"])
        for k, d_k in enumerate(bundle.catalog.discount_grid):
            eff_p = p0 * (1.0 - float(d_k))
            margin = eff_p - c0
            d_rows.append(
                {
                    "product_id": int(prow["product_id"]),
                    "segment_id": int(prow["segment_id"]),
                    "tier_k": int(k),
                    "discount_rate": float(d_k),
                    "effective_price": eff_p,
                    "unit_margin": margin,
                    "margin_eligible_8pct": bool(margin >= 0.08 * p0 - 1e-12),
                }
            )

    return OptimisationPolicyInputs(
        config_tier=dgp_cfg.config_tier,
        scenario_id=bundle.scenario_id,
        replication_id=int(bundle.replication_id),
        track_name="controlled",
        estimator_source=next(iter(policy_estimates.values())).estimator_name,
        t_hist=int(bundle.historical.t_hist),
        t_plan=int(bundle.future_planning.t_plan),
        plan_start=int(bundle.historical.t_hist + 1),
        plan_end=int(bundle.historical.t_hist + bundle.future_planning.t_plan),
        discount_grid=tuple(bundle.catalog.discount_grid),
        product_market_df=pm_df[
            [
                "product_id",
                "market_id",
                "segment_id",
                "segment_name",
                "list_price",
                "unit_cost",
                "baseline_margin_ratio",
                "contribution_margin_d0",
                "powertrain",
                "co2_g_km",
                "prod_ev_score",
                "mu0_hat_quarterly",
                "q_obs_cal_im",
                "r_obs_cal_im",
            ]
        ],
        segment_elasticity_df=seg_df,
        related_pairs_df=bundle.catalog.related_pairs.sort_values("pair_id").reset_index(drop=True),
        discount_options_df=pd.DataFrame(d_rows),
        calibration=cal,
    )


def solve_heterogeneous_oracle(
    bundle: GeneratedDatasetBundle,
    limits: CalibratedConstraints,
    formulation: FormulationId,
    opt_cfg: OptimizationConfig,
    econ_bounds: EconomicBoundsConfig,
) -> OracleSolveOutput:
    """Solve exact Heterogeneous Structural Oracle (z^oracle, het) over weekly true demand.

    Computes q_{imk}^{het} = sum_{w in Q*} true_mu0_{imw} * (1 - d_k)^{beta_{imw}} directly
    from weekly truth without averaging beta_{imw}, and verifies agreement with stored counterfactuals.
    """
    prods = bundle.catalog.products.sort_values("product_id").reset_index(drop=True)
    n_p = len(prods)
    n_m = int(bundle.catalog.markets["market_id"].nunique())
    d_grid = np.asarray(bundle.catalog.discount_grid, dtype=float)
    n_k = len(d_grid)
    t_plan = int(bundle.future_planning.t_plan)

    wt = bundle.ground_truth.future_weekly_truth.sort_values(
        ["product_id", "market_id", "week"]
    ).reset_index(drop=True)
    mu0_weekly = wt["true_mu0"].to_numpy(dtype=float).reshape(n_p, n_m, t_plan)
    beta_weekly = wt["beta_imw"].to_numpy(dtype=float).reshape(n_p, n_m, t_plan)

    # Exact weekly summation (never approximated via mean beta)
    one_minus_d = (1.0 - d_grid)[None, None, None, :]
    q_het = np.sum(mu0_weekly[:, :, :, None] * np.power(one_minus_d, beta_weekly[:, :, :, None]), axis=2)

    # Cross-check against simulator stored future_quarterly_counterfactuals
    cf = bundle.ground_truth.future_quarterly_counterfactuals.sort_values(
        ["product_id", "market_id", "tier_k"]
    ).reset_index(drop=True)
    q_cf = cf["q_true_expected"].to_numpy(dtype=float).reshape(n_p, n_m, n_k)
    max_cf_diff = float(np.max(np.abs(q_het - q_cf)))
    if max_cf_diff > 1e-8:
        raise AssertionError(f"Heterogeneous weekly-sum mismatch vs counterfactuals: {max_cf_diff}")

    p0 = prods["list_price"].to_numpy(dtype=float)
    c0 = prods["unit_cost"].to_numpy(dtype=float)
    seg = prods["segment_id"].to_numpy(dtype=int)
    co2 = prods["co2_g_km"].to_numpy(dtype=float)
    is_bev = (prods["powertrain"].to_numpy() == "BEV").astype(float)
    mu0_q = np.sum(mu0_weekly, axis=2)

    p_eff = np.broadcast_to(p0[:, None, None] * (1.0 - d_grid)[None, None, :], (n_p, n_m, n_k)).copy()
    m_unit = np.broadcast_to(p_eff - c0[:, None, None], (n_p, n_m, n_k)).copy()
    eligible = m_unit >= (float(opt_cfg.unit_margin_min_ratio) * p0[:, None, None] - 1e-12)

    obj_profit = m_unit * q_het
    budget_spend = (d_grid[None, None, :] * p0[:, None, None]) * q_het
    inventory_units = q_het.copy()
    portfolio_margin_lhs = (m_unit - float(limits.portfolio_margin_floor) * p_eff) * q_het
    bev_mix_lhs = (is_bev[:, None, None] - limits.bev_share_floors[None, :, None]) * q_het
    fleet_co2_lhs = (co2[:, None, None] - float(limits.fleet_co2_cap)) * q_het

    theta_ape = _extract_segment_theta_ape(bundle)
    seg_ids = bundle.ground_truth.segment_estimands.sort_values("segment_id")["segment_id"].to_numpy(dtype=int)
    n_s = len(seg_ids)

    coeffs = DiscountCoefficientGrid(
        n_products=n_p,
        n_markets=n_m,
        n_segments=n_s,
        n_tiers=n_k,
        discount_grid=d_grid,
        product_segments=seg,
        is_bev_product=is_bev,
        co2_g_km=co2,
        list_price=p0,
        unit_cost=c0,
        mu0_quarterly=mu0_q,
        effective_price=p_eff,
        unit_margin=m_unit,
        margin_eligible=eligible,
        q_low=q_het,
        q_high=q_het,
        q_nominal=q_het,
        obj_profit=obj_profit,
        budget_spend=budget_spend,
        inventory_units=inventory_units,
        portfolio_margin_lhs=portfolio_margin_lhs,
        bev_mix_lhs=bev_mix_lhs,
        fleet_co2_lhs=fleet_co2_lhs,
    )

    elasticities = PolicyElasticityVectors(
        policy_mode="P1",
        segment_ids=seg_ids,
        stat_theta_hat=theta_ape,
        stat_ci_low=theta_ape,
        stat_ci_high=theta_ape,
        econ_point=theta_ape,
        econ_ci_low=theta_ape,
        econ_ci_high=theta_ape,
        active_point_elasticity=theta_ape,
        robust_low_elasticity=theta_ape,
        robust_high_elasticity=theta_ape,
        empty_econ_intersection_count=0,
        sign_violation_count=0,
        bound_violation_count=0,
    )

    pairs_df = bundle.catalog.related_pairs.sort_values("pair_id").reset_index(drop=True)
    built = build_milp_from_components(
        inputs=_RelatedPairsRef(related_pairs_df=pairs_df),  # type: ignore[arg-type]
        coeffs=coeffs,
        elasticities=elasticities,
        limits=limits,
        formulation=formulation,
        opt_cfg=opt_cfg,
    )
    solve_res = solve_milp(built, opt_cfg)
    return OracleSolveOutput(
        oracle_type="oracle_het",
        formulation=formulation,
        regime=limits.regime,
        built=built,
        solve_result=solve_res,
        true_mu0_quarterly=mu0_q,
        segment_theta_ape=theta_ape,
        weekly_counterfactual_max_diff=max_cf_diff,
    )


@dataclass(frozen=True)
class _SegOracleInputsRef:
    """Minimal structural wrapper for Segment Oracle coefficient & MILP assembly."""

    discount_grid: tuple[float, ...]
    product_market_df: pd.DataFrame
    related_pairs_df: pd.DataFrame


def solve_segment_oracle(
    bundle: GeneratedDatasetBundle,
    limits: CalibratedConstraints,
    formulation: FormulationId,
    opt_cfg: OptimizationConfig,
    econ_bounds: EconomicBoundsConfig,
) -> OracleSolveOutput:
    """Solve Segment Oracle (z^oracle, seg) using true_mu0_quarterly and segment structural APE."""
    mu0_q, q_true_df = _extract_true_quarterly_mu0(bundle)
    theta_ape = _extract_segment_theta_ape(bundle)
    # Clipped only if outside admissible range (all beta_imw <= -0.50, so theta_ape is interior)
    theta_econ = np.clip(theta_ape, econ_bounds.min_elasticity, econ_bounds.max_elasticity)
    seg_ids = bundle.ground_truth.segment_estimands.sort_values("segment_id")["segment_id"].to_numpy(dtype=int)

    prods = bundle.catalog.products.copy()
    mkts = bundle.catalog.markets[["market_id"]].copy()
    prods["_key"] = 1
    mkts["_key"] = 1
    pm_df = (
        prods.merge(mkts, on="_key")
        .drop(columns=["_key"])
        .merge(
            q_true_df.rename(columns={"true_mu0_quarterly": "mu0_hat_quarterly"}),
            on=["product_id", "market_id", "segment_id"],
            how="inner",
            validate="one_to_one",
        )
        .sort_values(["product_id", "market_id"])
        .reset_index(drop=True)
    )
    oracle_inputs = _SegOracleInputsRef(
        discount_grid=tuple(bundle.catalog.discount_grid),
        product_market_df=pm_df,
        related_pairs_df=bundle.catalog.related_pairs.sort_values("pair_id").reset_index(drop=True),
    )

    elasticities = PolicyElasticityVectors(
        policy_mode="P1",
        segment_ids=seg_ids,
        stat_theta_hat=theta_ape,
        stat_ci_low=theta_ape,
        stat_ci_high=theta_ape,
        econ_point=theta_econ,
        econ_ci_low=theta_econ,
        econ_ci_high=theta_econ,
        active_point_elasticity=theta_econ,
        robust_low_elasticity=theta_econ,
        robust_high_elasticity=theta_econ,
        empty_econ_intersection_count=0,
        sign_violation_count=0,
        bound_violation_count=0,
    )

    coeffs = compute_discount_coefficient_grid(oracle_inputs, elasticities, limits, opt_cfg)  # type: ignore[arg-type]
    built = build_milp_from_components(oracle_inputs, coeffs, elasticities, limits, formulation, opt_cfg)  # type: ignore[arg-type]
    solve_res = solve_milp(built, opt_cfg)
    return OracleSolveOutput(
        oracle_type="oracle_seg",
        formulation=formulation,
        regime=limits.regime,
        built=built,
        solve_result=solve_res,
        true_mu0_quarterly=mu0_q,
        segment_theta_ape=theta_ape,
        weekly_counterfactual_max_diff=0.0,
    )
