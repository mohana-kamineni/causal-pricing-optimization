"""Optimisation input validation, boundary guards, and policy elasticity extraction.

Never imports or accesses EvaluationGroundTruth, true_mu0, or true counterfactuals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from causal_pricing.config import EconomicBoundsConfig, OptimizationConfig, PolicyModeId
from causal_pricing.dgp.boundaries import assert_no_truth_columns
from causal_pricing.forecasting.readiness import OptimisationPolicyInputs


class OptimisationInputError(ValueError):
    """Raised when downstream optimisation inputs are missing, unaligned, or undeployable."""


@dataclass(frozen=True)
class PolicyElasticityVectors:
    """Validated segment elasticities preserving statistical values separately from economic bounds."""

    policy_mode: PolicyModeId
    segment_ids: np.ndarray               # (n_seg,)
    stat_theta_hat: np.ndarray            # (n_seg,) unmodified statistical point estimates
    stat_ci_low: np.ndarray               # (n_seg,)
    stat_ci_high: np.ndarray              # (n_seg,)
    econ_point: np.ndarray                # (n_seg,)
    econ_ci_low: np.ndarray               # (n_seg,)
    econ_ci_high: np.ndarray              # (n_seg,)
    active_point_elasticity: np.ndarray   # (n_seg,) used by P1/P2 (or nominal ref)
    robust_low_elasticity: np.ndarray     # (n_seg,) used by P3 (== active for P1/P2)
    robust_high_elasticity: np.ndarray    # (n_seg,) used by P3 (== active for P1/P2)
    empty_econ_intersection_count: int
    sign_violation_count: int
    bound_violation_count: int


def validate_optimisation_inputs(
    inputs: OptimisationPolicyInputs,
    opt_cfg: OptimizationConfig,
) -> Tuple[int, int, int, int]:
    """Validate structural integrity, keys, discount grid, and non-truth isolation.

    Returns (n_products, n_markets, n_segments, n_tiers).
    """
    assert_no_truth_columns(inputs.product_market_df, "optimisation.product_market_df")
    assert_no_truth_columns(inputs.segment_elasticity_df, "optimisation.segment_elasticity_df")
    assert_no_truth_columns(inputs.related_pairs_df, "optimisation.related_pairs_df")
    assert_no_truth_columns(inputs.calibration.product_market_cal, "optimisation.calibration")

    if list(inputs.discount_grid) != list(opt_cfg.discount_grid):
        raise OptimisationInputError(
            f"Discount grid mismatch: {list(inputs.discount_grid)} != {list(opt_cfg.discount_grid)}"
        )

    pm = inputs.product_market_df
    if pm.duplicated(subset=["product_id", "market_id"]).any():
        raise OptimisationInputError("Duplicate (product_id, market_id) keys in product_market_df")

    p_ids = np.sort(pm["product_id"].unique())
    m_ids = np.sort(pm["market_id"].unique())
    n_p = len(p_ids)
    n_m = len(m_ids)
    if not np.array_equal(p_ids, np.arange(n_p)) or not np.array_equal(m_ids, np.arange(n_m)):
        raise OptimisationInputError("Product and market IDs must form contiguous 0-based indices")
    if len(pm) != n_p * n_m:
        raise OptimisationInputError(f"Expected complete product x market grid ({n_p*n_m}), got {len(pm)}")

    if not (np.all(np.isfinite(pm["mu0_hat_quarterly"])) and np.all(pm["mu0_hat_quarterly"] >= 0.0)):
        raise OptimisationInputError("Quarterly baseline demand mu0_hat_quarterly must be finite and >= 0")

    seg_df = inputs.segment_elasticity_df.sort_values("segment_id").reset_index(drop=True)
    n_s = len(seg_df)
    if not np.array_equal(seg_df["segment_id"].to_numpy(dtype=int), np.arange(1, n_s + 1)):
        raise OptimisationInputError("Segment IDs must be contiguous 1..n_segments")

    return n_p, n_m, n_s, len(inputs.discount_grid)


def extract_policy_elasticities(
    inputs: OptimisationPolicyInputs,
    policy_mode: PolicyModeId,
    opt_cfg: OptimizationConfig,
    econ_bounds: EconomicBoundsConfig,
) -> PolicyElasticityVectors:
    """Extract policy-specific deployment elasticity vectors without silently substituting oracles."""
    seg_df = inputs.segment_elasticity_df.sort_values("segment_id").reset_index(drop=True)

    if not bool(seg_df["is_deployable"].all()):
        failed_sids = seg_df.loc[~seg_df["is_deployable"], "segment_id"].tolist()
        raise OptimisationInputError(
            f"Undeployable elasticity estimates for segments {failed_sids}; no oracle fallback permitted"
        )

    econ_point = seg_df["econ_point"].to_numpy(dtype=float)
    econ_lo = seg_df["econ_ci_low"].to_numpy(dtype=float)
    econ_hi = seg_df["econ_ci_high"].to_numpy(dtype=float)

    for arr_name, arr in [("econ_point", econ_point), ("econ_ci_low", econ_lo), ("econ_ci_high", econ_hi)]:
        if not np.all(np.isfinite(arr)):
            raise OptimisationInputError(f"Non-finite values in {arr_name}")
        if np.any(arr < econ_bounds.min_elasticity - 1e-12) or np.any(arr > econ_bounds.max_elasticity + 1e-12):
            raise OptimisationInputError(
                f"{arr_name} violates admissible economic domain [{econ_bounds.min_elasticity}, {econ_bounds.max_elasticity}]"
            )
    if np.any(econ_lo > econ_hi + 1e-12):
        raise OptimisationInputError("Invalid uncertainty box: econ_ci_low > econ_ci_high")

    if policy_mode == "P1":
        active = econ_point.copy()
        rob_lo, rob_hi = active, active
    elif policy_mode == "P2":
        # Documented smallest Stage 4A resolution: conservative single-point upper econ endpoint
        if opt_cfg.p2_conservative_mode != "upper_econ_endpoint":
            raise OptimisationInputError(f"Unsupported p2_conservative_mode={opt_cfg.p2_conservative_mode}")
        active = econ_hi.copy()
        rob_lo, rob_hi = active, active
    elif policy_mode == "P3":
        active = econ_point.copy()
        rob_lo, rob_hi = econ_lo.copy(), econ_hi.copy()
    else:
        raise OptimisationInputError(f"Unsupported policy_mode={policy_mode}")

    return PolicyElasticityVectors(
        policy_mode=policy_mode,
        segment_ids=seg_df["segment_id"].to_numpy(dtype=int),
        stat_theta_hat=seg_df["theta_hat"].to_numpy(dtype=float),
        stat_ci_low=seg_df["ci_stat_low"].to_numpy(dtype=float),
        stat_ci_high=seg_df["ci_stat_high"].to_numpy(dtype=float),
        econ_point=econ_point,
        econ_ci_low=econ_lo,
        econ_ci_high=econ_hi,
        active_point_elasticity=active,
        robust_low_elasticity=rob_lo,
        robust_high_elasticity=rob_hi,
        empty_econ_intersection_count=int(seg_df["empty_econ_intersection"].sum()),
        sign_violation_count=int(seg_df["sign_violation"].sum()),
        bound_violation_count=int(seg_df["bound_violation"].sum()),
    )
