"""Cluster-aware statistical inference, repeated-split aggregation, and economic restriction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from causal_pricing.config import EconomicBoundsConfig


@dataclass(frozen=True)
class EconomicRestrictionResult:
    """Downstream MILP-ready point and interval bounds separated from statistical inference."""

    econ_point: float
    econ_ci_low: float
    econ_ci_high: float
    empty_econ_intersection: bool
    econ_sign_violation: bool
    econ_clipped_point: bool


@dataclass(frozen=True)
class SegmentEstimate:
    """Complete output from fitting one estimator on one segment."""

    estimator_name: str
    segment_id: int
    status: str
    theta_hat: float
    se_cr: float
    ci_stat_low: float
    ci_stat_high: float
    df_clusters: int
    n_obs: int
    n_clusters: int
    resid_treat_var: float
    nuisance_r2_y: Optional[float]
    nuisance_r2_d: Optional[float]
    doubleml_native_se: Optional[float]
    split_manifest_hash: Optional[str]
    econ_point: float
    econ_ci_low: float
    econ_ci_high: float
    empty_econ_intersection: bool
    econ_sign_violation: bool
    econ_clipped_point: bool
    elapsed_sec: float
    error_message: str = ""
    dropped_nuisance_cols: Tuple[str, ...] = ()
    effective_control_rank: Optional[int] = None


def cluster_robust_variance_partialling_out(
    tilde_tau: np.ndarray,
    psi_residuals: np.ndarray,
    clusters: np.ndarray,
    df_adjustment: float = 1.0,
) -> float:
    """Compute finite-cluster sandwich variance G/(G-1) * sum_g S_g^2 / J^2."""
    tau_arr = np.asarray(tilde_tau, dtype=float)
    psi_arr = np.asarray(psi_residuals, dtype=float)
    cluster_arr = np.asarray(clusters, dtype=int)

    unique_clusters = np.unique(cluster_arr)
    g_count = len(unique_clusters)
    if g_count < 2:
        raise ValueError("Cluster-robust variance requires at least 2 clusters")

    j_hat = float(np.sum(np.square(tau_arr)))
    if not np.isfinite(j_hat) or j_hat <= 0.0:
        raise ValueError("Degenerate Jacobian sum(tilde_tau^2) <= 0")

    score_obs = tau_arr * psi_arr
    # Sum score within each cluster
    _, inv = np.unique(cluster_arr, return_inverse=True)
    cluster_sums = np.bincount(inv, weights=score_obs)
    meat = float(np.sum(np.square(cluster_sums)))

    return float((g_count / (g_count - 1.0)) * df_adjustment * (meat / (j_hat**2)))


def aggregate_repeated_dml_inference(
    rep_thetas: Sequence[float],
    rep_vars_cr: Sequence[float],
) -> Tuple[float, float]:
    """Chernozhukov et al. (2018) Def. 3.3 median point and variance aggregation."""
    thetas = np.asarray(rep_thetas, dtype=float)
    vars_cr = np.asarray(rep_vars_cr, dtype=float)
    if len(thetas) == 0 or len(thetas) != len(vars_cr):
        raise ValueError("rep_thetas and rep_vars_cr must be non-empty and equal length")

    theta_med = float(np.median(thetas))
    adjusted_vars = vars_cr + np.square(thetas - theta_med)
    var_med = float(np.median(adjusted_vars))
    return theta_med, float(np.sqrt(max(0.0, var_med)))


def compute_marginal_t_ci(
    theta_hat: float,
    se_cr: float,
    n_clusters: int,
    alpha: float = 0.05,
) -> Tuple[float, float, int]:
    """Unmodified marginal (1 - alpha) Student-t_{G-1} statistical confidence interval."""
    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2 for t_{G-1} CI")
    df = int(n_clusters - 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    half_width = t_crit * se_cr
    return float(theta_hat - half_width), float(theta_hat + half_width), df


def restrict_to_economic_range(
    theta_hat: float,
    ci_low: float,
    ci_high: float,
    bounds: EconomicBoundsConfig,
) -> EconomicRestrictionResult:
    """Intersect unmodified statistical CI with admissible economic domain for MILP only."""
    b_min = bounds.min_elasticity
    b_max = bounds.max_elasticity

    econ_clipped_point = bool(theta_hat < b_min or theta_hat > b_max)
    econ_point = float(np.clip(theta_hat, b_min, b_max))

    inter_low = max(b_min, ci_low)
    inter_high = min(b_max, ci_high)

    if inter_low <= inter_high:
        return EconomicRestrictionResult(
            econ_point=econ_point,
            econ_ci_low=float(inter_low),
            econ_ci_high=float(inter_high),
            empty_econ_intersection=False,
            econ_sign_violation=bool(theta_hat > b_max),
            econ_clipped_point=econ_clipped_point,
        )

    # Empty intersection: clamp deterministically to nearest admissible boundary singleton
    if ci_low > b_max:
        clamped = b_max
        sign_violation = True
    else:
        clamped = b_min
        sign_violation = False

    return EconomicRestrictionResult(
        econ_point=econ_point,
        econ_ci_low=float(clamped),
        econ_ci_high=float(clamped),
        empty_econ_intersection=True,
        econ_sign_violation=sign_violation,
        econ_clipped_point=econ_clipped_point,
    )


def make_failed_segment_estimate(
    estimator_name: str,
    segment_id: int,
    status: str,
    n_obs: int,
    n_clusters: int,
    resid_treat_var: float,
    elapsed_sec: float,
    error_message: str,
    split_manifest_hash: Optional[str] = None,
) -> SegmentEstimate:
    """Structured failure record preserving explicit diagnostics without NaN crashes."""
    nan = float("nan")
    return SegmentEstimate(
        estimator_name=estimator_name,
        segment_id=segment_id,
        status=status,
        theta_hat=nan,
        se_cr=nan,
        ci_stat_low=nan,
        ci_stat_high=nan,
        df_clusters=max(0, n_clusters - 1),
        n_obs=n_obs,
        n_clusters=n_clusters,
        resid_treat_var=resid_treat_var,
        nuisance_r2_y=None,
        nuisance_r2_d=None,
        doubleml_native_se=None,
        split_manifest_hash=split_manifest_hash,
        econ_point=nan,
        econ_ci_low=nan,
        econ_ci_high=nan,
        empty_econ_intersection=True,
        econ_sign_violation=False,
        econ_clipped_point=False,
        elapsed_sec=elapsed_sec,
        error_message=error_message,
        dropped_nuisance_cols=(),
        effective_control_rank=None,
    )
