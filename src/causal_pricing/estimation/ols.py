"""Mandatory OLS elasticity estimators: M1 (Naive OLS) and M2 (Adjusted OLS)."""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from causal_pricing.config import EstimatorsConfig
from causal_pricing.estimation.boundaries import (
    OLS_ADJUSTED_CONTINUOUS_FEATURES,
    PRODUCT_COL,
    SegmentEstimationFrame,
)
from causal_pricing.estimation.inference import (
    SegmentEstimate,
    cluster_robust_variance_partialling_out,
    compute_marginal_t_ci,
    make_failed_segment_estimate,
    restrict_to_economic_range,
)


NUISANCE_RANK_REL_TOL: float = 1e-10


def select_full_rank_nuisance_matrix(
    Z_raw: np.ndarray,
    col_names: Sequence[str],
    rel_tol: float = NUISANCE_RANK_REL_TOL,
) -> Tuple[np.ndarray, Tuple[str, ...], int]:
    """Deterministically drop only exact-redundant nuisance columns while preserving span(Z_raw).

    When Z_raw already has full column rank under standard machine SVD tolerance, it is
    returned unaltered (preserving all existing full-rank estimates and SEs bit-for-bit).
    When rank-deficient, columns are scanned in fixed priority order with `"intercept"`
    first and `"x_age"` last (so exact collinearity involving `x_age`, `week_scaled`, and
    product FEs drops `x_age` while retaining the intercept and preserving span(Z_raw)).
    """
    n_obs, n_cols = Z_raw.shape
    if len(col_names) != n_cols:
        raise ValueError(f"col_names length {len(col_names)} != Z_raw cols {n_cols}")

    svals = np.linalg.svd(Z_raw, compute_uv=False)
    sv_tol = max(n_obs, n_cols) * np.finfo(float).eps * (float(svals[0]) if len(svals) > 0 else 1.0)
    orig_rank = int(np.sum(svals > sv_tol))
    if orig_rank == n_cols:
        return Z_raw, (), orig_rank

    # Priority order: intercept first, non-x_age controls next, x_age last
    priority_idx: List[int] = []
    if "intercept" in col_names:
        priority_idx.append(list(col_names).index("intercept"))
    for idx, name in enumerate(col_names):
        if name not in ("intercept", "x_age"):
            priority_idx.append(idx)
    if "x_age" in col_names:
        priority_idx.append(list(col_names).index("x_age"))

    q_basis: List[np.ndarray] = []
    kept_indices: List[int] = []
    dropped_indices: List[int] = []

    for idx in priority_idx:
        col = Z_raw[:, idx].astype(float)
        col_norm = float(np.linalg.norm(col))
        if col_norm <= rel_tol:
            dropped_indices.append(idx)
            continue

        res = col.copy()
        # Two-pass Classical Gram-Schmidt for machine-precision orthogonalization
        for _ in range(2):
            for q_vec in q_basis:
                res = res - float(np.dot(res, q_vec)) * q_vec

        res_norm = float(np.linalg.norm(res))
        if res_norm <= rel_tol * max(1.0, col_norm):
            dropped_indices.append(idx)
        else:
            q_basis.append(res / res_norm)
            kept_indices.append(idx)

    kept_sorted = sorted(kept_indices)
    Z_reduced = Z_raw[:, kept_sorted]
    dropped_cols = tuple(col_names[idx] for idx in sorted(dropped_indices))

    eff_rank = int(np.linalg.matrix_rank(Z_reduced))
    if eff_rank != Z_reduced.shape[1] or eff_rank != orig_rank:
        raise ValueError(
            f"Rank-reduction failure: Z_reduced rank={eff_rank}, cols={Z_reduced.shape[1]}, orig_rank={orig_rank}"
        )
    return Z_reduced, dropped_cols, eff_rank


def _fit_fwl_ols(
    estimator_name: str,
    frame: SegmentEstimationFrame,
    X_controls: Optional[np.ndarray],
    control_names: Optional[Sequence[str]],
    cfg: EstimatorsConfig,
) -> SegmentEstimate:
    """Fit OLS of y on tau (plus rank-reduced controls via FWL) with CR1 market-cluster inference."""
    t0 = time.perf_counter()
    y = frame.y
    d = frame.d
    clusters = frame.clusters
    n_obs = len(y)
    n_clusters = frame.n_clusters

    if n_clusters < cfg.inference.min_clusters:
        return make_failed_segment_estimate(
            estimator_name=estimator_name,
            segment_id=frame.segment_id,
            status="failed_insufficient_clusters",
            n_obs=n_obs,
            n_clusters=n_clusters,
            resid_treat_var=float("nan"),
            elapsed_sec=time.perf_counter() - t0,
            error_message=f"Found {n_clusters} clusters < min_clusters={cfg.inference.min_clusters}",
        )

    if X_controls is None:
        Z_raw = np.ones((n_obs, 1), dtype=float)
        z_names: List[str] = ["intercept"]
    else:
        Z_raw = np.column_stack([np.ones(n_obs, dtype=float), X_controls])
        if control_names is None:
            control_names = [f"ctrl_{i}" for i in range(X_controls.shape[1])]
        z_names = ["intercept"] + list(control_names)

    try:
        Z, dropped_cols, eff_rank = select_full_rank_nuisance_matrix(Z_raw, z_names)
    except ValueError as exc:
        return make_failed_segment_estimate(
            estimator_name=estimator_name,
            segment_id=frame.segment_id,
            status="failed_numerical",
            n_obs=n_obs,
            n_clusters=n_clusters,
            resid_treat_var=float("nan"),
            elapsed_sec=time.perf_counter() - t0,
            error_message=str(exc),
        )

    n_params = eff_rank + 1  # effective independent nuisance/intercept rank + treatment tau

    # Frisch-Waugh-Lovell projection via QR decomposition for numerical stability
    q_mat, _ = np.linalg.qr(Z, mode="reduced")
    d_tilde = d - q_mat @ (q_mat.T @ d)
    y_tilde = y - q_mat @ (q_mat.T @ y)

    resid_var = float(np.mean(np.square(d_tilde)))
    if not np.isfinite(resid_var) or resid_var <= cfg.inference.min_resid_treat_var:
        return make_failed_segment_estimate(
            estimator_name=estimator_name,
            segment_id=frame.segment_id,
            status="failed_degenerate_treatment",
            n_obs=n_obs,
            n_clusters=n_clusters,
            resid_treat_var=resid_var,
            elapsed_sec=time.perf_counter() - t0,
            error_message=f"Residual treatment variance {resid_var:.3e} <= {cfg.inference.min_resid_treat_var:.3e}",
        )

    denom = float(np.sum(np.square(d_tilde)))
    theta_hat = float(np.sum(d_tilde * y_tilde) / denom)
    if not np.isfinite(theta_hat):
        return make_failed_segment_estimate(
            estimator_name=estimator_name,
            segment_id=frame.segment_id,
            status="failed_numerical",
            n_obs=n_obs,
            n_clusters=n_clusters,
            resid_treat_var=resid_var,
            elapsed_sec=time.perf_counter() - t0,
            error_message="Non-finite theta_hat in OLS",
        )

    residuals = y_tilde - theta_hat * d_tilde
    df_adj = (n_obs - 1.0) / max(1.0, float(n_obs - n_params))
    var_cr = cluster_robust_variance_partialling_out(
        d_tilde, residuals, clusters, df_adjustment=df_adj
    )
    se_cr = float(np.sqrt(var_cr))
    ci_low, ci_high, df_c = compute_marginal_t_ci(
        theta_hat, se_cr, n_clusters, alpha=cfg.inference.alpha
    )
    econ = restrict_to_economic_range(theta_hat, ci_low, ci_high, cfg.economic_bounds)

    return SegmentEstimate(
        estimator_name=estimator_name,
        segment_id=frame.segment_id,
        status="ok",
        theta_hat=theta_hat,
        se_cr=se_cr,
        ci_stat_low=ci_low,
        ci_stat_high=ci_high,
        df_clusters=df_c,
        n_obs=n_obs,
        n_clusters=n_clusters,
        resid_treat_var=resid_var,
        nuisance_r2_y=None,
        nuisance_r2_d=None,
        doubleml_native_se=None,
        split_manifest_hash=None,
        econ_point=econ.econ_point,
        econ_ci_low=econ.econ_ci_low,
        econ_ci_high=econ.econ_ci_high,
        empty_econ_intersection=econ.empty_econ_intersection,
        econ_sign_violation=econ.econ_sign_violation,
        econ_clipped_point=econ.econ_clipped_point,
        elapsed_sec=time.perf_counter() - t0,
        dropped_nuisance_cols=dropped_cols,
        effective_control_rank=eff_rank,
    )


def fit_naive_ols(frame: SegmentEstimationFrame, cfg: EstimatorsConfig) -> SegmentEstimate:
    """M1: Naive log-log OLS without control covariates."""
    return _fit_fwl_ols("M1_Naive_OLS", frame, None, None, cfg)


def fit_adjusted_ols(frame: SegmentEstimationFrame, cfg: EstimatorsConfig) -> SegmentEstimate:
    """M2: Adjusted OLS with registered accessible covariates and within-segment product FEs."""
    df = frame.df
    cont_cols = list(OLS_ADJUSTED_CONTINUOUS_FEATURES)
    cont_mat = df[cont_cols].to_numpy(dtype=float)

    # Within-segment product fixed effects (reference category dropped for full rank)
    prod_dummies = pd.get_dummies(df[PRODUCT_COL], prefix="prod", drop_first=True, dtype=float)
    if prod_dummies.shape[1] > 0:
        controls = np.column_stack([cont_mat, prod_dummies.to_numpy(dtype=float)])
        ctrl_names = cont_cols + [str(c) for c in prod_dummies.columns]
    else:
        controls = cont_mat
        ctrl_names = cont_cols

    return _fit_fwl_ols("M2_Adjusted_OLS", frame, controls, ctrl_names, cfg)
