"""Manual grouped cross-fitted partialling-out DML for independent numerical verification."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from causal_pricing.config import EstimatorsConfig
from causal_pricing.estimation.boundaries import (
    DML_CONTINUOUS_FEATURES,
    PRODUCT_COL,
    SegmentEstimationFrame,
)
from causal_pricing.estimation.inference import (
    SegmentEstimate,
    aggregate_repeated_dml_inference,
    cluster_robust_variance_partialling_out,
    compute_marginal_t_ci,
    make_failed_segment_estimate,
    restrict_to_economic_range,
)
from causal_pricing.estimation.splitting import (
    RepeatedGroupedSplits,
    generate_repeated_market_splits,
)


def build_hgb_nuisance_pipeline(
    n_continuous: int,
    product_col_idx: int,
    cfg: EstimatorsConfig,
    random_state: int,
) -> Pipeline:
    """Construct fold-local ColumnTransformer + HistGradientBoostingRegressor pipeline."""
    pre = ColumnTransformer(
        transformers=[
            ("cont", "passthrough", list(range(n_continuous))),
            (
                "prod_ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [product_col_idx],
            ),
        ],
        remainder="drop",
    )
    reg = HistGradientBoostingRegressor(
        max_iter=cfg.hgb_params.max_iter,
        max_depth=cfg.hgb_params.max_depth,
        learning_rate=cfg.hgb_params.learning_rate,
        min_samples_leaf=cfg.hgb_params.min_samples_leaf,
        l2_regularization=cfg.hgb_params.l2_regularization,
        max_bins=cfg.hgb_params.max_bins,
        early_stopping=cfg.hgb_params.early_stopping,
        random_state=random_state,
    )
    return Pipeline([("prep", pre), ("reg", reg)])


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum(np.square(y_true - y_pred)))
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
    if ss_tot <= 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def _solve_clustered_partialling_out_fold_weighted(
    y: np.ndarray,
    d: np.ndarray,
    l_hat: np.ndarray,
    m_hat: np.ndarray,
    obs_folds: List[Tuple[np.ndarray, np.ndarray]],
    clu_folds: List[Tuple[List[np.ndarray], List[np.ndarray]]],
) -> float:
    """Robinson partialling-out with exact Chiang et al. (2022) / DoubleML 1/|I_k| fold weighting."""
    v_hat = d - m_hat
    u_hat = y - l_hat
    psi_a = -np.square(v_hat)
    psi_b = v_hat * u_hat

    num = 0.0
    den = 0.0
    for (_, te_idx), (_, te_clu) in zip(obs_folds, clu_folds):
        w_k = 1.0 / float(len(te_clu[0]))
        num += w_k * float(np.sum(psi_b[te_idx]))
        den += w_k * float(np.sum(psi_a[te_idx]))

    return float(-num / den)


def fit_manual_dml(
    frame: SegmentEstimationFrame,
    cfg: EstimatorsConfig,
    seed: int,
    splits: Optional[RepeatedGroupedSplits] = None,
    external_l_preds: Optional[np.ndarray] = None,
    external_m_preds: Optional[np.ndarray] = None,
    estimator_name: str = "M3_Manual_DML",
) -> Tuple[SegmentEstimate, np.ndarray, np.ndarray, List[float]]:
    """Manual grouped cross-fitted Robinson DML matching DoubleMLPLR score & weighting."""
    t0 = time.perf_counter()
    y = frame.y
    d = frame.d
    clusters = frame.clusters
    n_obs = len(y)
    n_clusters = frame.n_clusters

    if n_clusters < max(cfg.inference.min_clusters, cfg.cross_fitting.n_folds):
        est = make_failed_segment_estimate(
            estimator_name=estimator_name,
            segment_id=frame.segment_id,
            status="failed_insufficient_clusters",
            n_obs=n_obs,
            n_clusters=n_clusters,
            resid_treat_var=float("nan"),
            elapsed_sec=time.perf_counter() - t0,
            error_message=f"Clusters={n_clusters} insufficient for n_folds={cfg.cross_fitting.n_folds}",
        )
        return est, np.empty((n_obs, 0)), np.empty((n_obs, 0)), []

    if splits is None:
        splits = generate_repeated_market_splits(
            clusters=clusters,
            n_folds=cfg.cross_fitting.n_folds,
            n_rep=cfg.cross_fitting.n_rep,
            seed=seed,
        )

    n_rep = splits.n_rep
    n_folds = splits.n_folds
    x_cols = list(DML_CONTINUOUS_FEATURES) + [PRODUCT_COL]
    X_mat = frame.df[x_cols].to_numpy(dtype=float)
    n_cont = len(DML_CONTINUOUS_FEATURES)
    prod_col_idx = n_cont

    l_preds_all = np.full((n_obs, n_rep), np.nan, dtype=float)
    m_preds_all = np.full((n_obs, n_rep), np.nan, dtype=float)

    rep_thetas: List[float] = []
    rep_vars_cr: List[float] = []
    rep_resid_vars: List[float] = []
    rep_r2_y: List[float] = []
    rep_r2_d: List[float] = []

    base_learner = build_hgb_nuisance_pipeline(
        n_continuous=n_cont,
        product_col_idx=prod_col_idx,
        cfg=cfg,
        random_state=seed,
    )

    for r in range(n_rep):
        obs_folds = splits.all_smpls[r]
        clu_folds = splits.all_smpls_cluster[r]

        if external_l_preds is not None and external_m_preds is not None:
            l_hat = np.asarray(external_l_preds[:, r], dtype=float)
            m_hat = np.asarray(external_m_preds[:, r], dtype=float)
        else:
            l_hat = np.full(n_obs, np.nan, dtype=float)
            m_hat = np.full(n_obs, np.nan, dtype=float)
            for k in range(n_folds):
                tr_idx, te_idx = obs_folds[k]
                mod_l = clone(base_learner)
                mod_m = clone(base_learner)
                mod_l.fit(X_mat[tr_idx], y[tr_idx])
                mod_m.fit(X_mat[tr_idx], d[tr_idx])
                l_hat[te_idx] = mod_l.predict(X_mat[te_idx])
                m_hat[te_idx] = mod_m.predict(X_mat[te_idx])

        if not np.all(np.isfinite(l_hat)) or not np.all(np.isfinite(m_hat)):
            est = make_failed_segment_estimate(
                estimator_name=estimator_name,
                segment_id=frame.segment_id,
                status="failed_numerical",
                n_obs=n_obs,
                n_clusters=n_clusters,
                resid_treat_var=float("nan"),
                elapsed_sec=time.perf_counter() - t0,
                error_message=f"Missing or non-finite OOF predictions in rep {r}",
                split_manifest_hash=splits.manifest_hash,
            )
            return est, l_preds_all, m_preds_all, rep_thetas

        l_preds_all[:, r] = l_hat
        m_preds_all[:, r] = m_hat

        v_hat = d - m_hat
        u_hat = y - l_hat
        resid_var = float(np.mean(np.square(v_hat)))
        if not np.isfinite(resid_var) or resid_var <= cfg.inference.min_resid_treat_var:
            est = make_failed_segment_estimate(
                estimator_name=estimator_name,
                segment_id=frame.segment_id,
                status="failed_degenerate_treatment",
                n_obs=n_obs,
                n_clusters=n_clusters,
                resid_treat_var=resid_var,
                elapsed_sec=time.perf_counter() - t0,
                error_message=f"Degenerate residual treatment variance {resid_var:.3e} in rep {r}",
                split_manifest_hash=splits.manifest_hash,
            )
            return est, l_preds_all, m_preds_all, rep_thetas

        theta_r = _solve_clustered_partialling_out_fold_weighted(
            y, d, l_hat, m_hat, obs_folds, clu_folds
        )
        psi_res_r = u_hat - theta_r * v_hat
        var_cr_r = cluster_robust_variance_partialling_out(
            v_hat, psi_res_r, clusters, df_adjustment=1.0
        )

        rep_thetas.append(theta_r)
        rep_vars_cr.append(var_cr_r)
        rep_resid_vars.append(resid_var)
        rep_r2_y.append(_r2_score(y, l_hat))
        rep_r2_d.append(_r2_score(d, m_hat))

    theta_hat, se_cr = aggregate_repeated_dml_inference(rep_thetas, rep_vars_cr)
    ci_low, ci_high, df_c = compute_marginal_t_ci(
        theta_hat, se_cr, n_clusters, alpha=cfg.inference.alpha
    )
    econ = restrict_to_economic_range(theta_hat, ci_low, ci_high, cfg.economic_bounds)

    est = SegmentEstimate(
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
        resid_treat_var=float(np.median(rep_resid_vars)),
        nuisance_r2_y=float(np.median(rep_r2_y)),
        nuisance_r2_d=float(np.median(rep_r2_d)),
        doubleml_native_se=None,
        split_manifest_hash=splits.manifest_hash,
        econ_point=econ.econ_point,
        econ_ci_low=econ.econ_ci_low,
        econ_ci_high=econ.econ_ci_high,
        empty_econ_intersection=econ.empty_econ_intersection,
        econ_sign_violation=econ.econ_sign_violation,
        econ_clipped_point=econ.econ_clipped_point,
        elapsed_sec=time.perf_counter() - t0,
    )
    return est, l_preds_all, m_preds_all, rep_thetas
