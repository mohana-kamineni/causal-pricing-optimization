"""Primary M3 Grouped Cross-Fitted DML estimator using DoubleMLPLR."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import doubleml as dml
import numpy as np

from causal_pricing.config import EstimatorsConfig
from causal_pricing.estimation.boundaries import (
    CLUSTER_COL,
    DML_CONTINUOUS_FEATURES,
    OUTCOME_COL,
    PRODUCT_COL,
    SegmentEstimationFrame,
    TREATMENT_COL,
)
from causal_pricing.estimation.dml_fallback import _r2_score, build_hgb_nuisance_pipeline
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


def fit_doubleml_plr(
    frame: SegmentEstimationFrame,
    cfg: EstimatorsConfig,
    seed: int,
    splits: Optional[RepeatedGroupedSplits] = None,
    external_l_preds: Optional[np.ndarray] = None,
    external_m_preds: Optional[np.ndarray] = None,
) -> Tuple[SegmentEstimate, np.ndarray, np.ndarray, List[float]]:
    """M3: DoubleMLPLR with market-grouped repeated cross-fitting & registered CR inference."""
    t0 = time.perf_counter()
    df = frame.df
    y = frame.y
    d = frame.d
    clusters = frame.clusters
    n_obs = len(y)
    n_clusters = frame.n_clusters

    if n_clusters < max(cfg.inference.min_clusters, cfg.cross_fitting.n_folds):
        est = make_failed_segment_estimate(
            estimator_name="M3_DoubleML_PLR",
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

    x_cols = list(DML_CONTINUOUS_FEATURES) + [PRODUCT_COL]
    n_cont = len(DML_CONTINUOUS_FEATURES)
    prod_col_idx = n_cont

    # DoubleMLData strictly excludes market_id from x_cols via cluster_cols
    dml_data = dml.DoubleMLData(
        df,
        y_col=OUTCOME_COL,
        d_cols=TREATMENT_COL,
        x_cols=x_cols,
        cluster_cols=CLUSTER_COL,
    )

    ml_l = build_hgb_nuisance_pipeline(n_cont, prod_col_idx, cfg, random_state=seed)
    ml_m = build_hgb_nuisance_pipeline(n_cont, prod_col_idx, cfg, random_state=seed)

    plr = dml.DoubleMLPLR(
        dml_data,
        ml_l=ml_l,
        ml_m=ml_m,
        n_folds=splits.n_folds,
        n_rep=splits.n_rep,
        score="partialling out",
        draw_sample_splitting=False,
    )
    plr.set_sample_splitting(
        all_smpls=splits.all_smpls,
        all_smpls_cluster=splits.all_smpls_cluster,
    )

    ext_dict = None
    if external_l_preds is not None and external_m_preds is not None:
        ext_dict = {
            TREATMENT_COL: {
                "ml_l": np.asarray(external_l_preds, dtype=float),
                "ml_m": np.asarray(external_m_preds, dtype=float),
            }
        }

    plr.fit(n_jobs_cv=1, store_predictions=True, external_predictions=ext_dict)

    l_preds_all = plr.predictions["ml_l"][:, :, 0]
    m_preds_all = plr.predictions["ml_m"][:, :, 0]
    rep_thetas = [float(x) for x in plr.all_coef[0, :]]

    if not np.all(np.isfinite(l_preds_all)) or not np.all(np.isfinite(m_preds_all)):
        est = make_failed_segment_estimate(
            estimator_name="M3_DoubleML_PLR",
            segment_id=frame.segment_id,
            status="failed_numerical",
            n_obs=n_obs,
            n_clusters=n_clusters,
            resid_treat_var=float("nan"),
            elapsed_sec=time.perf_counter() - t0,
            error_message="Non-finite OOF predictions returned by DoubleMLPLR",
            split_manifest_hash=splits.manifest_hash,
        )
        return est, l_preds_all, m_preds_all, rep_thetas

    rep_vars_cr: List[float] = []
    rep_resid_vars: List[float] = []
    rep_r2_y: List[float] = []
    rep_r2_d: List[float] = []

    for r in range(splits.n_rep):
        v_hat = d - m_preds_all[:, r]
        u_hat = y - l_preds_all[:, r]
        resid_var = float(np.mean(np.square(v_hat)))
        if not np.isfinite(resid_var) or resid_var <= cfg.inference.min_resid_treat_var:
            est = make_failed_segment_estimate(
                estimator_name="M3_DoubleML_PLR",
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

        psi_res_r = u_hat - rep_thetas[r] * v_hat
        var_cr_r = cluster_robust_variance_partialling_out(
            v_hat, psi_res_r, clusters, df_adjustment=1.0
        )
        rep_vars_cr.append(var_cr_r)
        rep_resid_vars.append(resid_var)
        rep_r2_y.append(_r2_score(y, l_preds_all[:, r]))
        rep_r2_d.append(_r2_score(d, m_preds_all[:, r]))

    # Registered inference (Def. 3.3 median variance + G/(G-1) + t_{G-1} CIs)
    theta_hat, se_cr = aggregate_repeated_dml_inference(rep_thetas, rep_vars_cr)
    # Also confirm DoubleML.coef matches median(all_coef)
    assert abs(float(plr.coef[0]) - theta_hat) < 1e-12

    ci_low, ci_high, df_c = compute_marginal_t_ci(
        theta_hat, se_cr, n_clusters, alpha=cfg.inference.alpha
    )
    econ = restrict_to_economic_range(theta_hat, ci_low, ci_high, cfg.economic_bounds)

    est = SegmentEstimate(
        estimator_name="M3_DoubleML_PLR",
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
        doubleml_native_se=float(plr.se[0]),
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
