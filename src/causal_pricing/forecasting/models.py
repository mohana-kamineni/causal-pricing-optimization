"""Mandatory baseline demand forecasting models (F1-F3), Duan smearing, and tracks."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from causal_pricing.config import EconomicBoundsConfig, ForecastingConfig
from causal_pricing.dgp.boundaries import FuturePlanningFeatures, HistoricalAccessiblePanel
from causal_pricing.estimation.inference import SegmentEstimate
from causal_pricing.forecasting.boundaries import (
    FORECAST_CATEGORICAL_FEATURES,
    FORECAST_NUMERIC_FEATURES,
    HORIZON_COL,
    MARKET_COL,
    ORIGIN_WEEK_COL,
    PRODUCT_COL,
    ResolvedForecastBoundaries,
    SEGMENT_COL,
    TARGET_WEEK_COL,
    resolve_forecast_boundaries,
    validate_forecast_feature_matrix,
)
from causal_pricing.forecasting.features import (
    ForecastElasticitySpec,
    HistoricalPanelTensor,
    InvalidElasticityError,
    build_future_planning_frame,
    build_historical_tensor,
    build_rolling_validation_frame,
    build_supervised_training_frame,
    validate_segment_estimates_for_forecast,
)


FORECAST_MODEL_NAMES: Tuple[str, ...] = (
    "F1_Seasonal_Trailing_Mean",
    "F2_Panel_Ridge",
    "F3_HGB_Direct",
)


@dataclass(frozen=True)
class SmearingCalibrationResult:
    """Horizon-specific Duan (1983) smearing multipliers and residual diagnostics."""

    phi_by_horizon: Dict[int, float]
    sample_count_by_horizon: Dict[int, int]
    nonfinite_residual_count: int
    clipped_residual_count: int
    fallback_horizons: Tuple[int, ...]


@dataclass(frozen=True)
class ForecastRunResult:
    """Complete output of one baseline demand forecasting pipeline run."""

    track_name: str
    estimator_source: str
    status: str
    boundaries: Optional[ResolvedForecastBoundaries]
    selected_model: Optional[str]
    validation_wape_by_model: Dict[str, float]
    val_elasticities: Optional[ForecastElasticitySpec]
    full_elasticities: Optional[ForecastElasticitySpec]
    smearing: Optional[SmearingCalibrationResult]
    weekly_predictions: pd.DataFrame       # (product_id, market_id, segment_id, week, horizon, y_hat_log, phi_h, mu0_hat_weekly)
    quarterly_predictions: pd.DataFrame    # (product_id, market_id, segment_id, mu0_hat_quarterly)
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    elapsed_sec: float = 0.0
    error_message: str = ""


@dataclass(frozen=True)
class OperationalForecastSuite:
    """Strictly separated Shared-Baseline and Estimator-Specific operational forecasts."""

    shared_baseline: ForecastRunResult
    estimator_specific: Dict[str, ForecastRunResult]


def predict_f1_seasonal_trailing_mean(
    tensor: HistoricalPanelTensor,
    meta_df: pd.DataFrame,
    cfg: ForecastingConfig,
) -> np.ndarray:
    """F1: Seasonal Trailing Mean using only observations <= origin_week per row.

    Combines trailing 13-week mean at origin w0 with year-ago centered 3-week seasonal
    anomaly around (w0 + h - 52) relative to the year-ago 13-week mean at (w0 - 52),
    falling back to pure trailing 13-week mean if history < 65 weeks at origin w0.
    """
    trail_w = int(cfg.features.trailing_mean_window)
    seas_p = int(cfg.features.seasonal_period_weeks)
    p_idx = meta_df[PRODUCT_COL].to_numpy(dtype=int)
    m_idx = meta_df[MARKET_COL].to_numpy(dtype=int)
    origins = meta_df[ORIGIN_WEEK_COL].to_numpy(dtype=int)
    horizons = meta_df[HORIZON_COL].to_numpy(dtype=int)

    preds = np.empty(len(meta_df), dtype=float)
    for idx in range(len(meta_df)):
        p_i = p_idx[idx]
        m_j = m_idx[idx]
        w0 = origins[idx]
        h = horizons[idx]
        if w0 > tensor.max_week:
            raise ValueError(f"F1 origin_week={w0} exceeds tensor.max_week={tensor.max_week}")

        series = tensor.y_tilde[p_i, m_j, :]
        idx0 = w0 - 1
        start_recent = max(0, idx0 - trail_w + 1)
        base_level = float(np.mean(series[start_recent : idx0 + 1]))

        w_seas = w0 + h - seas_p
        w_base_prev = w0 - seas_p
        if w_seas >= 2 and w_base_prev >= trail_w and (w_seas + 1) <= w0:
            s_idx = w_seas - 1
            bp_idx = w_base_prev - 1
            seas_window = series[s_idx - 1 : s_idx + 2]
            prev_base = series[bp_idx - trail_w + 1 : bp_idx + 1]
            pred = base_level + (float(np.mean(seas_window)) - float(np.mean(prev_base)))
        else:
            pred = base_level
        preds[idx] = pred
    return preds


def build_f2_ridge_pipeline(cfg: ForecastingConfig) -> Pipeline:
    """Create the registered F2 Panel Ridge pipeline (scaler + segment/product one-hots)."""
    preproc = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(FORECAST_NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(FORECAST_CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("prep", preproc),
            (
                "ridge",
                Ridge(
                    alpha=float(cfg.models.ridge.alpha),
                    random_state=int(cfg.seed_offset),
                ),
            ),
        ]
    )


def build_f3_hgb_pipeline(cfg: ForecastingConfig, random_state: int) -> HistGradientBoostingRegressor:
    """Create the registered F3 HistGradientBoostingRegressor direct forecaster."""
    hcfg = cfg.models.hgb
    cat_cols = list(FORECAST_CATEGORICAL_FEATURES)
    return HistGradientBoostingRegressor(
        max_iter=int(hcfg.max_iter),
        max_depth=int(hcfg.max_depth),
        learning_rate=float(hcfg.learning_rate),
        min_samples_leaf=int(hcfg.min_samples_leaf),
        l2_regularization=float(hcfg.l2_regularization),
        max_bins=int(hcfg.max_bins),
        early_stopping=bool(hcfg.early_stopping),
        categorical_features=cat_cols,
        random_state=int(random_state),
    )


def _fit_candidate_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: ForecastingConfig,
    seed: int,
):
    validate_forecast_feature_matrix(X_train, f"fit({model_name})")
    if model_name == "F1_Seasonal_Trailing_Mean":
        return None
    if model_name == "F2_Panel_Ridge":
        pipe = build_f2_ridge_pipeline(cfg)
        pipe.fit(X_train, y_train)
        return pipe
    if model_name == "F3_HGB_Direct":
        reg = build_f3_hgb_pipeline(cfg, random_state=seed)
        reg.fit(X_train, y_train)
        return reg
    raise ValueError(f"Unknown baseline forecasting model: {model_name}")


def _predict_candidate_model(
    model_name: str,
    fitted_model,
    X_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    tensor: HistoricalPanelTensor,
    cfg: ForecastingConfig,
) -> np.ndarray:
    validate_forecast_feature_matrix(X_df, f"predict({model_name})")
    if model_name == "F1_Seasonal_Trailing_Mean":
        return predict_f1_seasonal_trailing_mean(tensor, meta_df, cfg)
    return np.asarray(fitted_model.predict(X_df), dtype=float)


def compute_wape(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """Weighted Absolute Percentage Error on exp-transformed baseline unit demand."""
    y_t = np.asarray(y_true_log, dtype=float)
    y_p = np.asarray(y_pred_log, dtype=float)
    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true_log and y_pred_log must be non-empty and equal length")
    if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(y_p))):
        return float("inf")
    actual_units = np.exp(np.clip(y_t, -30.0, 30.0))
    pred_units = np.exp(np.clip(y_p, -30.0, 30.0))
    denom = float(np.sum(actual_units))
    if denom <= 0.0 or not np.isfinite(denom):
        return float("inf")
    return float(np.sum(np.abs(actual_units - pred_units)) / denom)


def compute_horizon_duan_smearing(
    y_val_log: np.ndarray,
    y_pred_val_log: np.ndarray,
    horizons: np.ndarray,
    cfg: ForecastingConfig,
) -> SmearingCalibrationResult:
    """Compute horizon-specific Duan (1983) smearing factors strictly from validation residuals.

    phi_h = mean_{V_h} exp(r_{im, w0, h}), where r = y_tilde^0 - y_hat^0.
    Handles non-finite residuals (excluded & counted), residual magnitude clipping against
    exp overflow, and insufficient sample guardrails.
    """
    y_v = np.asarray(y_val_log, dtype=float)
    y_p = np.asarray(y_pred_val_log, dtype=float)
    h_arr = np.asarray(horizons, dtype=int)

    raw_res = y_v - y_p
    max_abs = float(cfg.smearing.max_abs_log_residual)
    min_n = int(cfg.smearing.min_calibration_samples)

    nonfinite_count = int(np.sum(~np.isfinite(raw_res)))
    clipped_count = 0

    phi_map: Dict[int, float] = {}
    count_map: Dict[int, int] = {}
    fallback_h: List[int] = []

    for h in range(1, int(cfg.horizon_weeks) + 1):
        mask = (h_arr == h) & np.isfinite(raw_res)
        n_valid = int(np.sum(mask))
        count_map[h] = n_valid
        if n_valid < min_n:
            phi_map[h] = 1.0
            fallback_h.append(h)
            continue

        res_h = raw_res[mask]
        oob = np.abs(res_h) > max_abs
        if np.any(oob):
            clipped_count += int(np.sum(oob))
            res_h = np.clip(res_h, -max_abs, max_abs)

        phi_h = float(np.mean(np.exp(res_h)))
        if not np.isfinite(phi_h) or phi_h <= 0.0:
            phi_map[h] = 1.0
            fallback_h.append(h)
        else:
            phi_map[h] = phi_h

    return SmearingCalibrationResult(
        phi_by_horizon=phi_map,
        sample_count_by_horizon=count_map,
        nonfinite_residual_count=nonfinite_count,
        clipped_residual_count=clipped_count,
        fallback_horizons=tuple(fallback_h),
    )


def _make_failed_forecast_result(
    track_name: str,
    estimator_source: str,
    elapsed_sec: float,
    error_message: str,
    boundaries: Optional[ResolvedForecastBoundaries] = None,
) -> ForecastRunResult:
    return ForecastRunResult(
        track_name=track_name,
        estimator_source=estimator_source,
        status="failed",
        boundaries=boundaries,
        selected_model=None,
        validation_wape_by_model={},
        val_elasticities=None,
        full_elasticities=None,
        smearing=None,
        weekly_predictions=pd.DataFrame(),
        quarterly_predictions=pd.DataFrame(),
        warnings=(),
        elapsed_sec=elapsed_sec,
        error_message=error_message,
    )


def run_baseline_forecast(
    panel: HistoricalAccessiblePanel,
    future_planning: FuturePlanningFeatures,
    val_estimates: Mapping[int, SegmentEstimate],
    full_estimates: Mapping[int, SegmentEstimate],
    expected_segment_ids: Sequence[int],
    forecast_cfg: ForecastingConfig,
    econ_bounds: EconomicBoundsConfig,
    track_name: str,
    estimator_source: str,
    random_state: int = 0,
) -> ForecastRunResult:
    """Execute end-to-end chronological forecasting, selection, smearing, and Q* aggregation.

    Validation uses strictly w <= t_train for both elasticities and supervised training
    targets, evaluating across registered rolling origins in the validation window. Final
    planning refits ONLY the winning model on w <= t_hist with full historical elasticities,
    while applying Duan smearing calibrated strictly on validation residuals.
    """
    t0 = time.perf_counter()
    warnings_list: List[str] = []

    try:
        boundaries = resolve_forecast_boundaries(panel, future_planning, forecast_cfg)
        val_spec = validate_segment_estimates_for_forecast(
            estimates=val_estimates,
            expected_segment_ids=expected_segment_ids,
            estimation_window="train",
            econ_bounds=econ_bounds,
        )
        full_spec = validate_segment_estimates_for_forecast(
            estimates=full_estimates,
            expected_segment_ids=expected_segment_ids,
            estimation_window="hist",
            econ_bounds=econ_bounds,
        )
    except (InvalidElasticityError, ValueError) as exc:
        return _make_failed_forecast_result(
            track_name=track_name,
            estimator_source=estimator_source,
            elapsed_sec=time.perf_counter() - t0,
            error_message=str(exc),
        )

    # 1. Validation phase (w <= t_train for elasticities & supervised training targets)
    train_tensor = build_historical_tensor(
        panel=panel,
        econ_elasticities=val_spec.econ_elasticities,
        max_week=boundaries.t_train,
    )
    X_train, y_train, _ = build_supervised_training_frame(
        tensor=train_tensor,
        cutoff_week=boundaries.t_train,
        cfg=forecast_cfg,
    )
    X_val, y_val, meta_val = build_rolling_validation_frame(
        panel=panel,
        econ_val_elasticities=val_spec.econ_elasticities,
        rolling_origins=boundaries.rolling_validation_origins,
        cfg=forecast_cfg,
    )
    # Use val-boundary tensor bounded at t_hist strictly for F1 rolling origin lookback
    # (F1 itself enforces row-wise origin_week <= origin lookback).
    val_hist_tensor = build_historical_tensor(
        panel=panel,
        econ_elasticities=val_spec.econ_elasticities,
        max_week=boundaries.t_hist,
    )

    wapes: Dict[str, float] = {}
    val_preds_by_model: Dict[str, np.ndarray] = {}
    seed = int(forecast_cfg.seed_offset) + int(random_state)

    for model_name in FORECAST_MODEL_NAMES:
        fitted = _fit_candidate_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            cfg=forecast_cfg,
            seed=seed,
        )
        preds = _predict_candidate_model(
            model_name=model_name,
            fitted_model=fitted,
            X_df=X_val,
            meta_df=meta_val,
            tensor=val_hist_tensor,
            cfg=forecast_cfg,
        )
        val_preds_by_model[model_name] = preds
        wapes[model_name] = compute_wape(y_val, preds)

    # Select winning model strictly by validation WAPE (deterministic tie-break by list order)
    selected_model = min(FORECAST_MODEL_NAMES, key=lambda m: (wapes[m], FORECAST_MODEL_NAMES.index(m)))
    if not np.isfinite(wapes[selected_model]):
        return _make_failed_forecast_result(
            track_name=track_name,
            estimator_source=estimator_source,
            elapsed_sec=time.perf_counter() - t0,
            error_message=f"All candidate models produced non-finite validation WAPE: {wapes}",
            boundaries=boundaries,
        )

    # 2. Duan smearing calibrated strictly on out-of-sample validation residuals
    smearing = compute_horizon_duan_smearing(
        y_val_log=y_val,
        y_pred_val_log=val_preds_by_model[selected_model],
        horizons=meta_val[HORIZON_COL].to_numpy(dtype=int),
        cfg=forecast_cfg,
    )
    if smearing.nonfinite_residual_count > 0:
        warnings_list.append(
            f"smearing_nonfinite_residuals={smearing.nonfinite_residual_count}"
        )
    if smearing.clipped_residual_count > 0:
        warnings_list.append(
            f"smearing_clipped_residuals={smearing.clipped_residual_count}"
        )
    if smearing.fallback_horizons:
        warnings_list.append(
            f"smearing_fallback_horizons={list(smearing.fallback_horizons)}"
        )

    # 3. Full historical refit at w0 = t_hist using full_estimates
    full_tensor = build_historical_tensor(
        panel=panel,
        econ_elasticities=full_spec.econ_elasticities,
        max_week=boundaries.t_hist,
    )
    X_full, y_full, _ = build_supervised_training_frame(
        tensor=full_tensor,
        cutoff_week=boundaries.t_hist,
        cfg=forecast_cfg,
    )
    refit_model = _fit_candidate_model(
        model_name=selected_model,
        X_train=X_full,
        y_train=y_full,
        cfg=forecast_cfg,
        seed=seed,
    )
    X_fut, meta_fut = build_future_planning_frame(
        tensor=full_tensor,
        future=future_planning,
        cfg=forecast_cfg,
    )
    y_hat_fut_raw = _predict_candidate_model(
        model_name=selected_model,
        fitted_model=refit_model,
        X_df=X_fut,
        meta_df=meta_fut,
        tensor=full_tensor,
        cfg=forecast_cfg,
    )

    if not np.all(np.isfinite(y_hat_fut_raw)):
        return _make_failed_forecast_result(
            track_name=track_name,
            estimator_source=estimator_source,
            elapsed_sec=time.perf_counter() - t0,
            error_message="Non-finite future log prediction emitted after full historical refit",
            boundaries=boundaries,
        )

    min_lp = float(forecast_cfg.smearing.min_log_prediction)
    max_lp = float(forecast_cfg.smearing.max_log_prediction)
    oob_log = (y_hat_fut_raw < min_lp) | (y_hat_fut_raw > max_lp)
    if np.any(oob_log):
        warnings_list.append(f"clipped_future_log_predictions={int(np.sum(oob_log))}")
    y_hat_fut = np.clip(y_hat_fut_raw, min_lp, max_lp)

    horizons_fut = meta_fut[HORIZON_COL].to_numpy(dtype=int)
    phi_vec = np.array([smearing.phi_by_horizon[int(h)] for h in horizons_fut], dtype=float)
    mu0_hat_weekly = phi_vec * np.exp(y_hat_fut)

    if not (np.all(np.isfinite(mu0_hat_weekly)) and np.all(mu0_hat_weekly >= 0.0)):
        return _make_failed_forecast_result(
            track_name=track_name,
            estimator_source=estimator_source,
            elapsed_sec=time.perf_counter() - t0,
            error_message="Non-finite or negative expected weekly demand after smearing",
            boundaries=boundaries,
        )

    weekly_df = pd.DataFrame(
        {
            PRODUCT_COL: meta_fut[PRODUCT_COL].to_numpy(dtype=int),
            MARKET_COL: meta_fut[MARKET_COL].to_numpy(dtype=int),
            SEGMENT_COL: meta_fut[SEGMENT_COL].to_numpy(dtype=int),
            "week": meta_fut[TARGET_WEEK_COL].to_numpy(dtype=int),
            HORIZON_COL: horizons_fut,
            "y_hat_log": y_hat_fut,
            "phi_h": phi_vec,
            "mu0_hat_weekly": mu0_hat_weekly,
        }
    ).sort_values([PRODUCT_COL, MARKET_COL, "week"]).reset_index(drop=True)

    quarterly_df = (
        weekly_df.groupby([PRODUCT_COL, MARKET_COL, SEGMENT_COL], as_index=False)["mu0_hat_weekly"]
        .sum()
        .rename(columns={"mu0_hat_weekly": "mu0_hat_quarterly"})
        .sort_values([PRODUCT_COL, MARKET_COL])
        .reset_index(drop=True)
    )

    return ForecastRunResult(
        track_name=track_name,
        estimator_source=estimator_source,
        status="ok",
        boundaries=boundaries,
        selected_model=selected_model,
        validation_wape_by_model=wapes,
        val_elasticities=val_spec,
        full_elasticities=full_spec,
        smearing=smearing,
        weekly_predictions=weekly_df,
        quarterly_predictions=quarterly_df,
        warnings=tuple(warnings_list),
        elapsed_sec=time.perf_counter() - t0,
        error_message="",
    )


def run_operational_forecast_tracks(
    panel: HistoricalAccessiblePanel,
    future_planning: FuturePlanningFeatures,
    val_estimates_by_estimator: Mapping[str, Mapping[int, SegmentEstimate]],
    full_estimates_by_estimator: Mapping[str, Mapping[int, SegmentEstimate]],
    expected_segment_ids: Sequence[int],
    forecast_cfg: ForecastingConfig,
    econ_bounds: EconomicBoundsConfig,
    shared_reference_estimator: str = "M3_DoubleML_PLR",
    random_state: int = 0,
) -> OperationalForecastSuite:
    """Run both operational forecasting tracks cleanly separated.

    1. Shared-Baseline Operational Track: computes ONE shared forecast using the registered
       DML reference elasticity (shared_reference_estimator) for identical baseline demand
       across M1/M2/M3 downstream comparisons.
    2. Estimator-Specific Operational Track: computes separate forecasts driven by each
       estimator's own validation and full-history elasticities.
    """
    if shared_reference_estimator not in val_estimates_by_estimator:
        raise InvalidElasticityError(
            f"Shared reference estimator '{shared_reference_estimator}' missing from val_estimates"
        )
    if shared_reference_estimator not in full_estimates_by_estimator:
        raise InvalidElasticityError(
            f"Shared reference estimator '{shared_reference_estimator}' missing from full_estimates"
        )

    specific_results: Dict[str, ForecastRunResult] = {}
    for est_name in sorted(val_estimates_by_estimator.keys()):
        if est_name not in full_estimates_by_estimator:
            raise InvalidElasticityError(
                f"Estimator '{est_name}' missing from full_estimates_by_estimator"
            )
        specific_results[est_name] = run_baseline_forecast(
            panel=panel,
            future_planning=future_planning,
            val_estimates=val_estimates_by_estimator[est_name],
            full_estimates=full_estimates_by_estimator[est_name],
            expected_segment_ids=expected_segment_ids,
            forecast_cfg=forecast_cfg,
            econ_bounds=econ_bounds,
            track_name="estimator_specific",
            estimator_source=est_name,
            random_state=random_state,
        )

    # Reuse the shared reference computation with explicit shared_baseline tag
    # (run identically via the registered common reference without ever inspecting oracle).
    ref_res = specific_results[shared_reference_estimator]
    shared_result = ForecastRunResult(
        track_name="shared_baseline",
        estimator_source=shared_reference_estimator,
        status=ref_res.status,
        boundaries=ref_res.boundaries,
        selected_model=ref_res.selected_model,
        validation_wape_by_model=dict(ref_res.validation_wape_by_model),
        val_elasticities=ref_res.val_elasticities,
        full_elasticities=ref_res.full_elasticities,
        smearing=ref_res.smearing,
        weekly_predictions=ref_res.weekly_predictions.copy(),
        quarterly_predictions=ref_res.quarterly_predictions.copy(),
        warnings=ref_res.warnings,
        elapsed_sec=ref_res.elapsed_sec,
        error_message=ref_res.error_message,
    )

    return OperationalForecastSuite(
        shared_baseline=shared_result,
        estimator_specific=specific_results,
    )
