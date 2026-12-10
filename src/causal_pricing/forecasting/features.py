"""Discount-adjusted targets and strictly origin-causal weekly feature construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from causal_pricing.config import EconomicBoundsConfig, ForecastingConfig
from causal_pricing.dgp.boundaries import (
    FuturePlanningFeatures,
    HistoricalAccessiblePanel,
    assert_no_truth_columns,
)
from causal_pricing.estimation.inference import SegmentEstimate
from causal_pricing.forecasting.boundaries import (
    ADJUSTED_TARGET_COL,
    FORECAST_CALENDAR_FEATURES,
    FORECAST_FEATURE_ALLOWLIST,
    FORECAST_PERSISTENT_FEATURES,
    HORIZON_COL,
    MARKET_COL,
    ORIGIN_WEEK_COL,
    OUTCOME_COL,
    PRODUCT_COL,
    SEGMENT_COL,
    TARGET_WEEK_COL,
    TREATMENT_COL,
    WEEK_COL,
    validate_forecast_feature_matrix,
)


class InvalidElasticityError(ValueError):
    """Raised when segment elasticity inputs are missing, failed, non-finite, or invalid."""


@dataclass(frozen=True)
class ForecastElasticitySpec:
    """Validated segment elasticities distinguishing statistical vs economic deployment values."""

    estimator_name: str
    estimation_window: str
    stat_elasticities: Dict[int, float]
    econ_elasticities: Dict[int, float]


@dataclass(frozen=True)
class HistoricalPanelTensor:
    """Contiguous (n_products, n_markets, t_avail) representation up to max_week."""

    max_week: int
    n_products: int
    n_markets: int
    segment_by_product: np.ndarray        # (n_p,)
    y_tilde: np.ndarray                   # (n_p, n_m, max_week)
    x_macro: np.ndarray                   # (n_p, n_m, max_week)
    x_inv: np.ndarray                     # (n_p, n_m, max_week)
    x_age: np.ndarray                     # (n_p, n_m, max_week)
    sin_annual: np.ndarray                # (n_p, n_m, max_week)
    cos_annual: np.ndarray                # (n_p, n_m, max_week)
    sin_semi: np.ndarray                  # (n_p, n_m, max_week)
    cos_semi: np.ndarray                  # (n_p, n_m, max_week)
    week_scaled: np.ndarray               # (n_p, n_m, max_week)
    persistent: Dict[str, np.ndarray]     # col -> (n_p, n_m)


def validate_segment_estimates_for_forecast(
    estimates: Mapping[int, SegmentEstimate],
    expected_segment_ids: Sequence[int],
    estimation_window: str,
    econ_bounds: EconomicBoundsConfig,
) -> ForecastElasticitySpec:
    """Validate segment estimates and extract separate statistical and economic coefficients."""
    if not estimates:
        raise InvalidElasticityError("Segment estimates mapping is empty")

    estimator_names = {est.estimator_name for est in estimates.values()}
    if len(estimator_names) != 1:
        raise InvalidElasticityError(
            f"Inconsistent estimator names in forecast spec: {sorted(estimator_names)}"
        )
    est_name = next(iter(estimator_names))

    stat_map: Dict[int, float] = {}
    econ_map: Dict[int, float] = {}
    for sid in expected_segment_ids:
        sid_int = int(sid)
        if sid_int not in estimates:
            raise InvalidElasticityError(
                f"Missing segment_id={sid_int} in elasticity estimates ({estimation_window})"
            )
        est = estimates[sid_int]
        if est.status != "ok":
            raise InvalidElasticityError(
                f"Segment {sid_int} estimate status is '{est.status}' ({est.error_message})"
            )
        if not np.isfinite(est.theta_hat) or not np.isfinite(est.econ_point):
            raise InvalidElasticityError(
                f"Non-finite elasticity for segment {sid_int}: "
                f"theta_hat={est.theta_hat}, econ_point={est.econ_point}"
            )
        if est.econ_point < econ_bounds.min_elasticity or est.econ_point > econ_bounds.max_elasticity:
            raise InvalidElasticityError(
                f"Economic elasticity {est.econ_point} outside admissible range "
                f"[{econ_bounds.min_elasticity}, {econ_bounds.max_elasticity}] for segment {sid_int}"
            )
        stat_map[sid_int] = float(est.theta_hat)
        econ_map[sid_int] = float(est.econ_point)

    return ForecastElasticitySpec(
        estimator_name=est_name,
        estimation_window=estimation_window,
        stat_elasticities=stat_map,
        econ_elasticities=econ_map,
    )


def compute_discount_adjusted_log_demand(
    df: pd.DataFrame,
    econ_elasticities: Mapping[int, float],
) -> np.ndarray:
    """Compute y_tilde^0 = y - eps_s(i)^econ * tau strictly without oracle leakage."""
    assert_no_truth_columns(df, "discount_adjusted_target")
    seg_ids = df[SEGMENT_COL].to_numpy(dtype=int)
    eps = np.empty(len(df), dtype=float)
    for idx, sid in enumerate(seg_ids):
        if int(sid) not in econ_elasticities:
            raise InvalidElasticityError(f"Missing elasticity for segment_id={sid}")
        eps[idx] = float(econ_elasticities[int(sid)])
    if not np.all(np.isfinite(eps)):
        raise InvalidElasticityError("Non-finite elasticity encountered during discount stripping")

    y = df[OUTCOME_COL].to_numpy(dtype=float)
    tau = df[TREATMENT_COL].to_numpy(dtype=float)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(tau))):
        raise ValueError("Non-finite log_sales or log_discount_treat in discount stripping")

    return y - eps * tau


def build_historical_tensor(
    panel: HistoricalAccessiblePanel,
    econ_elasticities: Mapping[int, float],
    max_week: int,
) -> HistoricalPanelTensor:
    """Slice panel strictly to week <= max_week and construct aligned 3D arrays."""
    if max_week < 1 or max_week > panel.t_hist:
        raise ValueError(f"max_week={max_week} outside historical bounds [1, {panel.t_hist}]")

    sub = panel.df.loc[panel.df[WEEK_COL] <= int(max_week)].copy()
    assert_no_truth_columns(sub, "build_historical_tensor")
    sub[ADJUSTED_TARGET_COL] = compute_discount_adjusted_log_demand(sub, econ_elasticities)

    sub = sub.sort_values([PRODUCT_COL, MARKET_COL, WEEK_COL]).reset_index(drop=True)
    n_p = int(sub[PRODUCT_COL].nunique())
    n_m = int(sub[MARKET_COL].nunique())
    w_min = int(sub[WEEK_COL].min())
    w_max = int(sub[WEEK_COL].max())
    if w_min != 1 or w_max != int(max_week):
        raise ValueError(f"Contiguous weeks [1, {max_week}] required, got [{w_min}, {w_max}]")

    expected_rows = n_p * n_m * int(max_week)
    if len(sub) != expected_rows:
        raise ValueError(f"Expected complete grid of {expected_rows} rows, got {len(sub)}")

    # Verify exact lexicographic grid ordering (product_id, market_id, week)
    p_arr = sub[PRODUCT_COL].to_numpy(dtype=int).reshape(n_p, n_m, max_week)
    m_arr = sub[MARKET_COL].to_numpy(dtype=int).reshape(n_p, n_m, max_week)
    w_arr = sub[WEEK_COL].to_numpy(dtype=int).reshape(n_p, n_m, max_week)
    if not (
        np.array_equal(p_arr[:, 0, 0], np.arange(n_p))
        and np.array_equal(m_arr[0, :, 0], np.arange(n_m))
        and np.array_equal(w_arr[0, 0, :], np.arange(1, max_week + 1))
    ):
        raise ValueError("Historical panel IDs must form contiguous 0-based products/markets and 1-based weeks")

    seg_by_prod = sub[SEGMENT_COL].to_numpy(dtype=int).reshape(n_p, n_m, max_week)[:, 0, 0].copy()

    def _to_3d(col: str) -> np.ndarray:
        return sub[col].to_numpy(dtype=float).reshape(n_p, n_m, max_week)

    persistent = {
        col: _to_3d(col)[:, :, 0].copy() for col in FORECAST_PERSISTENT_FEATURES
    }

    return HistoricalPanelTensor(
        max_week=int(max_week),
        n_products=n_p,
        n_markets=n_m,
        segment_by_product=seg_by_prod,
        y_tilde=_to_3d(ADJUSTED_TARGET_COL),
        x_macro=_to_3d("x_macro"),
        x_inv=_to_3d("x_inv"),
        x_age=_to_3d("x_age"),
        sin_annual=_to_3d("sin_annual"),
        cos_annual=_to_3d("cos_annual"),
        sin_semi=_to_3d("sin_semi"),
        cos_semi=_to_3d("cos_semi"),
        week_scaled=_to_3d("week_scaled"),
        persistent=persistent,
    )


def _compute_deterministic_calendar_for_week(
    n_products: int,
    n_markets: int,
    target_week: int,
    t_hist: int,
) -> Dict[str, np.ndarray]:
    """Compute exact known-in-advance deterministic calendar and lifecycle features at target_week."""
    phi_phase = np.floor(np.arange(n_products) * t_hist / n_products).astype(int)
    x_age_i = ((int(target_week) - 1 + phi_phase) % int(t_hist)) / float(t_hist - 1)
    x_age_grid = np.broadcast_to(x_age_i[:, None], (n_products, n_markets)).ravel()

    n_pairs = n_products * n_markets
    return {
        "x_age": x_age_grid,
        "sin_annual": np.full(n_pairs, float(np.sin(2.0 * np.pi * target_week / 52.0))),
        "cos_annual": np.full(n_pairs, float(np.cos(2.0 * np.pi * target_week / 52.0))),
        "sin_semi": np.full(n_pairs, float(np.sin(4.0 * np.pi * target_week / 52.0))),
        "cos_semi": np.full(n_pairs, float(np.cos(4.0 * np.pi * target_week / 52.0))),
        "week_scaled": np.full(n_pairs, float(target_week / float(t_hist))),
    }


def _extract_origin_horizon_block(
    tensor: HistoricalPanelTensor,
    origin_week: int,
    horizon: int,
    trailing_mean_window: int,
    t_hist: int,
    future_calendar_row_slice: Optional[pd.DataFrame] = None,
    use_deterministic_calendar: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build exact feature matrix and metadata keys for one (origin_week, horizon) pair."""
    if origin_week < 52 or origin_week > tensor.max_week:
        raise ValueError(
            f"origin_week={origin_week} out of valid range [52, {tensor.max_week}]"
        )
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    target_week = origin_week + horizon
    n_p = tensor.n_products
    n_m = tensor.n_markets
    n_pairs = n_p * n_m
    idx_orig = origin_week - 1  # 0-based index for week origin_week

    # Strictly origin-local lags (all week indices <= origin_week)
    lag0 = tensor.y_tilde[:, :, idx_orig].ravel()
    lag1 = tensor.y_tilde[:, :, idx_orig - 1].ravel()
    lag3 = tensor.y_tilde[:, :, idx_orig - 3].ravel()
    lag51 = tensor.y_tilde[:, :, idx_orig - 51].ravel()
    roll13 = tensor.y_tilde[:, :, idx_orig - trailing_mean_window + 1 : idx_orig + 1].mean(axis=2).ravel()

    # Origin-frozen dynamic covariates
    x_macro_origin = tensor.x_macro[:, :, idx_orig].ravel()
    x_inv_origin = tensor.x_inv[:, :, idx_orig].ravel()

    p_grid, m_grid = np.meshgrid(np.arange(n_p), np.arange(n_m), indexing="ij")
    p_flat = p_grid.ravel()
    m_flat = m_grid.ravel()
    seg_flat = tensor.segment_by_product[p_flat]

    feat_dict: Dict[str, np.ndarray] = {
        "y_tilde_lag0": lag0,
        "y_tilde_lag1": lag1,
        "y_tilde_lag3": lag3,
        "y_tilde_lag51": lag51,
        "y_tilde_roll13_mean": roll13,
        "x_macro_origin": x_macro_origin,
        "x_inv_origin": x_inv_origin,
    }
    for col in FORECAST_PERSISTENT_FEATURES:
        feat_dict[col] = tensor.persistent[col].ravel()

    if future_calendar_row_slice is not None:
        assert_no_truth_columns(future_calendar_row_slice, "future_calendar_row_slice")
        ordered = future_calendar_row_slice.sort_values([PRODUCT_COL, MARKET_COL]).reset_index(drop=True)
        if len(ordered) != n_pairs:
            raise ValueError(
                f"Expected {n_pairs} rows in future slice for week={target_week}, got {len(ordered)}"
            )
        if not (
            np.array_equal(ordered[PRODUCT_COL].to_numpy(dtype=int), p_flat)
            and np.array_equal(ordered[MARKET_COL].to_numpy(dtype=int), m_flat)
        ):
            raise ValueError("Key alignment mismatch in future planning slice")
        if not (
            np.allclose(ordered["x_macro_origin"].to_numpy(dtype=float), x_macro_origin, rtol=0.0, atol=1e-12)
            and np.allclose(ordered["x_inv_origin"].to_numpy(dtype=float), x_inv_origin, rtol=0.0, atol=1e-12)
        ):
            raise ValueError("FuturePlanningFeatures origin states disagree with HistoricalAccessiblePanel origin")
        for col in FORECAST_CALENDAR_FEATURES:
            feat_dict[col] = ordered[col].to_numpy(dtype=float)
    elif use_deterministic_calendar:
        cal = _compute_deterministic_calendar_for_week(
            n_products=n_p,
            n_markets=n_m,
            target_week=target_week,
            t_hist=t_hist,
        )
        for col in FORECAST_CALENDAR_FEATURES:
            feat_dict[col] = cal[col]
    else:
        if target_week > tensor.max_week:
            raise ValueError(
                f"target_week={target_week} exceeds tensor.max_week={tensor.max_week}"
            )
        idx_tgt = target_week - 1
        feat_dict["x_age"] = tensor.x_age[:, :, idx_tgt].ravel()
        feat_dict["sin_annual"] = tensor.sin_annual[:, :, idx_tgt].ravel()
        feat_dict["cos_annual"] = tensor.cos_annual[:, :, idx_tgt].ravel()
        feat_dict["sin_semi"] = tensor.sin_semi[:, :, idx_tgt].ravel()
        feat_dict["cos_semi"] = tensor.cos_semi[:, :, idx_tgt].ravel()
        feat_dict["week_scaled"] = tensor.week_scaled[:, :, idx_tgt].ravel()

    feat_dict[HORIZON_COL] = np.full(n_pairs, horizon, dtype=int)
    feat_dict[PRODUCT_COL] = p_flat
    feat_dict[SEGMENT_COL] = seg_flat

    X_df = pd.DataFrame(feat_dict, columns=list(FORECAST_FEATURE_ALLOWLIST))
    meta_df = pd.DataFrame(
        {
            PRODUCT_COL: p_flat,
            MARKET_COL: m_flat,
            SEGMENT_COL: seg_flat,
            ORIGIN_WEEK_COL: np.full(n_pairs, origin_week, dtype=int),
            HORIZON_COL: np.full(n_pairs, horizon, dtype=int),
            TARGET_WEEK_COL: np.full(n_pairs, target_week, dtype=int),
        }
    )
    return X_df, meta_df


def build_supervised_training_frame(
    tensor: HistoricalPanelTensor,
    cutoff_week: int,
    cfg: ForecastingConfig,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Construct chronological supervised training examples with target_week <= cutoff_week.

    Guarantees that neither training features nor training targets cross past cutoff_week.
    """
    if cutoff_week > tensor.max_week:
        raise ValueError(f"cutoff_week={cutoff_week} > tensor.max_week={tensor.max_week}")
    min_orig = int(cfg.features.min_origin_week)
    trail_w = int(cfg.features.trailing_mean_window)
    h_max = int(cfg.horizon_weeks)

    x_chunks: List[pd.DataFrame] = []
    meta_chunks: List[pd.DataFrame] = []
    y_chunks: List[np.ndarray] = []

    for h in range(1, h_max + 1):
        max_orig_h = cutoff_week - h
        for w0 in range(min_orig, max_orig_h + 1):
            w_tgt = w0 + h
            if w_tgt > cutoff_week:
                raise AssertionError("Training target leaked beyond cutoff_week")
            x_blk, meta_blk = _extract_origin_horizon_block(
                tensor=tensor,
                origin_week=w0,
                horizon=h,
                trailing_mean_window=trail_w,
                t_hist=tensor.max_week,
                future_calendar_row_slice=None,
                use_deterministic_calendar=False,
            )
            y_blk = tensor.y_tilde[:, :, w_tgt - 1].ravel()
            x_chunks.append(x_blk)
            meta_chunks.append(meta_blk)
            y_chunks.append(y_blk)

    if not x_chunks:
        raise ValueError(
            f"No supervised training rows available for cutoff_week={cutoff_week}, min_origin_week={min_orig}"
        )

    X_train = pd.concat(x_chunks, ignore_index=True)
    meta_train = pd.concat(meta_chunks, ignore_index=True)
    y_train = np.concatenate(y_chunks, axis=0)
    validate_forecast_feature_matrix(X_train, f"supervised_train(cutoff={cutoff_week})")
    return X_train, y_train, meta_train


def build_rolling_validation_frame(
    panel: HistoricalAccessiblePanel,
    econ_val_elasticities: Mapping[int, float],
    rolling_origins: Sequence[int],
    cfg: ForecastingConfig,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Construct out-of-sample rolling validation examples across registered origins.

    For each rolling origin w0, feature construction strictly slices historical data to
    week <= w0 (impossible for weeks > w0 to affect origin features), while target y_tilde
    at w0 + h uses validation-boundary econ_val_elasticities (fitted on w <= t_train).
    """
    trail_w = int(cfg.features.trailing_mean_window)
    h_max = int(cfg.horizon_weeks)

    x_chunks: List[pd.DataFrame] = []
    meta_chunks: List[pd.DataFrame] = []
    y_chunks: List[np.ndarray] = []

    full_tensor = build_historical_tensor(
        panel=panel,
        econ_elasticities=econ_val_elasticities,
        max_week=panel.t_hist,
    )

    for w0 in rolling_origins:
        origin_tensor = build_historical_tensor(
            panel=panel,
            econ_elasticities=econ_val_elasticities,
            max_week=int(w0),
        )
        for h in range(1, h_max + 1):
            w_tgt = int(w0) + h
            if w_tgt > panel.t_hist:
                raise ValueError(
                    f"Validation target week {w_tgt} exceeds panel.t_hist={panel.t_hist}"
                )
            x_blk, meta_blk = _extract_origin_horizon_block(
                tensor=origin_tensor,
                origin_week=int(w0),
                horizon=h,
                trailing_mean_window=trail_w,
                t_hist=panel.t_hist,
                future_calendar_row_slice=None,
                use_deterministic_calendar=True,
            )
            y_blk = full_tensor.y_tilde[:, :, w_tgt - 1].ravel()
            x_chunks.append(x_blk)
            meta_chunks.append(meta_blk)
            y_chunks.append(y_blk)

    X_val = pd.concat(x_chunks, ignore_index=True)
    meta_val = pd.concat(meta_chunks, ignore_index=True)
    y_val = np.concatenate(y_chunks, axis=0)
    validate_forecast_feature_matrix(X_val, "rolling_validation")
    return X_val, y_val, meta_val


def build_future_planning_frame(
    tensor: HistoricalPanelTensor,
    future: FuturePlanningFeatures,
    cfg: ForecastingConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build prediction feature matrix for Q* = t_hist+1 .. t_hist+13 from origin w0=t_hist."""
    if future.forecast_origin_week != tensor.max_week:
        raise ValueError(
            f"future.forecast_origin_week={future.forecast_origin_week} != tensor.max_week={tensor.max_week}"
        )
    assert_no_truth_columns(future.df, "build_future_planning_frame")
    trail_w = int(cfg.features.trailing_mean_window)
    w0 = future.forecast_origin_week

    x_chunks: List[pd.DataFrame] = []
    meta_chunks: List[pd.DataFrame] = []
    for h in range(1, int(cfg.horizon_weeks) + 1):
        w_tgt = w0 + h
        fut_h = future.df.loc[future.df[WEEK_COL] == w_tgt]
        x_blk, meta_blk = _extract_origin_horizon_block(
            tensor=tensor,
            origin_week=w0,
            horizon=h,
            trailing_mean_window=trail_w,
            t_hist=tensor.max_week,
            future_calendar_row_slice=fut_h,
            use_deterministic_calendar=False,
        )
        x_chunks.append(x_blk)
        meta_chunks.append(meta_blk)

    X_fut = pd.concat(x_chunks, ignore_index=True)
    meta_fut = pd.concat(meta_chunks, ignore_index=True)
    validate_forecast_feature_matrix(X_fut, "future_planning")
    return X_fut, meta_fut
