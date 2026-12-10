"""Strict feature allowlist, window boundaries, and truth-isolation for forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Tuple

import pandas as pd

from causal_pricing.config import ForecastingConfig
from causal_pricing.dgp.boundaries import (
    FuturePlanningFeatures,
    HistoricalAccessiblePanel,
    TRUTH_ONLY_COLUMNS,
    assert_no_truth_columns,
)


PRODUCT_COL: str = "product_id"
MARKET_COL: str = "market_id"
SEGMENT_COL: str = "segment_id"
WEEK_COL: str = "week"
HORIZON_COL: str = "horizon"
ORIGIN_WEEK_COL: str = "origin_week"
TARGET_WEEK_COL: str = "target_week"

OUTCOME_COL: str = "log_sales"
TREATMENT_COL: str = "log_discount_treat"
ADJUSTED_TARGET_COL: str = "y_tilde_0"

FORECAST_LAG_FEATURES: Tuple[str, ...] = (
    "y_tilde_lag0",
    "y_tilde_lag1",
    "y_tilde_lag3",
    "y_tilde_lag51",
    "y_tilde_roll13_mean",
)

FORECAST_ORIGIN_STATE_FEATURES: Tuple[str, ...] = (
    "x_macro_origin",
    "x_inv_origin",
)

FORECAST_PERSISTENT_FEATURES: Tuple[str, ...] = (
    "mkt_gdp",
    "mkt_log_size",
    "mkt_ev_ready",
    "mkt_tax",
    "prod_log_price",
    "prod_ev_score",
    "prod_co2_std",
)

FORECAST_CALENDAR_FEATURES: Tuple[str, ...] = (
    "x_age",
    "sin_annual",
    "cos_annual",
    "sin_semi",
    "cos_semi",
    "week_scaled",
)

FORECAST_CATEGORICAL_FEATURES: Tuple[str, ...] = (
    PRODUCT_COL,
    SEGMENT_COL,
)

FORECAST_NUMERIC_FEATURES: Tuple[str, ...] = (
    FORECAST_LAG_FEATURES
    + FORECAST_ORIGIN_STATE_FEATURES
    + FORECAST_PERSISTENT_FEATURES
    + FORECAST_CALENDAR_FEATURES
    + (HORIZON_COL,)
)

# Complete explicit feature allowlist passed into F2 (Ridge) and F3 (HGB).
# market_id is deliberately excluded from predictive features (used only as key).
FORECAST_FEATURE_ALLOWLIST: Tuple[str, ...] = (
    FORECAST_NUMERIC_FEATURES + FORECAST_CATEGORICAL_FEATURES
)

FORBIDDEN_FORECAST_INPUT_FEATURES: FrozenSet[str] = TRUTH_ONLY_COLUMNS | frozenset(
    {
        "x_macro",
        "x_comp",
        "x_inv",
        "discount_rate",
        "log_discount_treat",
        "unit_sales",
        "log_sales",
        "market_id",
        "list_price",
        "unit_cost",
        "baseline_margin_ratio",
        "co2_g_km",
        "powertrain",
        "origin_week",
        "target_week",
        "y_tilde_0",
    }
)


@dataclass(frozen=True)
class ResolvedForecastBoundaries:
    """Configuration-aligned week boundaries for chronological forecasting."""

    t_hist: int
    t_train: int
    t_val: int
    t_plan: int
    val_start: int
    val_end: int
    plan_start: int
    plan_end: int
    rolling_validation_origins: Tuple[int, ...]
    min_origin_week: int


def resolve_forecast_boundaries(
    panel: HistoricalAccessiblePanel,
    future: FuturePlanningFeatures,
    cfg: ForecastingConfig,
) -> ResolvedForecastBoundaries:
    """Resolve configuration-specific train, rolling validation, and planning boundaries.

    Explicitly avoids hard-coding Main week cutoffs so Dev/Fallback-Mid (1..78 / 79..104 /
    105..117, rolling origins {78, 85, 91}) and Main (1..182 / 183..208 / 209..221,
    rolling origins {182, 189, 195}) map consistently from panel metadata.
    """
    t_hist = int(panel.t_hist)
    t_train = int(panel.t_train)
    t_val = t_hist - t_train
    t_plan = int(future.t_plan)

    if t_train <= 0 or t_val <= 0:
        raise ValueError(f"Invalid split: t_train={t_train}, t_hist={t_hist}")
    if future.forecast_origin_week != t_hist:
        raise ValueError(
            f"Origin mismatch: future.forecast_origin_week={future.forecast_origin_week} != t_hist={t_hist}"
        )
    if t_plan != cfg.horizon_weeks:
        raise ValueError(
            f"Planning horizon mismatch: future.t_plan={t_plan} != cfg.horizon_weeks={cfg.horizon_weeks}"
        )

    origins = tuple(t_train + int(off) for off in cfg.rolling_origin_offsets)
    for w0 in origins:
        if w0 < cfg.features.min_origin_week:
            raise ValueError(
                f"Rolling validation origin w0={w0} < min_origin_week={cfg.features.min_origin_week}"
            )
        if w0 + 1 <= t_train:
            raise ValueError(f"Rolling validation origin w0={w0} predicts inside train window")
        if w0 + t_plan > t_hist:
            raise ValueError(
                f"Rolling validation origin w0={w0} + t_plan={t_plan} exceeds t_hist={t_hist}"
            )

    return ResolvedForecastBoundaries(
        t_hist=t_hist,
        t_train=t_train,
        t_val=t_val,
        t_plan=t_plan,
        val_start=t_train + 1,
        val_end=t_hist,
        plan_start=t_hist + 1,
        plan_end=t_hist + t_plan,
        rolling_validation_origins=origins,
        min_origin_week=int(cfg.features.min_origin_week),
    )


def validate_forecast_feature_matrix(df: pd.DataFrame, context: str) -> None:
    """Enforce exact forecasting feature allowlist and zero truth/forbidden leakage."""
    assert_no_truth_columns(df, context)
    forbidden_present = FORBIDDEN_FORECAST_INPUT_FEATURES.intersection(df.columns)
    if forbidden_present:
        raise ValueError(
            f"Forbidden columns present in {context}: {sorted(forbidden_present)}"
        )
    expected = set(FORECAST_FEATURE_ALLOWLIST)
    actual = set(df.columns)
    if actual != expected:
        extra = sorted(actual - expected)
        missing = sorted(expected - actual)
        raise ValueError(
            f"Feature allowlist mismatch in {context}: extra={extra}, missing={missing}"
        )
    if df.isna().any().any():
        raise ValueError(f"NaN values detected in forecast features ({context})")
