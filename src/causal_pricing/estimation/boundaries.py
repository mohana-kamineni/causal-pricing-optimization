"""Explicit feature allowlist and strict information boundaries for causal estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Tuple

import numpy as np
import pandas as pd

from causal_pricing.dgp.boundaries import (
    HistoricalAccessiblePanel,
    TRUTH_ONLY_COLUMNS,
    assert_no_truth_columns,
)


OUTCOME_COL: str = "log_sales"
TREATMENT_COL: str = "log_discount_treat"
CLUSTER_COL: str = "market_id"
SEGMENT_COL: str = "segment_id"
PRODUCT_COL: str = "product_id"
WEEK_COL: str = "week"

# Accessible persistent market features (no raw market_id one-hots under market-grouped CV)
MARKET_FEATURES: Tuple[str, ...] = (
    "mkt_gdp",
    "mkt_log_size",
    "mkt_ev_ready",
    "mkt_tax",
)

# Accessible persistent product attributes
PRODUCT_CONTINUOUS_FEATURES: Tuple[str, ...] = (
    "prod_log_price",
    "prod_ev_score",
    "prod_co2_std",
)

# Accessible time-varying covariates
TIME_VARYING_FEATURES: Tuple[str, ...] = (
    "x_macro",
    "x_comp",
    "x_inv",
    "x_age",
)

# Deterministic calendar harmonics and scaled time
CALENDAR_FEATURES: Tuple[str, ...] = (
    "sin_annual",
    "cos_annual",
    "sin_semi",
    "cos_semi",
    "week_scaled",
)

# Full continuous allowlist for nuisance learners (M3)
DML_CONTINUOUS_FEATURES: Tuple[str, ...] = (
    MARKET_FEATURES
    + PRODUCT_CONTINUOUS_FEATURES
    + TIME_VARYING_FEATURES
    + CALENDAR_FEATURES
)

# Adjusted OLS (M2) continuous features: excludes product-only time-invariant columns
# because full within-segment product_id fixed-effect dummies span them exactly.
OLS_ADJUSTED_CONTINUOUS_FEATURES: Tuple[str, ...] = (
    MARKET_FEATURES
    + TIME_VARYING_FEATURES
    + CALENDAR_FEATURES
)

FORBIDDEN_ESTIMATOR_COLUMNS: FrozenSet[str] = TRUTH_ONLY_COLUMNS | frozenset(
    {
        "unit_sales",       # outcome-derived
        "discount_rate",    # treatment-derived
        "horizon",          # future-only column
        "x_macro_origin",   # future-planning column
        "x_inv_origin",     # future-planning column
    }
)


@dataclass(frozen=True)
class SegmentEstimationFrame:
    """Validated, boundary-enforced segment slice ready for M1/M2/M3 estimation."""

    segment_id: int
    df: pd.DataFrame
    max_week: int
    n_clusters: int

    @property
    def y(self) -> np.ndarray:
        return self.df[OUTCOME_COL].to_numpy(dtype=float)

    @property
    def d(self) -> np.ndarray:
        return self.df[TREATMENT_COL].to_numpy(dtype=float)

    @property
    def clusters(self) -> np.ndarray:
        return self.df[CLUSTER_COL].to_numpy(dtype=int)


def prepare_segment_estimation_frame(
    panel: HistoricalAccessiblePanel,
    segment_id: int,
    estimation_window: str = "hist",
) -> SegmentEstimationFrame:
    """Slice HistoricalAccessiblePanel strictly to allowed columns and estimation window."""
    if estimation_window == "hist":
        max_week = panel.t_hist
        base_df = panel.df
    elif estimation_window == "train":
        max_week = panel.t_train
        base_df = panel.train_view
    else:
        raise ValueError(f"Unsupported estimation_window: {estimation_window}")

    assert_no_truth_columns(base_df, "estimator input")

    if int(base_df[WEEK_COL].max()) > max_week or int(base_df[WEEK_COL].min()) < 1:
        raise ValueError(f"Estimation window violated: weeks outside [1, {max_week}]")

    seg_df = base_df.loc[base_df[SEGMENT_COL] == int(segment_id)].copy()
    if seg_df.empty:
        raise ValueError(f"No rows found for segment_id={segment_id}")

    seg_df = seg_df.sort_values([PRODUCT_COL, CLUSTER_COL, WEEK_COL]).reset_index(drop=True)

    # Retain strictly the explicit allowlist + identifier/target/cluster columns
    allowed_cols = (
        [PRODUCT_COL, CLUSTER_COL, SEGMENT_COL, WEEK_COL, OUTCOME_COL, TREATMENT_COL]
        + list(DML_CONTINUOUS_FEATURES)
    )
    missing = [c for c in allowed_cols if c not in seg_df.columns]
    if missing:
        raise ValueError(f"Missing required estimator columns: {missing}")

    clean_df = seg_df[allowed_cols].copy()
    if clean_df.isna().any().any():
        raise ValueError("NaN detected in prepared estimator frame")

    leaked_forbidden = FORBIDDEN_ESTIMATOR_COLUMNS.intersection(clean_df.columns)
    if leaked_forbidden:
        raise ValueError(f"Forbidden columns present in estimator frame: {sorted(leaked_forbidden)}")

    n_clusters = int(clean_df[CLUSTER_COL].nunique())
    return SegmentEstimationFrame(
        segment_id=int(segment_id),
        df=clean_df,
        max_week=int(max_week),
        n_clusters=n_clusters,
    )
