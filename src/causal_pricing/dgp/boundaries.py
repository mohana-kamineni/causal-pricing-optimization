"""Explicit data schemas and strict access-boundary enforcement for Gate 1B+."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Tuple

import numpy as np
import pandas as pd


ACCESSIBLE_HISTORICAL_COLUMNS: Tuple[str, ...] = (
    "product_id",
    "market_id",
    "segment_id",
    "week",
    "list_price",
    "unit_cost",
    "baseline_margin_ratio",
    "co2_g_km",
    "powertrain",
    "mkt_gdp",
    "mkt_log_size",
    "mkt_ev_ready",
    "mkt_tax",
    "prod_log_price",
    "prod_ev_score",
    "prod_co2_std",
    "x_macro",
    "x_comp",
    "x_inv",
    "x_age",
    "sin_annual",
    "cos_annual",
    "sin_semi",
    "cos_semi",
    "week_scaled",
    "discount_rate",
    "log_discount_treat",
    "unit_sales",
    "log_sales",
)

FUTURE_PLANNING_COLUMNS: Tuple[str, ...] = (
    "product_id",
    "market_id",
    "segment_id",
    "week",
    "horizon",
    "list_price",
    "unit_cost",
    "baseline_margin_ratio",
    "co2_g_km",
    "powertrain",
    "mkt_gdp",
    "mkt_log_size",
    "mkt_ev_ready",
    "mkt_tax",
    "prod_log_price",
    "prod_ev_score",
    "prod_co2_std",
    "x_macro_origin",
    "x_inv_origin",
    "x_age",
    "sin_annual",
    "cos_annual",
    "sin_semi",
    "cos_semi",
    "week_scaled",
)

TRUTH_ONLY_COLUMNS: FrozenSet[str] = frozenset(
    {
        "true_mu0",
        "beta_imw",
        "latent_tau",
        "u_unobserved",
        "eps_u",
        "eps_nu",
        "eps_xi",
        "epsilon_total",
        "m0_lat",
        "m0_obs",
        "var_tau_cond",
        "cov_u_tau_cond",
        "expected_demand_obs",
        "mean_elasticity",
        "delta_prod",
        "delta_mkt",
        "delta_x",
        "realized_q_factor",
        "q_true_expected",
        "q_realized_stochastic",
    }
)


def assert_no_truth_columns(df: pd.DataFrame, context: str) -> None:
    """Raise ValueError if any truth-only column leaks into an accessible table."""
    overlap = TRUTH_ONLY_COLUMNS.intersection(df.columns)
    if overlap:
        raise ValueError(f"Truth-only columns leaked into {context}: {sorted(overlap)}")


@dataclass(frozen=True)
class HistoricalAccessiblePanel:
    """Historical model-accessible observations strictly for w in [1, t_hist]."""

    df: pd.DataFrame
    t_hist: int
    t_train: int

    def __post_init__(self) -> None:
        assert_no_truth_columns(self.df, "HistoricalAccessiblePanel")
        if list(self.df.columns) != list(ACCESSIBLE_HISTORICAL_COLUMNS):
            raise ValueError("HistoricalAccessiblePanel columns do not match registered schema")
        if self.df.isna().any().any():
            raise ValueError("HistoricalAccessiblePanel contains NaN values")
        if int(self.df["week"].min()) != 1 or int(self.df["week"].max()) != self.t_hist:
            raise ValueError(
                f"Historical week bounds must be [1, {self.t_hist}], got "
                f"[{self.df['week'].min()}, {self.df['week'].max()}]"
            )
        if self.df.duplicated(subset=["product_id", "market_id", "week"]).any():
            raise ValueError("Duplicate (product_id, market_id, week) keys in HistoricalAccessiblePanel")

    @property
    def train_view(self) -> pd.DataFrame:
        """Strictly return training-window rows w <= t_train."""
        return self.df.loc[self.df["week"] <= self.t_train].copy()

    @property
    def validation_view(self) -> pd.DataFrame:
        """Strictly return validation-window rows t_train < w <= t_hist."""
        return self.df.loc[self.df["week"] > self.t_train].copy()


@dataclass(frozen=True)
class CatalogAndMarketInfo:
    """Model-accessible product catalog, market attributes, pairs, and discount ladder."""

    products: pd.DataFrame
    markets: pd.DataFrame
    related_pairs: pd.DataFrame
    discount_grid: Tuple[float, ...]

    def __post_init__(self) -> None:
        assert_no_truth_columns(self.products, "CatalogAndMarketInfo.products")
        assert_no_truth_columns(self.markets, "CatalogAndMarketInfo.markets")
        assert_no_truth_columns(self.related_pairs, "CatalogAndMarketInfo.related_pairs")
        if self.products["product_id"].duplicated().any():
            raise ValueError("Duplicate product_id in CatalogAndMarketInfo.products")
        if self.markets["market_id"].duplicated().any():
            raise ValueError("Duplicate market_id in CatalogAndMarketInfo.markets")


@dataclass(frozen=True)
class FuturePlanningFeatures:
    """Future Q* planning covariates strictly available at forecast origin w0 = t_hist."""

    df: pd.DataFrame
    forecast_origin_week: int
    t_plan: int

    def __post_init__(self) -> None:
        assert_no_truth_columns(self.df, "FuturePlanningFeatures")
        if list(self.df.columns) != list(FUTURE_PLANNING_COLUMNS):
            raise ValueError("FuturePlanningFeatures columns do not match registered schema")
        forbidden_future = {"discount_rate", "log_discount_treat", "unit_sales", "log_sales", "x_macro", "x_comp", "x_inv"}
        bad = forbidden_future.intersection(self.df.columns)
        if bad:
            raise ValueError(f"Future-only realised/treatment columns in FuturePlanningFeatures: {sorted(bad)}")
        if self.df.isna().any().any():
            raise ValueError("FuturePlanningFeatures contains NaN values")
        expected_min = self.forecast_origin_week + 1
        expected_max = self.forecast_origin_week + self.t_plan
        if int(self.df["week"].min()) != expected_min or int(self.df["week"].max()) != expected_max:
            raise ValueError(
                f"FuturePlanningFeatures week bounds must be [{expected_min}, {expected_max}]"
            )
        if self.df.duplicated(subset=["product_id", "market_id", "week"]).any():
            raise ValueError("Duplicate (product_id, market_id, week) keys in FuturePlanningFeatures")


@dataclass(frozen=True)
class EvaluationGroundTruth:
    """Evaluation-only container holding structural truth, estimands, and Q* counterfactuals."""

    historical_truth: pd.DataFrame
    future_weekly_truth: pd.DataFrame
    future_quarterly_counterfactuals: pd.DataFrame
    segment_estimands: pd.DataFrame
    product_heterogeneity: np.ndarray
    market_heterogeneity: np.ndarray


@dataclass(frozen=True)
class GeneratedDatasetBundle:
    """Complete strict-boundary output from one DGP scenario-replication run."""

    config_tier: str
    scenario_id: str
    replication_id: int
    catalog: CatalogAndMarketInfo
    historical: HistoricalAccessiblePanel
    future_planning: FuturePlanningFeatures
    ground_truth: EvaluationGroundTruth
