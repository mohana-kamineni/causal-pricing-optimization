"""Synthetic Data-Generating Process and strict access-boundary modules."""

from causal_pricing.dgp.boundaries import (
    ACCESSIBLE_HISTORICAL_COLUMNS,
    CatalogAndMarketInfo,
    EvaluationGroundTruth,
    FUTURE_PLANNING_COLUMNS,
    FuturePlanningFeatures,
    GeneratedDatasetBundle,
    HistoricalAccessiblePanel,
    TRUTH_ONLY_COLUMNS,
    assert_no_truth_columns,
)
from causal_pricing.dgp.catalog import build_catalog_and_markets
from causal_pricing.dgp.simulator import (
    compute_conditional_treatment_moments,
    doubly_censored_normal_moments,
    simulate_replication,
)

__all__ = [
    "ACCESSIBLE_HISTORICAL_COLUMNS",
    "CatalogAndMarketInfo",
    "EvaluationGroundTruth",
    "FUTURE_PLANNING_COLUMNS",
    "FuturePlanningFeatures",
    "GeneratedDatasetBundle",
    "HistoricalAccessiblePanel",
    "TRUTH_ONLY_COLUMNS",
    "assert_no_truth_columns",
    "build_catalog_and_markets",
    "compute_conditional_treatment_moments",
    "doubly_censored_normal_moments",
    "simulate_replication",
]
