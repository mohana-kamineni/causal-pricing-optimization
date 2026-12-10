"""Mandatory causal elasticity estimators and inference utilities."""

from causal_pricing.estimation.boundaries import (
    CALENDAR_FEATURES,
    DML_CONTINUOUS_FEATURES,
    FORBIDDEN_ESTIMATOR_COLUMNS,
    MARKET_FEATURES,
    OLS_ADJUSTED_CONTINUOUS_FEATURES,
    PRODUCT_CONTINUOUS_FEATURES,
    SegmentEstimationFrame,
    TIME_VARYING_FEATURES,
    prepare_segment_estimation_frame,
)
from causal_pricing.estimation.dml import fit_doubleml_plr
from causal_pricing.estimation.dml_fallback import fit_manual_dml
from causal_pricing.estimation.inference import (
    SegmentEstimate,
    aggregate_repeated_dml_inference,
    cluster_robust_variance_partialling_out,
    compute_marginal_t_ci,
    restrict_to_economic_range,
)
from causal_pricing.estimation.ols import (
    NUISANCE_RANK_REL_TOL,
    fit_adjusted_ols,
    fit_naive_ols,
    select_full_rank_nuisance_matrix,
)
from causal_pricing.estimation.splitting import (
    RepeatedGroupedSplits,
    generate_repeated_market_splits,
)

__all__ = [
    "CALENDAR_FEATURES",
    "DML_CONTINUOUS_FEATURES",
    "FORBIDDEN_ESTIMATOR_COLUMNS",
    "MARKET_FEATURES",
    "NUISANCE_RANK_REL_TOL",
    "OLS_ADJUSTED_CONTINUOUS_FEATURES",
    "PRODUCT_CONTINUOUS_FEATURES",
    "RepeatedGroupedSplits",
    "SegmentEstimate",
    "SegmentEstimationFrame",
    "TIME_VARYING_FEATURES",
    "aggregate_repeated_dml_inference",
    "cluster_robust_variance_partialling_out",
    "compute_marginal_t_ci",
    "fit_adjusted_ols",
    "fit_doubleml_plr",
    "fit_manual_dml",
    "fit_naive_ols",
    "generate_repeated_market_splits",
    "prepare_segment_estimation_frame",
    "restrict_to_economic_range",
    "select_full_rank_nuisance_matrix",
]
