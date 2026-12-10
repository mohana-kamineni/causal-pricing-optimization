"""Evaluation-only heterogeneous/segment oracles, true DGP evaluator, regret, and diagnostics.

Strictly isolated from src/causal_pricing/optimisation/ and forecasting/operational pipelines.
"""

from causal_pricing.evaluation.diagnostics import (
    compute_min_inventory_certificates,
    run_non_invasive_slack_diagnosis,
)
from causal_pricing.evaluation.evaluator import (
    GroundTruthEvaluationReport,
    evaluate_allocation_ground_truth,
)
from causal_pricing.evaluation.metrics import (
    PolicyRegretMetrics,
    classify_failure_category,
    compute_policy_regret_metrics,
    summarize_conditional_regret,
)
from causal_pricing.evaluation.oracles import (
    OracleSolveOutput,
    build_controlled_policy_inputs,
    solve_heterogeneous_oracle,
    solve_segment_oracle,
)

__all__ = [
    "GroundTruthEvaluationReport",
    "OracleSolveOutput",
    "PolicyRegretMetrics",
    "build_controlled_policy_inputs",
    "classify_failure_category",
    "compute_min_inventory_certificates",
    "compute_policy_regret_metrics",
    "evaluate_allocation_ground_truth",
    "run_non_invasive_slack_diagnosis",
    "solve_heterogeneous_oracle",
    "solve_segment_oracle",
    "summarize_conditional_regret",
]
