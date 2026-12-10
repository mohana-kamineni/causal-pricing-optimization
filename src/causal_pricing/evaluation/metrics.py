"""Decision-quality taxonomy, feasibility-gated conditional regret, and MIP-gap bounds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PolicyRegretMetrics:
    """Feasibility-gated decision-quality comparison against Heterogeneous & Segment Oracles."""

    failure_category: str
    regret_vs_het_eligible: bool
    regret_vs_het_oracle_eur: float
    regret_vs_het_lower_bound_eur: float
    rel_regret_vs_het_pct: float
    regret_vs_seg_eligible: bool
    regret_vs_seg_oracle_eur: float
    rel_regret_vs_seg_pct: float
    raw_profit_diff_vs_het_eur: float
    het_oracle_bound_slack_eur: float
    regret_vs_het_upper_bound_eur: float


def classify_failure_category(
    *,
    is_reference_rule: bool,
    execution_failed: bool,
    status: int,
    incumbent_available: bool,
    optimisation_input_feasible: bool,
    ground_truth_feasible: bool,
) -> str:
    """Partition every policy/reference outcome into a mutually exclusive taxonomy."""
    if execution_failed:
        return "execution_failed"
    if not is_reference_rule:
        if status == 2:
            return "solver_infeasible"
        if status == 1 and not incumbent_available:
            return "solver_timeout_no_incumbent"
        if status not in (0, 1) or not incumbent_available:
            return "numerical_or_solver_error"
        if not optimisation_input_feasible:
            return "input_infeasible_after_solve"
        if status == 1 and incumbent_available and not ground_truth_feasible:
            return "timeout_incumbent_gt_infeasible"
    if not ground_truth_feasible:
        return "gt_infeasible" if is_reference_rule else "input_feasible_gt_infeasible"
    if not is_reference_rule and status == 1:
        return "timeout_incumbent_gt_feasible"
    return "feasible_evaluated"


def compute_policy_regret_metrics(
    *,
    is_reference_rule: bool,
    execution_failed: bool,
    status: int,
    incumbent_available: bool,
    optimisation_input_feasible: bool,
    ground_truth_feasible: bool,
    policy_true_profit_eur: float,
    het_oracle_true_profit_eur: float,
    het_oracle_dual_bound_eur: float,
    het_oracle_feasible_gt: bool,
    seg_oracle_true_profit_eur: float,
    seg_oracle_feasible_gt: bool,
) -> PolicyRegretMetrics:
    """Compute feasibility-gated regret without imputing zero for infeasible/failed policies."""
    cat = classify_failure_category(
        is_reference_rule=is_reference_rule,
        execution_failed=execution_failed,
        status=status,
        incumbent_available=incumbent_available,
        optimisation_input_feasible=optimisation_input_feasible,
        ground_truth_feasible=ground_truth_feasible,
    )

    # Bound slack from nonzero HiGHS MIP gap on Heterogeneous Oracle (upper bound - primal)
    if np.isfinite(het_oracle_dual_bound_eur) and np.isfinite(het_oracle_true_profit_eur):
        het_bound_slack = float(max(0.0, het_oracle_dual_bound_eur - het_oracle_true_profit_eur))
    else:
        het_bound_slack = float("nan")

    # Raw profit difference (distinct from feasibility-gated regret; NaN if either lacks incumbent)
    if (
        incumbent_available
        and np.isfinite(policy_true_profit_eur)
        and np.isfinite(het_oracle_true_profit_eur)
    ):
        raw_diff = float(het_oracle_true_profit_eur - policy_true_profit_eur)
    else:
        raw_diff = float("nan")

    het_elig = bool(
        (not execution_failed)
        and incumbent_available
        and ground_truth_feasible
        and het_oracle_feasible_gt
        and np.isfinite(policy_true_profit_eur)
        and np.isfinite(het_oracle_true_profit_eur)
    )
    if het_elig:
        reg_het = float(het_oracle_true_profit_eur - policy_true_profit_eur)
        lower_het = float(max(0.0, reg_het))
        rel_het = (
            float(100.0 * reg_het / abs(het_oracle_true_profit_eur))
            if abs(het_oracle_true_profit_eur) > 0.0
            else float("nan")
        )
        upper_het = (
            float(het_oracle_dual_bound_eur - policy_true_profit_eur)
            if np.isfinite(het_oracle_dual_bound_eur)
            else float("nan")
        )
    else:
        reg_het = float("nan")
        lower_het = float("nan")
        rel_het = float("nan")
        upper_het = float("nan")

    seg_elig = bool(
        (not execution_failed)
        and incumbent_available
        and ground_truth_feasible
        and seg_oracle_feasible_gt
        and np.isfinite(policy_true_profit_eur)
        and np.isfinite(seg_oracle_true_profit_eur)
    )
    if seg_elig:
        reg_seg = float(seg_oracle_true_profit_eur - policy_true_profit_eur)
        rel_seg = (
            float(100.0 * reg_seg / abs(seg_oracle_true_profit_eur))
            if abs(seg_oracle_true_profit_eur) > 0.0
            else float("nan")
        )
    else:
        reg_seg = float("nan")
        rel_seg = float("nan")

    return PolicyRegretMetrics(
        failure_category=cat,
        regret_vs_het_eligible=het_elig,
        regret_vs_het_oracle_eur=reg_het,
        regret_vs_het_lower_bound_eur=lower_het,
        rel_regret_vs_het_pct=rel_het,
        regret_vs_seg_eligible=seg_elig,
        regret_vs_seg_oracle_eur=reg_seg,
        rel_regret_vs_seg_pct=rel_seg,
        raw_profit_diff_vs_het_eur=raw_diff,
        het_oracle_bound_slack_eur=het_bound_slack,
        regret_vs_het_upper_bound_eur=upper_het,
    )


def summarize_conditional_regret(
    policy_df: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """Aggregate feasibility rates and conditional regret with explicit denominators (no zero-imputation)."""
    rows = []
    if len(group_cols) == 0:
        groups = [((), policy_df)]
    else:
        groups = list(policy_df.groupby(list(group_cols), dropna=False, sort=True))

    for g_key, sub in groups:
        if not isinstance(g_key, tuple):
            g_key = (g_key,)
        row = {col: val for col, val in zip(group_cols, g_key)}
        n_tot = int(len(sub))
        n_inc = int(sub["incumbent_available"].sum())
        n_in_feas = int(sub["optimisation_input_feasible"].sum())
        n_gt_feas = int(sub["ground_truth_feasible"].sum())
        n_het_ref = int(sub["het_oracle_feasible_gt"].sum())

        elig_het = sub.loc[sub["regret_vs_het_eligible"]]
        n_el_het = int(len(elig_het))
        elig_seg = sub.loc[sub["regret_vs_seg_eligible"]]
        n_el_seg = int(len(elig_seg))

        row.update(
            {
                "n_total": n_tot,
                "n_incumbent": n_inc,
                "n_opt_input_feasible": n_in_feas,
                "opt_input_feas_rate": float(n_in_feas / n_tot) if n_tot > 0 else float("nan"),
                "n_gt_feasible": n_gt_feas,
                "gt_feas_rate": float(n_gt_feas / n_tot) if n_tot > 0 else float("nan"),
                "n_infeasible_or_failed": int(n_tot - n_gt_feas),
                "n_het_oracle_gt_feasible": n_het_ref,
                "n_regret_het_eligible": n_el_het,
                "regret_het_eligibility_rate": float(n_el_het / n_tot) if n_tot > 0 else float("nan"),
                "cond_mean_regret_het_eur": float(elig_het["regret_vs_het_oracle_eur"].mean()) if n_el_het > 0 else float("nan"),
                "cond_median_regret_het_eur": float(elig_het["regret_vs_het_oracle_eur"].median()) if n_el_het > 0 else float("nan"),
                "cond_max_regret_het_eur": float(elig_het["regret_vs_het_oracle_eur"].max()) if n_el_het > 0 else float("nan"),
                "cond_mean_rel_regret_het_pct": float(elig_het["rel_regret_vs_het_pct"].mean()) if n_el_het > 0 else float("nan"),
                "cond_mean_het_bound_slack_eur": float(elig_het["het_oracle_bound_slack_eur"].mean()) if n_el_het > 0 else float("nan"),
                "n_het_oracle_nonzero_gap": int((sub["het_oracle_mip_rel_gap"].fillna(0.0) > 1e-12).sum()),
                "n_regret_seg_eligible": n_el_seg,
                "cond_mean_regret_seg_eur": float(elig_seg["regret_vs_seg_oracle_eur"].mean()) if n_el_seg > 0 else float("nan"),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)
