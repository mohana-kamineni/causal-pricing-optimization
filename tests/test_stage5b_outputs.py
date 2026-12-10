"""Verification tests for Stage 5B integrated discount policy benchmark outputs and statistical tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE5B_DIR = REPO_ROOT / "results" / "stage5b"
NA_KW = dict(keep_default_na=False, na_values=["", "nan", "NaN", "None"])


@pytest.fixture(scope="module")
def stage5b_tables():
    all_df = pd.read_csv(STAGE5B_DIR / "stage5b_all_results.csv", **NA_KW)
    pol_df = pd.read_csv(STAGE5B_DIR / "stage5b_policy_results.csv", **NA_KW)
    orc_df = pd.read_csv(STAGE5B_DIR / "stage5b_oracle_reference_results.csv", **NA_KW)
    fc_df = pd.read_csv(STAGE5B_DIR / "stage5b_forecast_summary.csv", **NA_KW)
    cond_reg = pd.read_csv(STAGE5B_DIR / "stage5b_conditional_regret_by_regime.csv", **NA_KW)
    rep_agg = pd.read_csv(STAGE5B_DIR / "stage5b_replication_aggregates.csv", **NA_KW)
    paired = pd.read_csv(STAGE5B_DIR / "stage5b_paired_comparisons.csv", **NA_KW)
    manifest = pd.read_csv(STAGE5B_DIR / "stage5b_artifact_reuse_manifest.csv", **NA_KW)
    snap = json.loads((STAGE5B_DIR / "stage5b_config_snapshot.json").read_text(encoding="utf-8"))
    return {
        "all": all_df,
        "pol": pol_df,
        "orc": orc_df,
        "fc": fc_df,
        "cond_reg": cond_reg,
        "rep_agg": rep_agg,
        "paired": paired,
        "manifest": manifest,
        "snap": snap,
    }


def test_stage5b_matrix_completeness_and_unique_keys(stage5b_tables) -> None:
    all_df = stage5b_tables["all"]
    pol_df = stage5b_tables["pol"]
    orc_df = stage5b_tables["orc"]
    fc_df = stage5b_tables["fc"]
    snap = stage5b_tables["snap"]

    assert len(all_df) == 3720
    assert len(pol_df) == 3240
    assert len(orc_df) == 480
    assert len(fc_df) == 80
    assert set(all_df["scenario"].unique()) == {"S1", "S2", "S3", "S4"}
    assert set(all_df["replication"].unique()) == {0, 1, 2, 3, 4}
    assert (fc_df["status"] == "ok").all()

    key_cols = ["scenario", "replication", "row_type", "track", "estimator", "policy_mode", "formulation", "regime"]
    assert not all_df.duplicated(subset=key_cols).any()

    assert snap["solver_amendment"]["time_limit"] == pytest.approx(5.0)
    assert snap["solver_amendment"]["mip_rel_gap"] == pytest.approx(5.0e-4)
    assert snap["solver_amendment"]["presolve"] is True
    assert snap["stopped_early_4h_cap"] is False
    assert snap["n_policy_gt_feasible"] == int(pol_df["ground_truth_feasible"].sum())


def test_stage5b_no_zero_imputation_and_valid_regret_bounds(stage5b_tables) -> None:
    pol_df = stage5b_tables["pol"]

    elig = pol_df[pol_df["regret_vs_het_eligible"]]
    inelig = pol_df[~pol_df["regret_vs_het_eligible"]]

    assert len(elig) > 0
    assert len(inelig) > 0
    assert elig["ground_truth_feasible"].all()
    assert elig["het_oracle_feasible_gt"].all()
    assert inelig["regret_vs_het_oracle_eur"].isna().all()
    assert inelig["regret_vs_het_lower_bound_eur"].isna().all()
    assert inelig["regret_vs_het_upper_bound_eur"].isna().all()

    assert (elig["regret_vs_het_lower_bound_eur"] >= 0.0).all()
    assert (elig["regret_vs_het_lower_bound_eur"] <= elig["regret_vs_het_oracle_eur"] + 1e-6).all()
    assert (elig["regret_vs_het_oracle_eur"] <= elig["regret_vs_het_upper_bound_eur"] + 1e-6).all()

    # Exact weekly vs quarterly GT evaluation agreement across feasible incumbents
    feas = pol_df[pol_df["incumbent_available"] & pol_df["weekly_gt_max_diff"].notna()]
    assert (feas["weekly_gt_max_diff"] < 1e-8).all()


def test_stage5b_reconciles_conditional_regret_replication_and_paired_tables(stage5b_tables) -> None:
    pol_df = stage5b_tables["pol"]
    cond_reg = stage5b_tables["cond_reg"]
    rep_agg = stage5b_tables["rep_agg"]
    paired = stage5b_tables["paired"]

    # Reconcile conditional regret by (formulation, regime, track, policy_mode)
    for row in cond_reg.itertuples():
        sub = pol_df[
            (pol_df["formulation"] == row.formulation)
            & (pol_df["regime"] == row.regime)
            & (pol_df["track"] == row.track)
            & (pol_df["policy_mode"] == row.policy_mode)
        ]
        assert len(sub) == row.n_total
        assert int(sub["ground_truth_feasible"].sum()) == row.n_gt_feasible
        el = sub[sub["regret_vs_het_eligible"]]
        assert len(el) == row.n_regret_het_eligible
        if len(el) > 0:
            assert el["regret_vs_het_oracle_eur"].mean() == pytest.approx(row.cond_mean_regret_het_eur, rel=1e-9, abs=1e-6)

    # Reconcile replication-level aggregate for Controlled Basic L P3 M3_DoubleML_PLR
    sub_m3 = pol_df[
        (pol_df["track"] == "controlled")
        & (pol_df["estimator"] == "M3_DoubleML_PLR")
        & (pol_df["policy_mode"] == "P3")
        & (pol_df["formulation"] == "Basic")
        & (pol_df["regime"] == "L")
    ]
    rep_means = sub_m3.groupby("replication")["regret_vs_het_oracle_eur"].mean()
    row_m3 = rep_agg[
        (rep_agg["track"] == "controlled")
        & (rep_agg["estimator"] == "M3_DoubleML_PLR")
        & (rep_agg["policy_mode"] == "P3")
        & (rep_agg["formulation"] == "Basic")
        & (rep_agg["regime"] == "L")
    ].iloc[0]
    assert row_m3["rep_mean_regret_eur"] == pytest.approx(rep_means.mean(), rel=1e-9)
    assert row_m3["rep_sd_regret_eur"] == pytest.approx(rep_means.std(ddof=1), rel=1e-9)

    # Reconcile paired comparison Controlled L: M3_DoubleML_PLR vs M1_Naive_OLS
    m3_sub = pol_df[(pol_df["track"] == "controlled") & (pol_df["regime"] == "L") & (pol_df["estimator"] == "M3_DoubleML_PLR")]
    m1_sub = pol_df[(pol_df["track"] == "controlled") & (pol_df["regime"] == "L") & (pol_df["estimator"] == "M1_Naive_OLS")]
    merged = m3_sub.merge(m1_sub, on=["scenario", "replication", "policy_mode", "formulation"], suffixes=("_a", "_b"))
    common = merged[merged["regret_vs_het_eligible_a"] & merged["regret_vs_het_eligible_b"]].copy()
    common["diff"] = common["regret_vs_het_oracle_eur_a"] - common["regret_vs_het_oracle_eur_b"]
    rep_diff = common.groupby("replication")["diff"].mean()
    p_row = paired[paired["comparison"] == "Controlled L: M3_DoubleML_PLR vs M1_Naive_OLS"].iloc[0]
    assert p_row["n_common_eligible_cells"] == len(common)
    assert p_row["rep_mean_diff_a_minus_b_eur"] == pytest.approx(rep_diff.mean(), rel=1e-9)
    assert p_row["rep_mcse_diff_eur"] == pytest.approx(rep_diff.std(ddof=1) / np.sqrt(len(rep_diff)), rel=1e-9)


def test_stage5b_artifact_reuse_and_figures_present(stage5b_tables) -> None:
    manifest = stage5b_tables["manifest"]
    assert len(manifest) == 20
    assert (manifest["stage2c_max_ols_theta_diff"] < 1e-12).all()
    assert (manifest["stage2c_max_ols_se_diff"] < 1e-12).all()
    assert (manifest["stage2c_verified_dml_splits"] == 6).all()
    assert int((manifest["forecast_provenance"] == "reused_stage3b_stage4b_cache").sum()) == 4
    assert int((manifest["forecast_provenance"] == "fresh_stage5b_computed").sum()) == 16

    expected_figs = [
        "fig1_feasibility_by_policy.png",
        "fig2_feasibility_by_scenario_and_estimator.png",
        "fig3_conditional_regret_by_regime.png",
        "fig4_estimator_paired_comparisons.png",
        "fig5_constraint_violation_diagnostics.png",
        "fig6_forecast_error_and_downstream_impact.png",
        "fig7_discount_allocation_and_conservatism.png",
        "fig8_solver_runtime_and_status.png",
    ]
    for name in expected_figs:
        fp = STAGE5B_DIR / "figures" / name
        assert fp.exists(), f"Missing figure {fp}"
        assert fp.stat().st_size > 50_000
