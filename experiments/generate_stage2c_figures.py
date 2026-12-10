"""Generate Stage 2C publication-quality figures from saved benchmark CSVs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "stage2c"
FIG_DIR = OUT_DIR / "figures"

EST_ORDER = ["M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR"]
EST_LABELS = {
    "M1_Naive_OLS": "M1: Naive OLS",
    "M2_Adjusted_OLS": "M2: Adjusted OLS",
    "M3_DoubleML_PLR": "M3: Grouped DML (PLR)",
}
EST_COLORS = {
    "M1_Naive_OLS": "#7f8c8d",
    "M2_Adjusted_OLS": "#d95f02",
    "M3_DoubleML_PLR": "#1b9e77",
}
SCENARIOS = ["S1", "S2", "S3", "S4"]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_fig1_estimation_error(scen_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    x_left = np.arange(3)
    width = 0.25

    sub_left = scen_df[scen_df["scenario"].isin(["S1", "S2", "S3"])]
    for i, est in enumerate(EST_ORDER):
        vals, errs = [], []
        for s in ["S1", "S2", "S3"]:
            row = sub_left[(sub_left["scenario"] == s) & (sub_left["estimator"] == est)].iloc[0]
            vals.append(row["mae_plr_struct"])
            errs.append(1.96 * row["mcse_mae_plr_struct"])
        axes[0].bar(
            x_left + (i - 1) * width, vals, width, yerr=errs, capsize=3,
            label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.9
        )
    axes[0].set_xticks(x_left)
    axes[0].set_xticklabels(["S1: Randomized", "S2: Weak Linear", "S3: Strong Nonlinear"])
    axes[0].set_ylabel("Mean Absolute Error vs. Structural PLR (±1.96 MCSE)")
    axes[0].set_title("Unconfounded & Observed Confounding (S1–S3)")
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(frameon=False, fontsize=9)

    sub_s4 = scen_df[scen_df["scenario"] == "S4"]
    x_right = np.arange(len(EST_ORDER))
    vals_s4, errs_s4 = [], []
    for est in EST_ORDER:
        row = sub_s4[sub_s4["estimator"] == est].iloc[0]
        vals_s4.append(row["mae_plr_struct"])
        errs_s4.append(1.96 * row["mcse_mae_plr_struct"])
    axes[1].bar(
        x_right, vals_s4, width=0.55, yerr=errs_s4, capsize=4,
        color=[EST_COLORS[e] for e in EST_ORDER], alpha=0.9
    )
    axes[1].set_xticks(x_right)
    axes[1].set_xticklabels([EST_LABELS[e] for e in EST_ORDER], rotation=12)
    axes[1].set_ylabel("MAE vs. Structural Causal Target (±1.96 MCSE)")
    axes[1].set_title("S4: Unobserved Confounding (Structural Target)")
    axes[1].set_ylim(bottom=0.0)

    fig.suptitle("Fig 1. Elasticity Estimation MAE by Scenario and Estimator (Fallback-Mid, n_rep=1, R=50)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_estimation_error.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_signed_bias(scen_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(SCENARIOS))
    width = 0.25

    for i, est in enumerate(EST_ORDER):
        vals, errs = [], []
        for s in SCENARIOS:
            row = scen_df[(scen_df["scenario"] == s) & (scen_df["estimator"] == est)].iloc[0]
            vals.append(row["mean_bias_plr_struct"])
            errs.append(1.96 * row["mcse_bias_plr_struct"])
        ax.bar(
            x + (i - 1) * width, vals, width, yerr=errs, capsize=3,
            label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.9
        )

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["S1: Randomized", "S2: Weak Linear", "S3: Strong Nonlinear", "S4: Unobserved"])
    ax.set_ylabel("Mean Signed Bias (θ̂ - θ_PLR_struct, ±1.96 MCSE)")
    ax.set_title("Fig 2. Signed Elasticity Bias Relative to Structural PLR Estimand (Fallback-Mid, R=50)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_signed_bias.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_ci_coverage(scen_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(SCENARIOS))
    width = 0.25

    for i, est in enumerate(EST_ORDER):
        vals, errs = [], []
        for s in SCENARIOS:
            row = scen_df[(scen_df["scenario"] == s) & (scen_df["estimator"] == est)].iloc[0]
            vals.append(row["cov_plr_struct"])
            errs.append(1.96 * row["mcse_cov_plr_struct"])
        ax.bar(
            x + (i - 1) * width, vals, width, yerr=errs, capsize=3,
            label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.9
        )

    ax.axhline(0.95, color="#b2182b", linewidth=1.2, linestyle="--", label="Nominal 95% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(["S1: Randomized", "S2: Weak Linear", "S3: Strong Nonlinear", "S4: Unobserved"])
    ax.set_ylabel("Empirical 95% Marginal CI Coverage (±1.96 MCSE)")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Fig 3. Empirical 95% Marginal CI Coverage vs. Structural PLR (t_19, Fallback-Mid, R=50)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ci_coverage.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_s4_dual_targets(scen_df: pd.DataFrame) -> None:
    sub = scen_df[scen_df["scenario"] == "S4"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(EST_ORDER))
    w = 0.34

    mae_struct = [sub[sub["estimator"] == e].iloc[0]["mae_plr_struct"] for e in EST_ORDER]
    mae_struct_err = [1.96 * sub[sub["estimator"] == e].iloc[0]["mcse_mae_plr_struct"] for e in EST_ORDER]
    mae_obs = [sub[sub["estimator"] == e].iloc[0]["mae_plr_obs"] for e in EST_ORDER]
    mae_obs_err = [1.96 * sub[sub["estimator"] == e].iloc[0]["mcse_mae_plr_obs"] for e in EST_ORDER]

    axes[0].bar(x - w / 2, mae_struct, w, yerr=mae_struct_err, capsize=3, label="Structural Causal Target", color="#2c7bb6")
    axes[0].bar(x + w / 2, mae_obs, w, yerr=mae_obs_err, capsize=3, label="Observational PLR Pseudo-True", color="#fdae61")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([EST_LABELS[e] for e in EST_ORDER], rotation=12)
    axes[0].set_ylabel("MAE (±1.96 MCSE)")
    axes[0].set_ylim(bottom=0.0)
    axes[0].set_title("S4 Estimation Error: Structural vs. Observational")
    axes[0].legend(frameon=False, fontsize=9)

    cov_struct = [sub[sub["estimator"] == e].iloc[0]["cov_plr_struct"] for e in EST_ORDER]
    cov_struct_err = [1.96 * sub[sub["estimator"] == e].iloc[0]["mcse_cov_plr_struct"] for e in EST_ORDER]
    cov_obs = [sub[sub["estimator"] == e].iloc[0]["cov_plr_obs"] for e in EST_ORDER]
    cov_obs_err = [1.96 * sub[sub["estimator"] == e].iloc[0]["mcse_cov_plr_obs"] for e in EST_ORDER]

    axes[1].bar(x - w / 2, cov_struct, w, yerr=cov_struct_err, capsize=3, label="Structural Target Coverage", color="#2c7bb6")
    axes[1].bar(x + w / 2, cov_obs, w, yerr=cov_obs_err, capsize=3, label="Observational Target Coverage", color="#fdae61")
    axes[1].axhline(0.95, color="#b2182b", linewidth=1.1, linestyle="--", label="Nominal 95%")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([EST_LABELS[e] for e in EST_ORDER], rotation=12)
    axes[1].set_ylabel("95% CI Coverage (±1.96 MCSE)")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_title("S4 CI Coverage: Structural vs. Observational")
    axes[1].legend(frameon=False, fontsize=9)

    fig.suptitle("Fig 4. Scenario S4 Unobserved Confounding Decomposition (Fallback-Mid, R=50)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_s4_dual_targets.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_segment_performance(seg_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    seg_names = [f"S{i}" for i in range(1, 7)]
    x = np.arange(6)
    w = 0.25

    for idx, scen in enumerate(SCENARIOS):
        ax = axes[idx]
        sub = seg_df[seg_df["scenario"] == scen]
        for j, est in enumerate(EST_ORDER):
            vals, errs = [], []
            for sid in range(1, 7):
                row = sub[(sub["segment_id"] == sid) & (sub["estimator"] == est)].iloc[0]
                vals.append(row["mae_plr_struct"])
                errs.append(1.96 * row["mcse_mae_plr_struct"])
            ax.bar(
                x + (j - 1) * w, vals, w, yerr=errs, capsize=2,
                label=EST_LABELS[est], color=EST_COLORS[est], alpha=0.9
            )
        ax.set_title(f"Scenario {scen}")
        ax.set_ylabel("MAE vs. PLR_struct")
        ax.set_ylim(bottom=0.0)
        ax.set_xticks(x)
        ax.set_xticklabels(seg_names)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Fig 5. Segment-Level Elasticity MAE Across Scenarios (Fallback-Mid, R=50)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_segment_performance.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6_runtime_tradeoffs(runtime_df: pd.DataFrame) -> None:
    # Distinct measured configurations (never pooled!)
    pilot_2b_path = REPO_ROOT / "results" / "stage2b_pilot" / "main_s3_rep0_summary.json"
    main_nrep3_sec = json.loads(pilot_2b_path.read_text(encoding="utf-8"))["total_scenario_rep_elapsed_sec"]
    main_nrep1_sec = 49.71  # Measured Gate 2C Part B probe (Main S3 rep=0, n_rep=1)
    fallback_mean_sec = float(runtime_df["scen_rep_elapsed_sec"].mean())

    configs = ["Main\n(n_rep=3, 208w)", "Main\n(n_rep=1, 208w)", "Fallback-Mid\n(n_rep=1, 104w)"]
    sr_secs = [main_nrep3_sec, main_nrep1_sec, fallback_mean_sec]
    r50_hours = [s * 200.0 / 3600.0 for s in sr_secs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(3)
    colors = ["#7570b3", "#e7298a", "#1b9e77"]

    axes[0].bar(x, sr_secs, width=0.55, color=colors, alpha=0.9)
    axes[0].axhline(45.0, color="#b2182b", linestyle="--", linewidth=1.2, label="45s Threshold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs)
    axes[0].set_ylabel("Seconds per Scenario-Replication")
    axes[0].set_ylim(bottom=0.0)
    axes[0].set_title("Measured Runtime per Scenario-Replication")
    axes[0].legend(frameon=False)

    axes[1].bar(x, r50_hours, width=0.55, color=colors, alpha=0.9)
    axes[1].axhline(4.0, color="#b2182b", linestyle="--", linewidth=1.2, label="4.0h Tier 2/3 Cap")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs)
    axes[1].set_ylabel("Hours for Full R=50 Matrix (200 runs)")
    axes[1].set_ylim(bottom=0.0)
    axes[1].set_title("Total Wall-Clock Time at R=50 (4 Scenarios)")
    axes[1].legend(frameon=False)

    fig.suptitle("Fig 6. Computational Feasibility Across Distinct Configurations (CPU-Only Windows)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_runtime_tradeoffs.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scen_df = pd.read_csv(OUT_DIR / "scenario_summary.csv")
    seg_df = pd.read_csv(OUT_DIR / "segment_summary.csv")
    runtime_df = pd.read_csv(OUT_DIR / "runtime_memory_log.csv")

    make_fig1_estimation_error(scen_df)
    make_fig2_signed_bias(scen_df)
    make_fig3_ci_coverage(scen_df)
    make_fig4_s4_dual_targets(scen_df)
    make_fig5_segment_performance(seg_df)
    make_fig6_runtime_tradeoffs(runtime_df)
    print(f"Generated 6 Stage 2C figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
