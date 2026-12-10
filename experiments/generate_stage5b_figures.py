"""Generate the 8 publication-quality Stage 5B figures from saved result tables."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE5B_DIR = REPO_ROOT / "results" / "stage5b"
FIG_DIR = STAGE5B_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)

TRACK_LABELS = {
    "controlled": "Controlled\n(True $\\mu_0^*$)",
    "shared_baseline": "Shared-Baseline\n(M3 Forecast)",
    "estimator_specific": "Estimator-Specific\n(Own Forecast)",
}
TRACK_SHORT = {
    "controlled": "Controlled",
    "shared_baseline": "Shared-Base",
    "estimator_specific": "Est-Specific",
}
EST_SHORT = {
    "M1_Naive_OLS": "M1 Naive OLS",
    "M2_Adjusted_OLS": "M2 Adj OLS",
    "M3_DoubleML_PLR": "M3 DoubleML",
}
COLORS_POLICY = {"P1": "#2b5c8f", "P2": "#d97b24", "P3": "#2c8c59"}
COLORS_TRACK = {"controlled": "#1f4e78", "shared_baseline": "#e07a24", "estimator_specific": "#5d737e"}
COLORS_EST = {"M1_Naive_OLS": "#b24c3f", "M2_Adjusted_OLS": "#4e79a7", "M3_DoubleML_PLR": "#2c8c59"}


def _load_tables():
    kw = dict(keep_default_na=False, na_values=["", "nan", "NaN", "None"])
    pol = pd.read_csv(STAGE5B_DIR / "stage5b_policy_results.csv", **kw)
    orc = pd.read_csv(STAGE5B_DIR / "stage5b_oracle_reference_results.csv", **kw)
    cond_reg = pd.read_csv(STAGE5B_DIR / "stage5b_conditional_regret_by_regime.csv", **kw)
    bounds = pd.read_csv(STAGE5B_DIR / "stage5b_regret_bounds_summary.csv", **kw)
    paired = pd.read_csv(STAGE5B_DIR / "stage5b_paired_comparisons.csv", **kw)
    viol = pd.read_csv(STAGE5B_DIR / "stage5b_constraint_violation_diagnostics.csv", **kw)
    fc = pd.read_csv(STAGE5B_DIR / "stage5b_forecast_summary.csv", **kw)
    disc = pd.read_csv(STAGE5B_DIR / "stage5b_discount_allocation_summary.csv", **kw)
    st = pd.read_csv(STAGE5B_DIR / "stage5b_solver_status_summary.csv", **kw)
    rt = pd.read_csv(STAGE5B_DIR / "stage5b_runtime_memory_log.csv", **kw)
    return pol, orc, cond_reg, bounds, paired, viol, fc, disc, st, rt


def fig1_feasibility_by_policy(pol: pd.DataFrame, orc: pd.DataFrame) -> None:
    """Plot GT feasibility rates by track, policy mode, formulation, and regime (L and M; T=0/60 noted)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    tracks = ["controlled", "shared_baseline", "estimator_specific"]
    forms = ["Basic", "Coupled"]
    groups = [(t, f) for t in tracks for f in forms]
    x = np.arange(len(groups))
    w = 0.25

    for ax, reg, title in zip(
        axes,
        ["L", "M"],
        [
            "Regime L (Loose Constraints) — Het Oracle Feasible 20/20",
            "Regime M (Moderate Constraints) — Het Oracle Feasible 4/20",
        ],
    ):
        sub_reg = pol[pol["regime"] == reg]
        for idx, pmode in enumerate(["P1", "P2", "P3"]):
            rates = []
            counts = []
            for trk, form in groups:
                cell = sub_reg[
                    (sub_reg["track"] == trk)
                    & (sub_reg["formulation"] == form)
                    & (sub_reg["policy_mode"] == pmode)
                ]
                rates.append(100.0 * float(cell["ground_truth_feasible"].mean()))
                counts.append((int(cell["ground_truth_feasible"].sum()), len(cell)))
            bars = ax.bar(x + (idx - 1) * w, rates, width=w, color=COLORS_POLICY[pmode], label=f"{pmode}", alpha=0.92)
            for b, (ng, nt) in zip(bars, counts):
                val = b.get_height()
                if ng > 0 or reg == "L":
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        val + 1.5,
                        f"{ng}/{nt}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        rotation=90 if reg == "L" else 0,
                        zorder=7,
                        bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.4),
                    )

        # Reference lines for zero discount on Regime L/M Basic/Coupled
        z_rates = []
        for trk, form in groups:
            zr = orc[(orc["row_type"] == "reference_zero_discount") & (orc["formulation"] == form) & (orc["regime"] == reg)]
            z_rates.append(100.0 * float(zr["ground_truth_feasible"].mean()))
        ax.scatter(x, z_rates, marker="D", s=34, color="#111111", zorder=5, label="Zero-Discount Ref" if reg == "L" else None)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{TRACK_SHORT[t]}\n({f})" for t, f in groups], fontsize=8.0)
        ax.set_title(title)
        ax.set_ylim(0, 122)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    axes[0].set_ylabel("Ground-Truth Feasibility Rate (%)")
    axes[0].legend(loc="upper right", frameon=True, ncol=2)
    fig.suptitle("Stage 5B Ground-Truth Feasibility by Track, Policy Mode, Formulation & Regime (Regime T: 0/60 Across All Policies & Oracles)")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig1_feasibility_by_policy.png")
    plt.close(fig)


def fig2_feasibility_by_scenario_and_estimator(pol: pd.DataFrame) -> None:
    """Plot Regime L GT feasibility by scenario (left) and by causal estimator (right)."""
    sub = pol[pol["regime"] == "L"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: Scenario x Track (Basic vs Coupled P3 vs P1 highlighted)
    scenarios = ["S1", "S2", "S3", "S4"]
    combos = [
        ("controlled", "Basic", "P1"),
        ("controlled", "Basic", "P3"),
        ("controlled", "Coupled", "P3"),
        ("shared_baseline", "Basic", "P3"),
        ("shared_baseline", "Coupled", "P3"),
    ]
    combo_labels = [
        "Ctrl Basic P1",
        "Ctrl Basic P3",
        "Ctrl Coupled P3",
        "Shared Basic P3",
        "Shared Coupled P3",
    ]
    combo_colors = ["#7fa8d1", "#1b5e3a", "#4da675", "#e88f38", "#b55a16"]
    x = np.arange(len(scenarios))
    w = 0.15
    for idx, ((trk, form, pmode), lbl, col) in enumerate(zip(combos, combo_labels, combo_colors)):
        vals = []
        cnts = []
        for sc in scenarios:
            c = sub[(sub["scenario"] == sc) & (sub["track"] == trk) & (sub["formulation"] == form) & (sub["policy_mode"] == pmode)]
            vals.append(100.0 * float(c["ground_truth_feasible"].mean()))
            cnts.append((int(c["ground_truth_feasible"].sum()), len(c)))
        bars = ax1.bar(x + (idx - 2) * w, vals, width=w, color=col, label=lbl)
        for b, (ng, nt) in zip(bars, cnts):
            ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{ng}/{nt}", ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios)
    ax1.set_ylim(0, 138)
    ax1.set_ylabel("Ground-Truth Feasibility Rate (%)")
    ax1.set_title("Regime L GT Feasibility by Confounding Scenario (n=15 per cell)")
    ax1.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Right: Estimator x Policy Mode in Controlled Basic L & Shared-Baseline Basic L
    groups = [
        ("controlled", "Basic", "Ctrl Basic L"),
        ("controlled", "Coupled", "Ctrl Coupled L"),
        ("shared_baseline", "Basic", "Shared Basic L"),
    ]
    ests = ["M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR"]
    x2_items = [(g, p) for g in groups for p in ["P1", "P3"]]
    x2 = np.arange(len(x2_items))
    w2 = 0.25
    for idx, est in enumerate(ests):
        vals = []
        cnts = []
        for (trk, form, _), pmode in x2_items:
            c = sub[(sub["track"] == trk) & (sub["formulation"] == form) & (sub["policy_mode"] == pmode) & (sub["estimator"] == est)]
            vals.append(100.0 * float(c["ground_truth_feasible"].mean()))
            cnts.append((int(c["ground_truth_feasible"].sum()), len(c)))
        bars = ax2.bar(x2 + (idx - 1) * w2, vals, width=w2, color=COLORS_EST[est], label=EST_SHORT[est])
        for b, (ng, nt) in zip(bars, cnts):
            ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{ng}/{nt}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{g[2]}\n{p}" for g, p in x2_items], fontsize=7.6)
    ax2.set_ylim(0, 118)
    ax2.set_title("Regime L GT Feasibility by Causal Estimator (n=20 per cell)")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Stage 5B Scenario & Causal Estimator Ground-Truth Feasibility (Regime L)")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig2_feasibility_by_scenario_and_estimator.png")
    plt.close(fig)


def fig3_conditional_regret_by_regime(cond_reg: pd.DataFrame, bounds: pd.DataFrame) -> None:
    """Plot conditional regret vs het oracle with explicit eligible counts and MIP-gap intervals [L-P, U-P]."""
    # Focus on Regime L across tracks/formulations/policies and Controlled Regime M
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3))

    # Panel 1: Regime L Conditional Mean Regret (EUR M) with [lower, upper] MIP-gap range
    sub_l = cond_reg[cond_reg["regime"] == "L"].copy()
    tracks = ["controlled", "shared_baseline", "estimator_specific"]
    forms = ["Basic", "Coupled"]
    groups = [(t, f) for t in tracks for f in forms]
    x = np.arange(len(groups))
    w = 0.25

    for idx, pmode in enumerate(["P1", "P2", "P3"]):
        vals = []
        n_el = []
        n_tot = []
        err_hi = []
        for trk, form in groups:
            r = sub_l[(sub_l["track"] == trk) & (sub_l["formulation"] == form) & (sub_l["policy_mode"] == pmode)]
            v = float(r["cond_mean_regret_het_eur"].iloc[0]) / 1e6
            slack = float(r["cond_mean_het_bound_slack_eur"].iloc[0]) / 1e6
            vals.append(v)
            err_hi.append(slack)
            n_el.append(int(r["n_regret_het_eligible"].iloc[0]))
            n_tot.append(int(r["n_total"].iloc[0]))
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, color=COLORS_POLICY[pmode], label=pmode, alpha=0.92)
        ax1.errorbar(
            x + (idx - 1) * w,
            vals,
            yerr=[np.zeros(len(vals)), err_hi],
            fmt="none",
            ecolor="#111111",
            elinewidth=1.0,
            capsize=2.5,
        )
        for b, ne, nt, slk in zip(bars, n_el, n_tot, err_hi):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + slk + 2.0,
                f"n={ne}/{nt}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{TRACK_SHORT[t]}\n({f})" for t, f in groups], fontsize=8.0)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Conditional Mean Regret vs Het Oracle (EUR Millions)")
    ax1.set_title("Regime L Conditional Regret by Track & Policy Mode\n(Bars: Incumbent L-P; Whiskers: Oracle Dual-Bound Upper U-P; n=eligible/60)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel 2: Controlled L Conditional Regret by Estimator x Formulation x Policy Mode (from bounds summary)
    sub_b = bounds[(bounds["track"] == "controlled") & (bounds["regime"] == "L")].copy()
    ests = ["M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR"]
    x2_items = [(f, e) for f in ["Basic", "Coupled"] for e in ests]
    x2 = np.arange(len(x2_items))
    for idx, pmode in enumerate(["P1", "P2", "P3"]):
        vals = []
        slacks = []
        n_els = []
        for form, est in x2_items:
            r = sub_b[(sub_b["formulation"] == form) & (sub_b["estimator"] == est) & (sub_b["policy_mode"] == pmode)]
            vals.append(float(r["mean_incumbent_regret_eur"].iloc[0]) / 1e6)
            slacks.append(float(r["mean_oracle_bound_slack_eur"].iloc[0]) / 1e6)
            n_els.append(int(r["n_eligible"].iloc[0]))
        bars = ax2.bar(x2 + (idx - 1) * w, vals, width=w, color=COLORS_POLICY[pmode], label=pmode, alpha=0.92)
        ax2.errorbar(
            x2 + (idx - 1) * w,
            vals,
            yerr=[np.zeros(len(vals)), slacks],
            fmt="none",
            ecolor="#111111",
            elinewidth=1.0,
            capsize=2.5,
        )
        for b, ne, slk in zip(bars, n_els, slacks):
            ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + slk + 2.0, f"n={ne}/20", ha="center", va="bottom", fontsize=6.7, rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{f}\n{EST_SHORT[e]}" for f, e in x2_items], fontsize=7.6)
    ax2.set_ylim(0, 150)
    ax2.set_title("Controlled Track (Regime L): Conditional Regret by Estimator\n(Note: Lower n in P1 Reflects Conditional Selection Bias Under Point Estimates)")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Stage 5B Conditional Regret Strictly Over Ground-Truth-Feasible Eligible Subset (Zero Imputation Never Applied)")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig3_conditional_regret_by_regime.png")
    plt.close(fig)


def fig4_estimator_paired_comparisons(paired: pd.DataFrame) -> None:
    """Plot common-eligible replication-level paired differences with +-1 MCSE and 95% t(4) CIs."""
    df = paired.copy()
    # Order logically top-to-bottom
    df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))
    diff_m = df["rep_mean_diff_a_minus_b_eur"].to_numpy(float) / 1e6
    mcse_m = df["rep_mcse_diff_eur"].to_numpy(float) / 1e6
    ci95_m = 2.7764 * mcse_m  # R=5 => df=4 for n_reps=5 (note Shared M3 vs M2 has n_reps=4, t(3)=3.182)
    t_crit = np.where(df["n_reps_with_common"] == 4, 3.1824, 2.7764)
    ci_m = t_crit * mcse_m

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=1)
    colors = ["#2c8c59" if d < 0 else "#b24c3f" for d in diff_m]

    ax.errorbar(diff_m, y, xerr=ci_m, fmt="none", ecolor="#777777", elinewidth=1.4, capsize=3.5, label="95% t-CI across reps", zorder=2)
    ax.errorbar(diff_m, y, xerr=mcse_m, fmt="none", ecolor="#111111", elinewidth=2.6, capsize=0, label="±1 Replication MCSE", zorder=3)
    ax.scatter(diff_m, y, c=colors, s=55, zorder=4, edgecolors="#111111", linewidths=0.7)

    for yi, row, d, cval in zip(y, df.itertuples(), diff_m, ci_m):
        lbl = f" {d:+.1f}M (±{row.rep_mcse_diff_eur/1e6:.1f}M) | n={row.n_common_eligible_cells}/{row.n_total_paired_cells} ({row.pct_cells_a_lower_regret:.0f}% A<B)"
        xpos = max(d + cval, d) if d >= -10 else d + cval
        ax.text(xpos + 0.6, yi, lbl, va="center", ha="left", fontsize=7.6)

    ax.set_yticks(y)
    ax.set_yticklabels(df["comparison"], fontsize=8.4)
    ax.set_xlim(-82, 108)
    ax.set_xlabel("Replication-Level Paired Regret Difference: A minus B (EUR Millions)  [< 0 Means A Has Lower Regret]")
    ax.set_title("Stage 5B Common-Eligible Paired Comparisons (Regime L, R=5 Replications)")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_estimator_paired_comparisons.png")
    plt.close(fig)


def fig5_constraint_violation_diagnostics(viol: pd.DataFrame) -> None:
    """Plot breakdown of solver infeasibility & GT constraint violations by track, scenario, and regime."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), sharey=True)
    tracks = ["controlled", "shared_baseline", "estimator_specific"]
    regimes = ["L", "M", "T"]
    scenarios = ["S1", "S2", "S3", "S4"]

    for ax, trk in zip(axes, tracks):
        sub = viol[viol["track"] == trk]
        # Aggregate over Basic + Coupled -> 90 policy rows per (scenario, regime)
        grp = (
            sub.groupby(["scenario", "regime"], as_index=False)[
                ["n_rows", "n_solver_infeasible", "n_gt_inventory_viol", "n_gt_budget_viol", "n_gt_bev_floor_viol", "n_gt_fleet_co2_viol"]
            ]
            .sum()
        )
        items = [(sc, reg) for sc in scenarios for reg in regimes]
        x = np.arange(len(items))
        inv_s = []
        gt_inv = []
        gt_bud = []
        gt_bev = []
        gt_co2 = []
        for sc, reg in items:
            r = grp[(grp["scenario"] == sc) & (grp["regime"] == reg)].iloc[0]
            nr = float(r["n_rows"])
            inv_s.append(100.0 * r["n_solver_infeasible"] / nr)
            gt_inv.append(100.0 * r["n_gt_inventory_viol"] / nr)
            gt_bud.append(100.0 * r["n_gt_budget_viol"] / nr)
            gt_bev.append(100.0 * r["n_gt_bev_floor_viol"] / nr)
            gt_co2.append(100.0 * r["n_gt_fleet_co2_viol"] / nr)

        w = 0.72
        ax.bar(x, inv_s, width=w, color="#4a4e69", label="Solver Infeasible / Inv Cert" if trk == "controlled" else None)
        ax.plot(x, gt_inv, "o-", color="#d95f02", lw=1.6, ms=4, label="GT Inventory Viol (%)" if trk == "controlled" else None)
        ax.plot(x, gt_bud, "s--", color="#1b9e77", lw=1.6, ms=4, label="GT Budget Viol (%)" if trk == "controlled" else None)
        ax.plot(x, gt_bev, "^:", color="#7570b3", lw=1.6, ms=4, label="GT BEV Floor Viol (%)" if trk == "controlled" else None)
        ax.plot(x, gt_co2, "d-.", color="#e7298a", lw=1.4, ms=4, label="GT Fleet CO2 Viol (%)" if trk == "controlled" else None)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{sc}-{rg}" for sc, rg in items], rotation=45, ha="right", fontsize=7.5)
        ax.set_ylim(0, 108)
        ax.set_title(TRACK_SHORT[trk])
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    axes[0].set_ylabel("Incidence Across 90 Policy Rows per (Scenario, Regime) (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5, fontsize=8.2, frameon=True)
    fig.suptitle("Constraint Failure Modes: Solver Input Infeasibility vs Ground-Truth Constraint Violations (Stage 5B)")
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    plt.savefig(FIG_DIR / "fig5_constraint_violation_diagnostics.png")
    plt.close(fig)


def fig6_forecast_error_and_downstream_impact(fc: pd.DataFrame, pol: pd.DataFrame) -> None:
    """Connect upstream quarterly forecast WAPE/bias across S1-S4 to operational GT feasibility in Regime L."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    scenarios = ["S1", "S2", "S3", "S4"]

    # Panel 1: Mean Quarterly WAPE and Bias (shared_baseline / estimator_specific)
    fc_sb = fc[fc["track"] == "shared_baseline"].groupby("scenario", as_index=False).agg(
        wape_mean=("quarterly_wape", lambda s: 100.0 * s.mean()),
        wape_sd=("quarterly_wape", lambda s: 100.0 * s.std(ddof=1)),
        bias_mean=("quarterly_bias", "mean"),
        bias_sd=("quarterly_bias", lambda s: s.std(ddof=1)),
    )
    x = np.arange(len(scenarios))
    w = 0.36
    wapes = [float(fc_sb[fc_sb["scenario"] == s]["wape_mean"].iloc[0]) for s in scenarios]
    wape_sds = [float(fc_sb[fc_sb["scenario"] == s]["wape_sd"].iloc[0]) for s in scenarios]
    biases = [float(fc_sb[fc_sb["scenario"] == s]["bias_mean"].iloc[0]) for s in scenarios]

    b1 = ax1.bar(x - w / 2, wapes, width=w, yerr=wape_sds, capsize=3, color="#4e79a7", label="Quarterly WAPE (%) ± SD")
    ax1_r = ax1.twinx()
    b2 = ax1_r.bar(x + w / 2, biases, width=w, color="#e15759", alpha=0.85, label="Quarterly Bias (units)")
    ax1_r.axhline(0.0, color="#111111", lw=0.8, ls="--")
    for br, sd in zip(b1, wape_sds):
        ax1.text(br.get_x() + br.get_width() / 2.0, br.get_height() + sd + 1.5, f"{br.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
    for br in b2:
        val = br.get_height()
        ax1_r.text(br.get_x() + br.get_width() / 2.0, val - 16 if val < 0 else val + 6, f"{val:.0f}", ha="center", va="top" if val < 0 else "bottom", fontsize=7.8, color="#8c1d18")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios)
    ax1.set_ylim(0, 68)
    ax1_r.set_ylim(-330, 90)
    ax1.set_ylabel("Quarterly Baseline WAPE (%)", color="#4e79a7")
    ax1_r.set_ylabel("Quarterly Baseline Mean Bias (units)", color="#b24c3f")
    ax1.set_title("Upstream Operational Forecast Error (Shared-Baseline M3, R=5)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel 2: Scatter / Paired Line of Forecast Bias vs Regime L GT Feasibility (Shared vs Controlled)
    sub_l = pol[pol["regime"] == "L"]
    ctrl_feas = [100.0 * float(sub_l[(sub_l["scenario"] == s) & (sub_l["track"] == "controlled")]["ground_truth_feasible"].mean()) for s in scenarios]
    sb_feas = [100.0 * float(sub_l[(sub_l["scenario"] == s) & (sub_l["track"] == "shared_baseline")]["ground_truth_feasible"].mean()) for s in scenarios]
    sb_bud_viol = [100.0 * float(sub_l[(sub_l["scenario"] == s) & (sub_l["track"] == "shared_baseline")]["gt_violated_constraints"].fillna("").str.contains("budget").mean()) for s in scenarios]

    ax2.plot(x, ctrl_feas, "o-", color=COLORS_TRACK["controlled"], lw=2.2, ms=7, label="Controlled GT Feas (%)")
    ax2.plot(x, sb_feas, "s-", color=COLORS_TRACK["shared_baseline"], lw=2.2, ms=7, label="Shared-Baseline GT Feas (%)")
    ax2.plot(x, sb_bud_viol, "^--", color="#b24c3f", lw=1.8, ms=6, label="Shared-Baseline GT Budget Viol (%)")
    for xi, cf, sf, bv in zip(x, ctrl_feas, sb_feas, sb_bud_viol):
        ax2.text(xi, cf + 3.0 if xi != 0 else cf - 7.0, f"{cf:.1f}%", ha="center", fontsize=7.8, color=COLORS_TRACK["controlled"])
        ax2.text(xi, sf + 3.0, f"{sf:.1f}%", ha="center", fontsize=7.8, color=COLORS_TRACK["shared_baseline"])
        ax2.text(xi, bv + 3.0, f"{bv:.1f}%", ha="center", fontsize=7.8, color="#b24c3f")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}\n(bias={b:.0f})" for s, b in zip(scenarios, biases)])
    ax2.set_ylim(-5, 132)
    ax2.set_ylabel("Rate Across All Policies/Estimators in Scenario (%)")
    ax2.set_title("Downstream Propagation: Negative Forecast Bias Drives Operational Collapse")
    ax2.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Upstream Forecasting Bias Propagates into Operational Budget & Inventory Infeasibility (Stage 5B)")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig6_forecast_error_and_downstream_impact.png")
    plt.close(fig)


def fig7_discount_allocation_and_conservatism(disc: pd.DataFrame) -> None:
    """Visualize discount intensity, zero-discount share, and resource utilization across P1/P2/P3."""
    sub = disc[(disc["regime"] == "L") & (disc["track"].isin(["controlled", "shared_baseline"]))].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    items = [(t, e) for t in ["controlled", "shared_baseline"] for e in ["M1_Naive_OLS", "M2_Adjusted_OLS", "M3_DoubleML_PLR"]]
    x = np.arange(len(items))
    w = 0.25

    for idx, pmode in enumerate(["P1", "P2", "P3"]):
        # Average across Basic and Coupled for clean operational profile
        d_means = []
        b_utils = []
        for trk, est in items:
            c = sub[(sub["track"] == trk) & (sub["estimator"] == est) & (sub["policy_mode"] == pmode)]
            d_means.append(100.0 * float(c["mean_discount_rate"].mean()))
            b_utils.append(100.0 * float(c["mean_global_budget_util"].mean()))
        b_d = ax1.bar(x + (idx - 1) * w, d_means, width=w, color=COLORS_POLICY[pmode], label=pmode)
        b_u = ax2.bar(x + (idx - 1) * w, b_utils, width=w, color=COLORS_POLICY[pmode], label=pmode)
        for br in b_d:
            ax1.text(br.get_x() + br.get_width() / 2.0, br.get_height() + 0.08, f"{br.get_height():.2f}%", ha="center", va="bottom", fontsize=6.5, rotation=90)
        for br in b_u:
            ax2.text(br.get_x() + br.get_width() / 2.0, br.get_height() + 1.5, f"{br.get_height():.0f}%", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{TRACK_SHORT[t]}\n{EST_SHORT[e]}" for t, e in items], fontsize=7.6)
    ax1.set_ylim(0, 7.2)
    ax1.set_ylabel("Mean Assigned Discount Rate (%)")
    ax1.set_title("Discount Aggressiveness: P1 -> P2 -> P3 Conservatism (Regime L)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    ax2.axhline(100.0, color="#b24c3f", linestyle="--", lw=1.3, label="True Budget Cap (100%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{TRACK_SHORT[t]}\n{EST_SHORT[e]}" for t, e in items], fontsize=7.6)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Realized True Global Budget Utilization (%)")
    ax2.set_title("Realized Budget Consumption: Forecast Under-Prediction Inflates Utilization")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Discount Allocation Profile & Conservatism Gradient Across P1, P2, and P3 (Stage 5B, Regime L)")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig7_discount_allocation_and_conservatism.png")
    plt.close(fig)


def fig8_solver_runtime_and_status(pol: pd.DataFrame, st: pd.DataFrame, rt: pd.DataFrame) -> None:
    """Plot solver status outcomes, solve runtime per unique MILP, and end-to-end component times."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel 1: Stacked status proportions by Scenario x Formulation (3240 policy rows)
    combos = [(sc, form) for sc in ["S1", "S2", "S3", "S4"] for form in ["Basic", "Coupled"]]
    x = np.arange(len(combos))
    statuses = ["proven_optimal", "feasible_timeout_incumbent", "infeasible", "timeout_no_incumbent"]
    st_colors = {"proven_optimal": "#2c8c59", "feasible_timeout_incumbent": "#e07a24", "infeasible": "#5d737e", "timeout_no_incumbent": "#b24c3f"}
    st_labels = {"proven_optimal": "Proven Optimal", "feasible_timeout_incumbent": "Timeout w/ Incumbent", "infeasible": "Solver Infeasible", "timeout_no_incumbent": "Timeout No Incumbent"}

    bottom = np.zeros(len(combos))
    for slbl in statuses:
        heights = []
        for sc, form in combos:
            c = pol[(pol["scenario"] == sc) & (pol["formulation"] == form)]
            heights.append(100.0 * float((c["optimisation_status_label"] == slbl).mean()))
        h_arr = np.array(heights)
        ax1.bar(x, h_arr, bottom=bottom, width=0.68, color=st_colors[slbl], label=st_labels[slbl])
        bottom += h_arr

    # Annotate mean solve sec on non-reused solves above bar
    uniq = pol[~pol["is_deduplicated_reuse"]]
    for xi, (sc, form) in enumerate(combos):
        cu = uniq[(uniq["scenario"] == sc) & (uniq["formulation"] == form)]
        ax1.text(xi, 102.0, f"{cu['solve_runtime_sec'].mean():.2f}s", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{sc}\n{form}" for sc, form in combos], fontsize=8.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Share of Policy Solves (%)  [Top Label: Mean Unique Solve Time]")
    ax1.set_title("HiGHS Solver Status Mix (5.0s / 5e-4 Uniform Config)")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel 2: End-to-End Component Timing by Scenario (fresh rep=1..4 instances)
    rt_fresh = rt[rt["forecast_provenance"] == "fresh_stage5b_computed"].copy()
    rt_grp = rt_fresh.groupby("scenario", as_index=False)[
        ["val_est_sec", "forecast_sec", "solver_sec", "milp_build_sec", "evaluation_sec", "instance_total_sec"]
    ].mean()
    x2 = np.arange(4)
    scenarios = ["S1", "S2", "S3", "S4"]
    comp_defs = [
        ("val_est_sec", "Val Est (OLS+DML)", "#4e79a7"),
        ("forecast_sec", "Forecasting (F1-F3)", "#f28e2b"),
        ("solver_sec", "MILP Solve (5.0s/5e-4)", "#2c8c59"),
        ("other_sec", "DGP+Build+Eval", "#9c755f"),
    ]
    bot2 = np.zeros(4)
    for col, lbl, ccol in comp_defs:
        vals = []
        for sc in scenarios:
            r = rt_grp[rt_grp["scenario"] == sc].iloc[0]
            if col == "other_sec":
                v = float(r["instance_total_sec"] - r["val_est_sec"] - r["forecast_sec"] - r["solver_sec"])
            else:
                v = float(r[col])
            vals.append(v)
        v_arr = np.array(vals)
        ax2.bar(x2, v_arr, bottom=bot2, width=0.55, color=ccol, label=lbl)
        bot2 += v_arr
    for xi, tot in enumerate(bot2):
        ax2.text(xi, tot + 6.0, f"{tot:.1f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(scenarios)
    ax2.set_ylim(0, max(bot2) * 1.15)
    ax2.set_ylabel("Mean Wall Time per Scenario-Replication (s)")
    ax2.set_title("Fresh End-to-End Pipeline Runtime Breakdown (rep=1..4 Mean)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Stage 5B Computational Performance, Solver Status & Runtime Telemetry (Total: 4,157.7s = 1.15h, Peak RAM: 861 MB)")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig8_solver_runtime_and_status.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pol, orc, cond_reg, bounds, paired, viol, fc, disc, st, rt = _load_tables()

    fig1_feasibility_by_policy(pol, orc)
    fig2_feasibility_by_scenario_and_estimator(pol)
    fig3_conditional_regret_by_regime(cond_reg, bounds)
    fig4_estimator_paired_comparisons(paired)
    fig5_constraint_violation_diagnostics(viol)
    fig6_forecast_error_and_downstream_impact(fc, pol)
    fig7_discount_allocation_and_conservatism(disc)
    fig8_solver_runtime_and_status(pol, st, rt)

    files: List[Path] = sorted(FIG_DIR.glob("fig*.png"))
    print(f"Generated {len(files)} figures in {FIG_DIR}:")
    for f in files:
        print(f"  - {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
