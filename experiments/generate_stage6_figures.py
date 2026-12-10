"""Generate the 6 publication-quality Stage 6 scalability figures from saved CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE6_DIR = REPO_ROOT / "results" / "stage6"
FIG_DIR = STAGE6_DIR / "figures"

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

NA_KW = dict(keep_default_na=False, na_values=["", "nan", "NaN", "None"])
COL_BASIC = "#1f4e78"
COL_COUPLED = "#d97b24"
COL_GAP3 = "#2c8c59"


def _load():
    df = pd.read_csv(STAGE6_DIR / "stage6_scalability_results.csv", **NA_KW)
    agg = pd.read_csv(STAGE6_DIR / "stage6_scale_aggregates.csv", **NA_KW)
    pair = pd.read_csv(STAGE6_DIR / "stage6_basic_vs_coupled_comparison.csv", **NA_KW)
    return df, agg, pair


def fig1_solver_runtime_vs_vars(df: pd.DataFrame) -> None:
    """Log-log solver runtime vs binary variables, separating optimal solves from censored timeouts."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))

    # Plot max time limit or 1e-4 series clearly across scales; also plot 1e-3 for Basic at Scale-M/L
    # Use longest registered budget per tier (60s XS/S, 120s M/L) to show asymptotic frontier cleanly
    sub_max_tl = df[
        ((df["scale_tier"].isin(["Scale-XS", "Scale-S"])) & (df["time_limit_sec"] == 60.0))
        | ((df["scale_tier"].isin(["Scale-M", "Scale-L"])) & (df["time_limit_sec"] == 120.0))
    ].copy()

    # Individual points with jitter in x for readability
    rng = np.random.default_rng(0)
    for form, gap, col, marker, lbl_base in [
        ("Basic", 1e-4, COL_BASIC, "o", "Basic (gap=1e-4)"),
        ("Basic", 1e-3, COL_GAP3, "s", "Basic (gap=1e-3)"),
        ("Coupled", 1e-4, COL_COUPLED, "^", "Coupled (gap=1e-4)"),
    ]:
        s = sub_max_tl[(sub_max_tl["formulation"] == form) & (np.isclose(sub_max_tl["mip_rel_gap_target"], gap))]
        opt = s[~s["censored_at_time_limit"]]
        cen = s[s["censored_at_time_limit"]]
        if len(opt) > 0:
            xj = opt["n_vars"].to_numpy(float) * rng.uniform(0.95, 1.05, size=len(opt))
            ax.scatter(xj, opt["solver_runtime_sec"], color=col, marker=marker, s=46, alpha=0.85, zorder=4)
            grp = opt.groupby("n_vars", as_index=False)["solver_runtime_sec"].mean().sort_values("n_vars")
            ax.plot(grp["n_vars"], grp["solver_runtime_sec"], color=col, lw=2.0, marker=marker, ms=6, label=f"{lbl_base} — Optimal", zorder=5)
        if len(cen) > 0:
            xj = cen["n_vars"].to_numpy(float) * rng.uniform(0.95, 1.05, size=len(cen))
            ax.scatter(xj, cen["solver_runtime_sec"], facecolors="none", edgecolors="#b24c3f", marker="X", s=78, lw=1.6, zorder=6, label=f"{lbl_base} — Censored Timeout (No Incumbent)")

    # Connect Scale-M optimal mean -> Scale-L censored mean for Coupled with dashed line
    c_grp = sub_max_tl[(sub_max_tl["formulation"] == "Coupled") & (np.isclose(sub_max_tl["mip_rel_gap_target"], 1e-4))].groupby("n_vars", as_index=False)["solver_runtime_sec"].mean().sort_values("n_vars")
    ax.plot(c_grp["n_vars"].iloc[-2:], c_grp["solver_runtime_sec"].iloc[-2:], color=COL_COUPLED, lw=1.6, ls="--", zorder=3)

    ax.axhline(120.0, color="#666666", ls=":", lw=1.2, label="Max Tier Budget (120 s)")
    ax.annotate("Root-LP overshoot:\nno incumbent in 120s\n(291–968s before exit)", xy=(160000, 450), xytext=(55000, 650),
                arrowprops=dict(arrowstyle="->", color="#b24c3f", lw=1.1), fontsize=8.0, color="#8c1d18")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5760, 16000, 60000, 160000])
    ax.set_xticklabels(["Scale-XS\n(5,760)", "Scale-S\n(16,000)", "Scale-M\n(60,000)", "Scale-L\n(160,000)"])
    ax.set_xlabel("Binary Decision Variables ($N_p \\times N_m \\times K$, log scale)")
    ax.set_ylabel("HiGHS Solver Wall Runtime (s, log scale)")
    ax.set_title("Stage 6 HiGHS Solver Runtime Scaling: Optimal Solves vs. Censored Timeouts (Longest Tier Budget)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, which="both", alpha=0.22, linestyle="--")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_solver_runtime_vs_vars.png")
    plt.close(fig)


def fig2_matrix_construction_time(df: pd.DataFrame) -> None:
    """Plot coefficient build, CSC matrix build, and independent verification times vs problem size."""
    fig, ax = plt.subplots(figsize=(10.0, 5.2))

    grp = df.groupby(["n_vars", "scale_tier", "formulation"], as_index=False).agg(
        coeff_mean=("coeff_build_sec", "mean"),
        build_mean=("milp_build_sec", "mean"),
        ver_mean=("verification_runtime_sec", "mean"),
    ).sort_values("n_vars")

    for form, col, mk in [("Basic", COL_BASIC, "o"), ("Coupled", COL_COUPLED, "^")]:
        s = grp[grp["formulation"] == form]
        tot_build = s["coeff_mean"] + s["build_mean"]
        ax.plot(s["n_vars"], tot_build, marker=mk, lw=2.1, color=col, label=f"{form}: Coeff + Sparse CSC Build")
        ax.plot(s["n_vars"], s["build_mean"], marker=mk, lw=1.4, ls="--", color=col, alpha=0.75, label=f"{form}: CSC Matrix Assembly Only")

    # Verification runtime on feasible solves only
    feas = df[df["verified_feasible"]].groupby(["n_vars", "formulation"], as_index=False)["verification_runtime_sec"].mean().sort_values("n_vars")
    for form, col in [("Basic", "#2c8c59"), ("Coupled", "#9467bd")]:
        sf = feas[feas["formulation"] == form]
        ax.plot(sf["n_vars"], sf["verification_runtime_sec"], marker="D", ls=":", lw=1.8, color=col, label=f"{form}: Unscaled Verification (Feas Only)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5760, 16000, 60000, 160000])
    ax.set_xticklabels(["Scale-XS\n(5,760)", "Scale-S\n(16,000)", "Scale-M\n(60,000)", "Scale-L\n(160,000)"])
    ax.set_xlabel("Binary Decision Variables (log scale)")
    ax.set_ylabel("Wall Time (s, log scale)")
    ax.set_title("Sparse CSC Matrix Construction & Independent Unscaled Verification Time (< 0.30s at 160k Vars)")
    ax.legend(loc="upper left", frameon=True, ncol=2)
    ax.grid(True, which="both", alpha=0.22, linestyle="--")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_matrix_construction_time.png")
    plt.close(fig)


def fig3_peak_memory_vs_size(df: pd.DataFrame) -> None:
    """Compare sparse CSC working-set peak RAM & incremental solve RSS against hypothetical dense matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    grp = df.groupby(["n_vars", "scale_tier", "formulation"], as_index=False).agg(
        peak_max=("peak_wset_mb", "max"),
        delta_solve_mean=("delta_rss_solve_mb", "mean"),
        delta_build_mean=("delta_rss_build_mb", "mean"),
        nnz=("nnz", "first"),
        n_constraints=("n_constraints", "first"),
    ).sort_values("n_vars")

    for form, col, mk in [("Basic", COL_BASIC, "o"), ("Coupled", COL_COUPLED, "^")]:
        s = grp[grp["formulation"] == form]
        ax1.plot(s["n_vars"], s["peak_max"], marker=mk, lw=2.1, color=col, label=f"{form} Process Peak WSet (MB)")
        ax1.plot(s["n_vars"], np.maximum(0.5, s["delta_solve_mean"]), marker=mk, lw=1.6, ls="--", color=col, alpha=0.8, label=f"{form} Mean Incremental Solve $\\Delta$RSS (MB)")

    ax1.set_xscale("log")
    ax1.set_xticks([5760, 16000, 60000, 160000])
    ax1.set_xticklabels(["XS\n(5.8k)", "S\n(16k)", "M\n(60k)", "L\n(160k)"])
    ax1.set_ylim(0, 720)
    ax1.set_xlabel("Binary Decision Variables (log scale)")
    ax1.set_ylabel("Memory (MB)")
    ax1.set_title("Observed Process Peak Working Set & Solve $\\Delta$RSS (<= 639 MB)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax1.grid(True, which="both", alpha=0.22, linestyle="--")

    # Right panel: Sparse CSC payload vs hypothetical dense float64 matrix (MB, log scale!)
    sc_l = grp[grp["formulation"] == "Coupled"].sort_values("n_vars")
    sparse_mb = (sc_l["nnz"] * (8 + 4) + (sc_l["n_vars"] + 1) * 4) / (1024.0 * 1024.0)
    dense_mb = (sc_l["n_constraints"].astype(float) * sc_l["n_vars"].astype(float) * 8.0) / (1024.0 * 1024.0)

    ax2.plot(sc_l["n_vars"], dense_mb, "s--", color="#b24c3f", lw=2.0, ms=6, label="Hypothetical Dense float64 Matrix")
    ax2.plot(sc_l["n_vars"], sparse_mb, "o-", color="#2c8c59", lw=2.2, ms=6, label="Observed Sparse CSC Matrix ($A$)")
    for xv, sm, dm in zip(sc_l["n_vars"], sparse_mb, dense_mb):
        ax2.text(xv, sm * 0.55, f"{sm:.1f} MB", ha="center", va="top", fontsize=7.8, color="#1b5e3a")
        lbl_d = f"{dm/1024:.1f} GB" if dm >= 1024 else f"{dm:.0f} MB"
        ax2.text(xv, dm * 1.35, lbl_d, ha="center", va="bottom", fontsize=7.8, color="#8c1d18")

    ax2.axhline(31.5 * 1024, color="#222222", ls=":", lw=1.2, label="Host Total RAM (31.5 GB)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([5760, 16000, 60000, 160000])
    ax2.set_xticklabels(["XS\n(5.8k)", "S\n(16k)", "M\n(60k)", "L\n(160k)"])
    ax2.set_ylim(0.2, 1.5e5)
    ax2.set_xlabel("Binary Decision Variables (log scale)")
    ax2.set_ylabel("Constraint Matrix Payload (MB, log scale)")
    ax2.set_title("Sparse CSC Efficiency vs. Dense Allocation Limit (Coupled)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax2.grid(True, which="both", alpha=0.22, linestyle="--")

    fig.suptitle("Stage 6 Memory Footprint: Bounded Process Working Set via Sparse CSC Formulation")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig3_peak_memory_vs_size.png")
    plt.close(fig)


def fig4_basic_vs_coupled_performance(df: pd.DataFrame, pair: pd.DataFrame) -> None:
    """Compare Basic vs Coupled solve runtime, proven optimality rate, and structural coupling ratios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    tiers = ["Scale-XS", "Scale-S", "Scale-M", "Scale-L"]
    x = np.arange(len(tiers))
    w = 0.34

    # Left: Proven Optimal Rate (%) & Incumbent Rate across ALL registered runs per tier
    b_opt = [100.0 * float(df[(df["scale_tier"] == t) & (df["formulation"] == "Basic")]["is_proven_optimal"].mean()) for t in tiers]
    c_opt = [100.0 * float(df[(df["scale_tier"] == t) & (df["formulation"] == "Coupled")]["is_proven_optimal"].mean()) for t in tiers]
    c_inc = [100.0 * float(df[(df["scale_tier"] == t) & (df["formulation"] == "Coupled")]["incumbent_available"].mean()) for t in tiers]

    bars1 = ax1.bar(x - w / 2, b_opt, width=w, color=COL_BASIC, label="Basic: Proven Optimal (%)")
    bars2 = ax1.bar(x + w / 2, c_opt, width=w, color=COL_COUPLED, label="Coupled: Proven Optimal (%)")
    ax1.scatter(x + w / 2, c_inc, marker="D", s=45, color="#111111", zorder=5, label="Coupled: Incumbent Available (%)")

    for br in bars1:
        ax1.text(br.get_x() + br.get_width() / 2.0, br.get_height() + 1.8, f"{br.get_height():.0f}%", ha="center", va="bottom", fontsize=8.0)
    for br in bars2:
        ax1.text(br.get_x() + br.get_width() / 2.0, br.get_height() + 1.8, f"{br.get_height():.0f}%", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Scale-XS\n(5.8k)", "Scale-S\n(16k)", "Scale-M\n(60k)", "Scale-L\n(160k)"])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Completion Rate Across Tier Grid (%)")
    ax1.set_title("Basic vs. Coupled Optimal Convergence Rate Across All Budgets")
    ax1.legend(loc="lower left", frameon=True, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Right: Paired Solve Time Multiplier (Coupled / Basic) when both reach optimality + Structural Ratios
    # Use longest budget per tier so Scale-M has all 3 instances optimal
    sub_p = pair[
        ((pair["scale_tier"].isin(["Scale-XS", "Scale-S"])) & (pair["time_limit_sec"] == 60.0))
        | ((pair["scale_tier"].isin(["Scale-M", "Scale-L"])) & (pair["time_limit_sec"] == 120.0) & (np.isclose(pair["mip_rel_gap_target"], 1e-4)))
    ].copy()
    solve_ratios = []
    labels_r = []
    for t in tiers:
        st = sub_p[sub_p["scale_tier"] == t]
        both_opt = st[st["is_proven_optimal_basic"] & st["is_proven_optimal_coupled"]]
        if len(both_opt) > 0:
            r = (both_opt["solver_runtime_sec_coupled"] / both_opt["solver_runtime_sec_basic"]).mean()
            solve_ratios.append(r)
            labels_r.append(f"{r:.1f}x\n(n={len(both_opt)}/3)")
        else:
            solve_ratios.append(0.0)
            labels_r.append("N/A\n(Coupled 0/3\nin 120s)")

    bars_r = ax2.bar(x, solve_ratios, width=0.45, color=["#2c8c59", "#4e79a7", "#d97b24", "#bbbbbb"])
    for br, lbl in zip(bars_r, labels_r):
        ax2.text(br.get_x() + br.get_width() / 2.0, br.get_height() + 1.0, lbl, ha="center", va="bottom", fontsize=8.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Scale-XS\n(tl=60s)", "Scale-S\n(tl=60s)", "Scale-M\n(tl=120s)", "Scale-L\n(tl=120s)"])
    ax2.set_ylim(0, 36)
    ax2.set_ylabel("Mean Solve Time Ratio (Coupled / Basic, on Optimal Pairs)")
    ax2.set_title("Coupling Overhead Factor on Optimal Solve Time (gap=1e-4)")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Stage 6 Basic vs. Coupled Computational Performance Comparison")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig4_basic_vs_coupled_performance.png")
    plt.close(fig)


def fig5_mip_gap_and_incumbent_availability(agg: pd.DataFrame, df: pd.DataFrame) -> None:
    """Plot achieved MIP relative gap & incumbent availability across scale tiers and time limits."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: Incumbent availability across Coupled runs by time_limit
    c_agg = agg[(agg["formulation"] == "Coupled") & (np.isclose(agg["mip_rel_gap_target"], 1e-4))].copy()
    tiers = ["Scale-XS", "Scale-S", "Scale-M", "Scale-L"]
    ranks = [0, 1, 2]  # Low / Mid / High registered budget
    rank_labels = ["Min Budget (10s / 30s)", "Mid Budget (30s / 60s)", "Max Budget (60s / 120s)"]
    rank_cols = ["#b24c3f", "#e07a24", "#2c8c59"]
    x = np.arange(len(tiers))
    w = 0.25

    for r_idx, (rlbl, rcol) in enumerate(zip(rank_labels, rank_cols)):
        vals = []
        txts = []
        for t in tiers:
            sub = c_agg[c_agg["scale_tier"] == t].sort_values("time_limit_sec")
            row = sub.iloc[r_idx]
            vals.append(100.0 * float(row["n_incumbent"]) / float(row["n_instances"]))
            txts.append(f"{int(row['n_incumbent'])}/{int(row['n_instances'])}\n({int(row['time_limit_sec'])}s)")
        bars = ax1.bar(x + (r_idx - 1) * w, vals, width=w, color=rcol, label=rlbl)
        for br, txt in zip(bars, txts):
            ax1.text(br.get_x() + br.get_width() / 2.0, br.get_height() + 1.8, txt, ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("Coupled Incumbent Availability (%) [Basic is 100% Everywhere]")
    ax1.set_title("Coupled Formulation Incumbent Rate by Time Budget (gap=1e-4)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Right: Achieved MIP Relative Gap distribution across incumbent solves
    inc_df = df[df["incumbent_available"] & df["mip_rel_gap"].notna()].copy()
    groups = []
    g_labels = []
    for t in tiers:
        for f in ["Basic", "Coupled"]:
            sub = inc_df[(inc_df["scale_tier"] == t) & (inc_df["formulation"] == f) & (np.isclose(inc_df["mip_rel_gap_target"], 1e-4))]
            if len(sub) > 0:
                groups.append(np.maximum(1e-7, sub["mip_rel_gap"].to_numpy(float)))
                g_labels.append(f"{t.replace('Scale-', '')}\n{f}")
    pos = np.arange(1, len(groups) + 1)
    for pi, vals in enumerate(groups, start=1):
        col = COL_BASIC if "Basic" in g_labels[pi - 1] else COL_COUPLED
        ax2.scatter(np.full(len(vals), pi) + np.linspace(-0.12, 0.12, len(vals)), vals, color=col, alpha=0.75, s=36)
        ax2.hlines(np.median(vals), pi - 0.22, pi + 0.22, colors="#111111", lw=2.0)
    # Also show Basic gap=1e-3 at Scale-M and Scale-L
    b3_m = np.maximum(1e-7, inc_df[(inc_df["scale_tier"] == "Scale-M") & (inc_df["formulation"] == "Basic") & (np.isclose(inc_df["mip_rel_gap_target"], 1e-3))]["mip_rel_gap"].to_numpy(float))
    b3_l = np.maximum(1e-7, inc_df[(inc_df["scale_tier"] == "Scale-L") & (inc_df["formulation"] == "Basic") & (np.isclose(inc_df["mip_rel_gap_target"], 1e-3))]["mip_rel_gap"].to_numpy(float))
    p_m = len(groups) + 1
    p_l = len(groups) + 2
    ax2.scatter(np.full(len(b3_m), p_m) + np.linspace(-0.12, 0.12, len(b3_m)), b3_m, color=COL_GAP3, alpha=0.75, s=36)
    ax2.hlines(np.median(b3_m), p_m - 0.22, p_m + 0.22, colors="#111111", lw=2.0)
    ax2.scatter(np.full(len(b3_l), p_l) + np.linspace(-0.12, 0.12, len(b3_l)), b3_l, color=COL_GAP3, alpha=0.75, s=36)
    ax2.hlines(np.median(b3_l), p_l - 0.22, p_l + 0.22, colors="#111111", lw=2.0)
    g_labels.extend(["M\nBasic(1e-3)", "L\nBasic(1e-3)"])

    ax2.axhline(1e-4, color="#666666", ls="--", lw=1.1, label="1e-4 Target Gap")
    ax2.axhline(1e-3, color=COL_GAP3, ls=":", lw=1.2, label="1e-3 Target Gap")
    ax2.set_yscale("log")
    ax2.set_xticks(np.arange(1, len(g_labels) + 1))
    ax2.set_xticklabels(g_labels, fontsize=7.5)
    ax2.set_ylim(1e-6, 5e-3)
    ax2.set_ylabel("Achieved HiGHS MIP Relative Gap (log scale)")
    ax2.set_title("Achieved MIP Gaps on Available Incumbents (Zero Missing in Basic)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.grid(True, which="both", alpha=0.22, linestyle="--")

    fig.suptitle("Stage 6 Incumbent Availability & Optimality Gap Progression (Scale-XS to Scale-L)")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig5_mip_gap_and_incumbent_availability.png")
    plt.close(fig)


def fig6_constraint_and_nnz_growth(df: pd.DataFrame) -> None:
    """Plot equality/inequality constraints, sparse NNZ growth, and matrix density across scales."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    b = df[df["formulation"] == "Basic"].groupby("n_vars", as_index=False).first().sort_values("n_vars")
    c = df[df["formulation"] == "Coupled"].groupby("n_vars", as_index=False).first().sort_values("n_vars")

    ax1.plot(b["n_vars"], b["n_eq_constraints"], "o-", color="#4e79a7", lw=2.0, label="Equality Constraints ($N_p N_m$ One-Hot)")
    ax1.plot(b["n_vars"], b["n_ineq_constraints"], "s--", color=COL_BASIC, lw=2.0, label="Basic Inequality Constraints")
    ax1.plot(c["n_vars"], c["n_ineq_constraints"], "^-", color=COL_COUPLED, lw=2.2, label="Coupled Inequality Constraints (+BEV, CO2, Trim Pairs)")
    for xv, eqv, bi, ci in zip(b["n_vars"], b["n_eq_constraints"], b["n_ineq_constraints"], c["n_ineq_constraints"]):
        ax1.text(xv, ci * 1.18, f"{ci:,}", ha="center", va="bottom", fontsize=7.6, color="#a8550b")
        ax1.text(xv, bi * 0.72, f"{bi:,}", ha="center", va="top", fontsize=7.6, color=COL_BASIC)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([5760, 16000, 60000, 160000])
    ax1.set_xticklabels(["XS (5.8k)", "S (16k)", "M (60k)", "L (160k)"])
    ax1.set_ylim(30, 5e4)
    ax1.set_xlabel("Binary Decision Variables (log scale)")
    ax1.set_ylabel("Constraint Count (log scale)")
    ax1.set_title("Equality & Inequality Constraint Growth")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax1.grid(True, which="both", alpha=0.22, linestyle="--")

    # Right: NNZ and Matrix Density
    ax2.plot(b["n_vars"], b["nnz"], "o-", color=COL_BASIC, lw=2.1, label="Basic NNZ ($6 \\times N_{\\mathrm{vars}}$)")
    ax2.plot(c["n_vars"], c["nnz"], "^-", color=COL_COUPLED, lw=2.1, label="Coupled NNZ ($8 N_{\\mathrm{vars}} + 16 N_{\\mathrm{pairs}} N_m$)")
    for xv, bn, cn in zip(b["n_vars"], b["nnz"], c["nnz"]):
        ax2.text(xv, cn * 1.18, f"{cn:,}", ha="center", va="bottom", fontsize=7.4, color="#a8550b")
    ax2_r = ax2.twinx()
    ax2_r.plot(c["n_vars"], 100.0 * c["matrix_density"], "d:", color="#2c8c59", lw=1.8, ms=6, label="Matrix Density (%)")
    ax2_r.set_yscale("log")
    ax2_r.set_ylabel("Matrix Density (%, log scale)", color="#2c8c59")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([5760, 16000, 60000, 160000])
    ax2.set_xticklabels(["XS (5.8k)", "S (16k)", "M (60k)", "L (160k)"])
    ax2.set_ylim(2e4, 7e6)
    ax2.set_xlabel("Binary Decision Variables (log scale)")
    ax2.set_ylabel("Sparse Nonzero Entries NNZ (log scale)")
    ax2.set_title("Sparse CSC Nonzero Count & Decreasing Sparsity Density")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", frameon=True, fontsize=7.8)
    ax2.grid(True, which="both", alpha=0.22, linestyle="--")

    fig.suptitle("Stage 6 Structural Dimensions: Constraints, Sparse Nonzeros & Sparsity Density")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig6_constraint_and_nnz_growth.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df, agg, pair = _load()
    fig1_solver_runtime_vs_vars(df)
    fig2_matrix_construction_time(df)
    fig3_peak_memory_vs_size(df)
    fig4_basic_vs_coupled_performance(df, pair)
    fig5_mip_gap_and_incumbent_availability(agg, df)
    fig6_constraint_and_nnz_growth(df)

    files: List[Path] = sorted(FIG_DIR.glob("fig*.png"))
    print(f"Generated {len(files)} Stage 6 figures in {FIG_DIR}:")
    for f in files:
        print(f"  - {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
