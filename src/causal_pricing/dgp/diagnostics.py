"""Non-gating empirical DGP diagnostics for Gate 1B (Dev replications)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import psutil

from causal_pricing.config import DGPConfig, ScenarioId, load_dgp_config
from causal_pricing.dgp.catalog import build_catalog_and_markets
from causal_pricing.dgp.simulator import simulate_replication


def collect_dev_diagnostics(cfg: DGPConfig) -> Dict[str, pd.DataFrame]:
    """Generate registered Dev replications (R=3 per scenario) and compute empirical diagnostics."""
    if cfg.config_tier != "dev":
        raise ValueError("Gate 1B diagnostics must run strictly on config_tier='dev'")

    proc = psutil.Process()
    t_start = time.perf_counter()
    rss_start_mb = proc.memory_info().rss / (1024**2)

    catalog = build_catalog_and_markets(cfg)
    scenarios: List[ScenarioId] = ["S1", "S2", "S3", "S4"]
    r_count = cfg.panel.replications

    scenario_rows: List[Dict] = []
    estimand_rows: List[Dict] = []
    elasticity_rows: List[Dict] = []
    runtime_rows: List[Dict] = []

    peak_rss_mb = rss_start_mb

    for scen in scenarios:
        for rep in range(r_count):
            t0 = time.perf_counter()
            bundle = simulate_replication(cfg, scen, rep, catalog=catalog)
            elapsed = time.perf_counter() - t0
            mem = proc.memory_info()
            rss_mb = mem.rss / (1024**2)
            peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024**2)
            peak_rss_mb = max(peak_rss_mb, rss_mb, peak_wset_mb)

            runtime_rows.append(
                {
                    "scenario": scen,
                    "replication": rep,
                    "elapsed_sec": elapsed,
                    "rss_mb": rss_mb,
                    "peak_wset_mb": peak_wset_mb,
                    "hist_rows": len(bundle.historical.df),
                    "fut_rows": len(bundle.future_planning.df),
                }
            )

            hist = bundle.historical.df
            truth = bundle.ground_truth.historical_truth

            d = hist["discount_rate"].to_numpy()
            tau = hist["log_discount_treat"].to_numpy()
            y = hist["log_sales"].to_numpy()
            sales = hist["unit_sales"].to_numpy()
            ln_mu0 = np.log(truth["true_mu0"].to_numpy())
            m0_obs = truth["m0_obs"].to_numpy()
            var_cond = truth["var_tau_cond"].to_numpy()
            u_val = truth["u_unobserved"].to_numpy()

            tau_var = float(np.var(tau))
            resid_var_ratio = float(np.mean(var_cond) / tau_var) if tau_var > 0 else 0.0
            emp_resid_ratio = float(np.var(tau - m0_obs) / tau_var) if tau_var > 0 else 0.0

            corr_u = float(np.corrcoef(tau, u_val)[0, 1]) if np.std(u_val) > 0 else 0.0

            scenario_rows.append(
                {
                    "scenario": scen,
                    "replication": rep,
                    "discount_mean": float(d.mean()),
                    "discount_sd": float(d.std()),
                    "p_d_zero": float((d <= 1e-12).mean()),
                    "p_d_max": float((d >= cfg.dgp_params.d_clip_max - 1e-12).mean()),
                    "p_d_interior": float(((d > 1e-12) & (d < cfg.dgp_params.d_clip_max - 1e-12)).mean()),
                    "tau_mean": float(tau.mean()),
                    "tau_sd": float(tau.std()),
                    "resid_var_ratio_analytic": resid_var_ratio,
                    "resid_var_ratio_emp": emp_resid_ratio,
                    "unit_sales_mean": float(sales.mean()),
                    "unit_sales_p50": float(np.median(sales)),
                    "unit_sales_min": float(sales.min()),
                    "unit_sales_max": float(sales.max()),
                    "log_sales_sd": float(y.std()),
                    "corr_tau_ln_mu0": float(np.corrcoef(tau, ln_mu0)[0, 1]),
                    "corr_tau_x_macro": float(np.corrcoef(tau, hist["x_macro"].to_numpy())[0, 1]),
                    "corr_tau_x_inv": float(np.corrcoef(tau, hist["x_inv"].to_numpy())[0, 1]),
                    "corr_tau_u": corr_u,
                }
            )

            for _, erow in bundle.ground_truth.segment_estimands.iterrows():
                estimand_rows.append(
                    {
                        "scenario": scen,
                        "replication": rep,
                        **erow.to_dict(),
                    }
                )

            if scen in ("S1", "S3"):
                merged = truth[["segment_id", "beta_imw"]].merge(
                    catalog.products[["product_id", "baseline_margin_ratio"]],
                    left_on=hist["product_id"],
                    right_on="product_id",
                    how="left",
                )
                merged["m0_abs_beta"] = merged["baseline_margin_ratio"] * np.abs(merged["beta_imw"])
                for sid, grp in merged.groupby("segment_id"):
                    elasticity_rows.append(
                        {
                            "scenario": scen,
                            "replication": rep,
                            "segment_id": int(sid),
                            "beta_mean": float(grp["beta_imw"].mean()),
                            "beta_sd": float(grp["beta_imw"].std()),
                            "beta_min": float(grp["beta_imw"].min()),
                            "beta_max": float(grp["beta_imw"].max()),
                            "m0_abs_beta_mean": float(grp["m0_abs_beta"].mean()),
                            "share_profit_enhancing": float((grp["m0_abs_beta"] > 1.0).mean()),
                        }
                    )

    total_elapsed = time.perf_counter() - t_start

    # Catalog margin & profitability summary at nominal segment means
    prods = catalog.products.copy()
    seg_map = {s.segment_id: s.mean_elasticity for s in cfg.segments}
    prods["seg_mean_beta"] = prods["segment_id"].map(seg_map)
    prods["m0_abs_beta_bar"] = prods["baseline_margin_ratio"] * np.abs(prods["seg_mean_beta"])
    prods["d_deriv_sign_at_0"] = np.where(prods["m0_abs_beta_bar"] > 1.0, "positive (>0)", "negative (<0)")

    perf_summary = pd.DataFrame(
        [
            {
                "total_runs": len(runtime_rows),
                "total_elapsed_sec": total_elapsed,
                "mean_sec_per_run": float(pd.DataFrame(runtime_rows)["elapsed_sec"].mean()),
                "rss_start_mb": rss_start_mb,
                "peak_rss_or_wset_mb": peak_rss_mb,
            }
        ]
    )

    return {
        "catalog_products": prods,
        "scenario_summary": pd.DataFrame(scenario_rows),
        "estimands": pd.DataFrame(estimand_rows),
        "elasticity_profitability": pd.DataFrame(elasticity_rows),
        "runtime": pd.DataFrame(runtime_rows),
        "perf_summary": perf_summary,
    }


def main(config_path: str | Path = "configs/dgp_dev.yaml") -> None:
    cfg = load_dgp_config(config_path)
    out = collect_dev_diagnostics(cfg)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    for key, df in out.items():
        print(f"\n=== {key.upper()} ===")
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
