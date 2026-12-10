"""Part J deterministic correctness and sparse scalability tests for Stage 6."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import psutil
import pytest
from scipy.sparse import csc_matrix

from causal_pricing.config import (
    load_dgp_config,
    load_estimators_config,
    load_optimization_config,
    load_scalability_config,
)
from causal_pricing.optimisation.milp_builder import build_milp
from causal_pricing.optimisation.scalability import (
    build_scalability_instance,
    derive_scalability_instance_seed,
)
from causal_pricing.optimisation.solver import _classify_highs_status, solve_milp
from causal_pricing.optimisation.verifier import verify_decoded_allocation

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stage6_configs():
    return {
        "dgp": load_dgp_config(REPO_ROOT / "configs" / "dgp_main.yaml"),
        "est": load_estimators_config(REPO_ROOT / "configs" / "estimators.yaml"),
        "opt": load_optimization_config(REPO_ROOT / "configs" / "optimization.yaml"),
        "scal": load_scalability_config(REPO_ROOT / "configs" / "scalability.yaml"),
    }


def test_registered_scalability_matrix_accounting_and_unique_seeds(stage6_configs) -> None:
    scal_cfg = stage6_configs["scal"]
    tiers = {t.scale_tier: t for t in scal_cfg.tiers}
    assert list(tiers.keys()) == ["Scale-XS", "Scale-S", "Scale-M", "Scale-L"]

    assert (tiers["Scale-XS"].n_products, tiers["Scale-XS"].n_markets, tiers["Scale-XS"].n_tiers) == (36, 20, 8)
    assert (tiers["Scale-S"].n_products, tiers["Scale-S"].n_markets, tiers["Scale-S"].n_tiers) == (100, 20, 8)
    assert (tiers["Scale-M"].n_products, tiers["Scale-M"].n_markets, tiers["Scale-M"].n_tiers) == (250, 30, 8)
    assert (tiers["Scale-L"].n_products, tiers["Scale-L"].n_markets, tiers["Scale-L"].n_tiers) == (500, 40, 8)

    total_planned_solves = 0
    seeds = []
    for t_idx, t_cfg in enumerate(scal_cfg.tiers):
        total_planned_solves += (
            t_cfg.instances * len(scal_cfg.formulations) * len(t_cfg.time_limits) * len(t_cfg.mip_rel_gaps)
        )
        for iid in range(t_cfg.instances):
            seeds.append(derive_scalability_instance_seed(scal_cfg.root_seed, scal_cfg.seed_offset, t_idx, iid))
    assert total_planned_solves == 108
    assert len(seeds) == 12
    assert len(set(seeds)) == 12


@pytest.mark.parametrize("tier_idx,exp_vars,exp_pairs", [(0, 5760, 18), (1, 16000, 50), (2, 60000, 125), (3, 160000, 250)])
def test_scalable_catalog_sparse_counts_no_dense_and_feasible_reference(
    stage6_configs, tier_idx: int, exp_vars: int, exp_pairs: int
) -> None:
    dgp_cfg = stage6_configs["dgp"]
    est_cfg = stage6_configs["est"]
    opt_cfg = stage6_configs["opt"]
    scal_cfg = stage6_configs["scal"]
    t_cfg = scal_cfg.tiers[tier_idx]

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    pkg = build_scalability_instance(
        tier_cfg=t_cfg,
        tier_index=tier_idx,
        instance_id=0,
        scal_cfg=scal_cfg,
        dgp_ref_cfg=dgp_cfg,
        opt_cfg=opt_cfg,
        econ_bounds=est_cfg.economic_bounds,
    )

    # Catalog & trim-pair integrity
    prods = pkg.catalog.products
    pairs = pkg.catalog.related_pairs
    assert len(prods) == t_cfg.n_products
    assert len(pairs) == exp_pairs
    assert (pairs["base_product_id"] < pairs["high_product_id"]).all()
    assert len(set(pairs["base_product_id"]).union(set(pairs["high_product_id"]))) == t_cfg.n_products
    assert (pairs["delta_min"] < pairs["list_price_gap"]).all()
    assert (pairs["list_price_gap"] < pairs["delta_max"]).all()

    # Exact segment agreement within every trim pair
    seg_by_prod = prods.set_index("product_id")["segment_id"]
    assert (pairs["segment_id"].to_numpy() == pairs["base_product_id"].map(seg_by_prod).to_numpy()).all()
    assert (pairs["segment_id"].to_numpy() == pairs["high_product_id"].map(seg_by_prod).to_numpy()).all()

    # Known feasible reference allocation verified on both Basic & Coupled
    assert pkg.ref_basic_report.is_feasible, pkg.ref_basic_report.violated_constraints
    assert pkg.ref_coupled_report.is_feasible, pkg.ref_coupled_report.violated_constraints

    # Exact Basic & Coupled CSC sparse matrix counts & zero dense matrix allocation
    b_basic = build_milp(pkg.policy_inputs, pkg.limits, "Basic", "P1", opt_cfg, est_cfg.economic_bounds)
    b_coupled = build_milp(pkg.policy_inputs, pkg.limits, "Coupled", "P1", opt_cfg, est_cfg.economic_bounds)

    n_p, n_m, n_s, n_k = pkg.n_products, pkg.n_markets, pkg.n_segments, pkg.n_tiers
    assert b_basic.n_vars == exp_vars
    assert b_coupled.n_vars == exp_vars
    assert isinstance(b_basic.A, csc_matrix)
    assert isinstance(b_coupled.A, csc_matrix)

    exp_eq = n_p * n_m
    exp_basic_ineq = n_p + n_m + n_s + 2
    exp_coupled_ineq = n_p + 2 * n_m + n_s + 3 + exp_pairs * n_m
    assert int(np.sum(b_basic.lb == b_basic.ub)) == exp_eq
    assert b_basic.n_constraints == exp_eq + exp_basic_ineq
    assert int(np.sum(b_coupled.lb == b_coupled.ub)) == exp_eq
    assert b_coupled.n_constraints == exp_eq + exp_coupled_ineq

    # Sparse nonzeros exact analytical counts:
    # Basic = 6 * N_vars (one_hot + global/market/seg budget + prod_inv + port_margin)
    # Coupled = Basic + 2 * N_vars (bev_floor + fleet_co2) + 2*K*(trim_pairs*n_m) (price_gap)
    assert b_basic.nnz == 6 * exp_vars
    assert b_coupled.nnz == 8 * exp_vars + 2 * n_k * exp_pairs * n_m

    # Guard against accidental dense (m x n) float64 allocation (which at Scale-L would be >39 GB!)
    rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    assert (rss_after_mb - rss_before_mb) < 250.0


def test_deterministic_scalability_generation_and_solver_verification(stage6_configs) -> None:
    dgp_cfg = stage6_configs["dgp"]
    est_cfg = stage6_configs["est"]
    opt_cfg = stage6_configs["opt"]
    scal_cfg = stage6_configs["scal"]
    xs_cfg = scal_cfg.tiers[0]

    p1 = build_scalability_instance(
        tier_cfg=xs_cfg, tier_index=0, instance_id=1,
        scal_cfg=scal_cfg, dgp_ref_cfg=dgp_cfg, opt_cfg=opt_cfg, econ_bounds=est_cfg.economic_bounds,
    )
    p2 = build_scalability_instance(
        tier_cfg=xs_cfg, tier_index=0, instance_id=1,
        scal_cfg=scal_cfg, dgp_ref_cfg=dgp_cfg, opt_cfg=opt_cfg, econ_bounds=est_cfg.economic_bounds,
    )
    assert np.array_equal(
        p1.policy_inputs.product_market_df["mu0_hat_quarterly"].to_numpy(),
        p2.policy_inputs.product_market_df["mu0_hat_quarterly"].to_numpy(),
    )
    assert np.allclose(p1.limits.market_budgets, p2.limits.market_budgets, rtol=0.0, atol=0.0)

    # Solve Scale-XS Coupled and independently verify incumbent & unscaled objective
    built = build_milp(p1.policy_inputs, p1.limits, "Coupled", "P1", opt_cfg, est_cfg.economic_bounds)
    res = solve_milp(built, opt_cfg, time_limit=10.0, mip_rel_gap=1.0e-4, presolve=True)
    assert res.incumbent_available
    rep = verify_decoded_allocation(res, p1.policy_inputs, p1.limits, built.elasticities, opt_cfg, built=built)
    assert rep.is_feasible, rep.violated_constraints
    assert rep.objective_diff_eur <= 1e-4 + 1e-7 * max(1.0, abs(rep.unscaled_recomputed_profit_eur))
    assert rep.unscaled_recomputed_profit_eur >= p1.ref_coupled_report.unscaled_recomputed_profit_eur - 1e-3

    # Verify status taxonomy never conflates timeout without incumbent with infeasible
    assert _classify_highs_status(0, True) == "proven_optimal"
    assert _classify_highs_status(1, True) == "feasible_timeout_incumbent"
    assert _classify_highs_status(1, False) == "timeout_no_incumbent"
    assert _classify_highs_status(2, False) == "infeasible"
    assert _classify_highs_status(4, False) == "numerical_or_other_error"


def test_stage6_completed_benchmark_outputs_and_figures() -> None:
    import json
    import pandas as pd

    s6_dir = REPO_ROOT / "results" / "stage6"
    kw = dict(keep_default_na=False, na_values=["", "nan", "NaN", "None"])
    df = pd.read_csv(s6_dir / "stage6_scalability_results.csv", **kw)
    plan = pd.read_csv(s6_dir / "stage6_planned_matrix.csv", **kw)
    inst = pd.read_csv(s6_dir / "stage6_instance_telemetry.csv", **kw)
    summary = json.loads((s6_dir / "stage6_runtime_summary.json").read_text(encoding="utf-8"))

    assert len(plan) == 108
    assert len(df) == 108
    assert len(inst) == 12
    assert summary["planned_runs"] == 108
    assert summary["completed_runs"] == 108
    assert summary["stopped_early_4h_cap"] is False
    assert summary["largest_constructed_vars"] == 160000
    assert summary["largest_verified_feasible_vars"] == 160000

    key_cols = ["scale_tier", "instance_id", "formulation", "time_limit_sec", "mip_rel_gap_target"]
    assert not df.duplicated(subset=key_cols).any()
    assert df["ref_verified_feasible"].all()
    inc = df[df["incumbent_available"]]
    assert len(inc) == 82
    assert inc["verified_feasible"].all()

    for fname in [
        "fig1_solver_runtime_vs_vars.png",
        "fig2_matrix_construction_time.png",
        "fig3_peak_memory_vs_size.png",
        "fig4_basic_vs_coupled_performance.png",
        "fig5_mip_gap_and_incumbent_availability.png",
        "fig6_constraint_and_nnz_growth.png",
    ]:
        fp = s6_dir / "figures" / fname
        assert fp.exists() and fp.stat().st_size > 40_000
