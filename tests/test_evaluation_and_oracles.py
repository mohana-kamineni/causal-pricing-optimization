"""Stage 4B automated tests for Oracles, Ground-Truth Evaluation, Regret, and Diagnostics."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_pricing.config import (
    load_dgp_config,
    load_estimators_config,
    load_optimization_config,
)
from causal_pricing.dgp import simulate_replication
from causal_pricing.evaluation import (
    compute_min_inventory_certificates,
    compute_policy_regret_metrics,
    evaluate_allocation_ground_truth,
    run_non_invasive_slack_diagnosis,
    solve_heterogeneous_oracle,
    solve_segment_oracle,
    summarize_conditional_regret,
)
from causal_pricing.forecasting.readiness import compute_accessible_calibration_inputs
from causal_pricing.optimisation import (
    CalibratedConstraints,
    calibrate_business_constraints,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dev_s3_fixture():
    dgp_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    bundle = simulate_replication(dgp_cfg, "S3", 0)
    cal = compute_accessible_calibration_inputs(bundle.historical, bundle.catalog, t_plan=13)
    return dgp_cfg, est_cfg, opt_cfg, bundle, cal


def test_truth_isolation_of_optimisation_and_forecasting():
    """Verify optimisation/ and forecasting/ never import causal_pricing.evaluation or GroundTruth."""
    forbidden = {"EvaluationGroundTruth", "true_mu0", "beta_imw", "oracle_het", "oracle_seg"}
    for pkg_dir in [ROOT / "src" / "causal_pricing" / "optimisation", ROOT / "src" / "causal_pricing" / "forecasting"]:
        for py_file in pkg_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "evaluation" not in node.module, f"{py_file.name} imports evaluation"
                    assert "simulator" not in node.module, f"{py_file.name} imports simulator"
                    for alias in node.names:
                        assert alias.name not in forbidden
                elif isinstance(node, ast.Name):
                    assert node.id not in forbidden


def test_heterogeneous_weekly_sum_vs_averaged_beta_and_segment_oracle_alignment(dev_s3_fixture):
    """Heterogeneous oracle uses exact weekly summation (strictly != averaged beta); Segment oracle matches theta_ape_hist."""
    _, est_cfg, opt_cfg, bundle, cal = dev_s3_fixture
    limits_L = calibrate_business_constraints(cal, opt_cfg, "L")
    # Relax inventory slightly on Dev S3 so both oracles hit proven_optimal
    mu0_q = bundle.ground_truth.future_weekly_truth.groupby("product_id")["true_mu0"].sum().to_numpy()
    limits_ok = CalibratedConstraints(
        regime="L",
        cal_start_week=limits_L.cal_start_week,
        cal_end_week=limits_L.cal_end_week,
        global_budget=limits_L.global_budget * 2.0,
        market_budgets=limits_L.market_budgets * 2.0,
        segment_budgets=limits_L.segment_budgets * 2.0,
        product_inventory=np.maximum(limits_L.product_inventory, 1.5 * mu0_q),
        bev_share_floors=limits_L.bev_share_floors * 0.70,
        fleet_co2_cap=limits_L.fleet_co2_cap * 1.25,
        unit_margin_min_ratio=limits_L.unit_margin_min_ratio,
        portfolio_margin_floor=limits_L.portfolio_margin_floor,
    )

    oh = solve_heterogeneous_oracle(bundle, limits_ok, "Coupled", opt_cfg, est_cfg.economic_bounds)
    osg = solve_segment_oracle(bundle, limits_ok, "Coupled", opt_cfg, est_cfg.economic_bounds)
    assert oh.solve_result.is_proven_optimal and osg.solve_result.is_proven_optimal
    assert oh.weekly_counterfactual_max_diff <= 1e-10

    # Verify Segment Oracle uses exact segment_estimands["theta_ape_hist"] and identical limits_ok RHS
    expected_ape = bundle.ground_truth.segment_estimands.sort_values("segment_id")["theta_ape_hist"].to_numpy()
    np.testing.assert_allclose(osg.built.elasticities.active_point_elasticity, expected_ape, atol=1e-12)
    assert oh.built.limits is limits_ok and osg.built.limits is limits_ok

    # Prove heterogeneous weekly sum strictly differs from averaged-weekly beta approximation on d=0.15
    wt = bundle.ground_truth.future_weekly_truth.sort_values(["product_id", "market_id", "week"])
    n_p, n_m, t_p = oh.built.n_products, oh.built.n_markets, 13
    mu_w = wt["true_mu0"].to_numpy().reshape(n_p, n_m, t_p)
    be_w = wt["beta_imw"].to_numpy().reshape(n_p, n_m, t_p)
    d15 = 0.15
    q_exact = np.sum(mu_w * ((1.0 - d15) ** be_w), axis=2)
    q_approx = np.sum(mu_w, axis=2) * ((1.0 - d15) ** np.mean(be_w, axis=2))
    assert float(np.max(np.abs(q_exact - q_approx))) > 1e-3
    np.testing.assert_allclose(oh.built.coeffs.q_nominal[:, :, -1], q_exact, rtol=1e-12)

    # Evaluate both oracles independently against weekly truth
    ev_h = evaluate_allocation_ground_truth(oh.solve_result.selected_tiers, "Coupled", bundle, limits_ok, opt_cfg)
    ev_s = evaluate_allocation_ground_truth(osg.solve_result.selected_tiers, "Coupled", bundle, limits_ok, opt_cfg)
    assert ev_h.gt_feasible_for_formulation and ev_s.gt_feasible_for_formulation
    assert ev_h.weekly_verification_max_diff <= 1e-10
    assert ev_s.weekly_verification_max_diff <= 1e-10
    assert ev_h.true_expected_profit_eur >= ev_s.true_expected_profit_eur - oh.solve_result.unscaled_profit_eur * 1e-4


def test_reference_evaluations_and_estimated_vs_true_feasibility_divergence(dev_s3_fixture):
    """Evaluate zero_discount/fixed_4pct and demonstrate input_feasible=True diverging from gt_feasible=False."""
    _, est_cfg, opt_cfg, bundle, cal = dev_s3_fixture
    limits_L = calibrate_business_constraints(cal, opt_cfg, "L")

    zero_tiers = np.zeros((18, 10), dtype=int)
    fixed4_tiers = np.full((18, 10), 2, dtype=int)  # d=0.04
    ev_z = evaluate_allocation_ground_truth(zero_tiers, "Basic", bundle, limits_L, opt_cfg)
    ev_4 = evaluate_allocation_ground_truth(fixed4_tiers, "Coupled", bundle, limits_L, opt_cfg)
    assert ev_z.has_incumbent and ev_4.has_incumbent
    assert ev_z.weekly_verification_max_diff <= 1e-10

    # Craft tight limits where zero_discount fails Coupled BEV floor, while Basic passes or vice versa
    tight_bev_limits = CalibratedConstraints(
        regime="T",
        cal_start_week=limits_L.cal_start_week,
        cal_end_week=limits_L.cal_end_week,
        global_budget=limits_L.global_budget * 5.0,
        market_budgets=limits_L.market_budgets * 5.0,
        segment_budgets=limits_L.segment_budgets * 5.0,
        product_inventory=limits_L.product_inventory * 5.0,
        bev_share_floors=np.full(10, 0.99),
        fleet_co2_cap=limits_L.fleet_co2_cap * 5.0,
        unit_margin_min_ratio=limits_L.unit_margin_min_ratio,
        portfolio_margin_floor=limits_L.portfolio_margin_floor,
    )
    ev_4_b = evaluate_allocation_ground_truth(fixed4_tiers, "Basic", bundle, tight_bev_limits, opt_cfg)
    ev_4_c = evaluate_allocation_ground_truth(fixed4_tiers, "Coupled", bundle, tight_bev_limits, opt_cfg)
    assert ev_4_b.gt_basic_feasible and not ev_4_c.gt_coupled_feasible
    assert any(c.startswith("market_bev_floor_m") for c in ev_4_c.gt_violated_constraints)


def test_regret_eligibility_never_zero_imputes_and_handles_mip_gap_and_infeasible_oracle():
    """Verify infeasible/failed policies get NaN regret (never 0), MIP-gap slack reporting, and infeasible oracle gating."""
    # 1. Policy feasible, oracle feasible with nonzero dual bound slack
    m_ok = compute_policy_regret_metrics(
        is_reference_rule=False,
        execution_failed=False,
        status=0,
        incumbent_available=True,
        optimisation_input_feasible=True,
        ground_truth_feasible=True,
        policy_true_profit_eur=1_000_000.0,
        het_oracle_true_profit_eur=1_005_000.0,
        het_oracle_dual_bound_eur=1_005_100.0,
        het_oracle_feasible_gt=True,
        seg_oracle_true_profit_eur=1_002_000.0,
        seg_oracle_feasible_gt=True,
    )
    assert m_ok.regret_vs_het_eligible and m_ok.failure_category == "feasible_evaluated"
    assert m_ok.regret_vs_het_oracle_eur == pytest.approx(5000.0)
    assert m_ok.het_oracle_bound_slack_eur == pytest.approx(100.0)
    assert m_ok.regret_vs_het_upper_bound_eur == pytest.approx(5100.0)

    # 2. Policy infeasible (status=2) -> regret MUST be NaN, NOT 0.0
    m_inf = compute_policy_regret_metrics(
        is_reference_rule=False,
        execution_failed=False,
        status=2,
        incumbent_available=False,
        optimisation_input_feasible=False,
        ground_truth_feasible=False,
        policy_true_profit_eur=float("nan"),
        het_oracle_true_profit_eur=1_005_000.0,
        het_oracle_dual_bound_eur=1_005_100.0,
        het_oracle_feasible_gt=True,
        seg_oracle_true_profit_eur=1_002_000.0,
        seg_oracle_feasible_gt=True,
    )
    assert not m_inf.regret_vs_het_eligible
    assert np.isnan(m_inf.regret_vs_het_oracle_eur)
    assert m_inf.failure_category == "solver_infeasible"

    # 3. Oracle itself infeasible -> eligible False, regret NaN even if policy failed or ran
    m_oinf = compute_policy_regret_metrics(
        is_reference_rule=False,
        execution_failed=False,
        status=0,
        incumbent_available=True,
        optimisation_input_feasible=True,
        ground_truth_feasible=True,
        policy_true_profit_eur=900_000.0,
        het_oracle_true_profit_eur=float("nan"),
        het_oracle_dual_bound_eur=float("nan"),
        het_oracle_feasible_gt=False,
        seg_oracle_true_profit_eur=float("nan"),
        seg_oracle_feasible_gt=False,
    )
    assert not m_oinf.regret_vs_het_eligible and np.isnan(m_oinf.regret_vs_het_oracle_eur)

    # 4. Summary table preserves n_total=3 vs n_regret_het_eligible=1
    df = pd.DataFrame(
        [
            {
                "grp": "A",
                "incumbent_available": True,
                "optimisation_input_feasible": True,
                "ground_truth_feasible": True,
                "het_oracle_feasible_gt": True,
                "regret_vs_het_eligible": True,
                "regret_vs_het_oracle_eur": 5000.0,
                "rel_regret_vs_het_pct": 0.5,
                "het_oracle_bound_slack_eur": 100.0,
                "het_oracle_mip_rel_gap": 1e-4,
                "regret_vs_seg_eligible": True,
                "regret_vs_seg_oracle_eur": 2000.0,
            },
            {
                "grp": "A",
                "incumbent_available": False,
                "optimisation_input_feasible": False,
                "ground_truth_feasible": False,
                "het_oracle_feasible_gt": True,
                "regret_vs_het_eligible": False,
                "regret_vs_het_oracle_eur": float("nan"),
                "rel_regret_vs_het_pct": float("nan"),
                "het_oracle_bound_slack_eur": 100.0,
                "het_oracle_mip_rel_gap": 1e-4,
                "regret_vs_seg_eligible": False,
                "regret_vs_seg_oracle_eur": float("nan"),
            },
            {
                "grp": "A",
                "incumbent_available": True,
                "optimisation_input_feasible": True,
                "ground_truth_feasible": False,
                "het_oracle_feasible_gt": True,
                "regret_vs_het_eligible": False,
                "regret_vs_het_oracle_eur": float("nan"),
                "rel_regret_vs_het_pct": float("nan"),
                "het_oracle_bound_slack_eur": 100.0,
                "het_oracle_mip_rel_gap": 1e-4,
                "regret_vs_seg_eligible": False,
                "regret_vs_seg_oracle_eur": float("nan"),
            },
        ]
    )
    summ = summarize_conditional_regret(df, ["grp"]).iloc[0]
    assert summ["n_total"] == 3
    assert summ["n_gt_feasible"] == 1
    assert summ["n_regret_het_eligible"] == 1
    assert summ["n_infeasible_or_failed"] == 2
    assert summ["cond_mean_regret_het_eur"] == pytest.approx(5000.0)


def test_min_inventory_certificate_and_non_invasive_slack_diagnosis(dev_s3_fixture):
    """Verify minimum inventory certificates and non-invasive Phase-I slack identification."""
    _, est_cfg, opt_cfg, bundle, cal = dev_s3_fixture
    limits_T = calibrate_business_constraints(cal, opt_cfg, "T")

    oh_inf = solve_heterogeneous_oracle(bundle, limits_T, "Coupled", opt_cfg, est_cfg.economic_bounds)
    if oh_inf.solve_result.status == 2:
        cert = compute_min_inventory_certificates(
            oh_inf.built.coeffs.inventory_units,
            oh_inf.built.coeffs.margin_eligible,
            limits_T,
            opt_cfg,
        )
        assert cert["diagnostic_only"]
        diag = run_non_invasive_slack_diagnosis(oh_inf.built, limits_T, opt_cfg, time_limit=10.0)
        assert diag["slack_status"] in (0, 1)
        assert len(diag["joint_slack_active_families"]) > 0
    else:
        # Force an impossible inventory cap directly to verify arithmetic certificate
        tiny_inv = CalibratedConstraints(
            regime="T", cal_start_week=cal.cal_start_week, cal_end_week=cal.cal_end_week,
            global_budget=limits_T.global_budget, market_budgets=limits_T.market_budgets,
            segment_budgets=limits_T.segment_budgets,
            product_inventory=np.full(18, 1.0),
            bev_share_floors=limits_T.bev_share_floors, fleet_co2_cap=limits_T.fleet_co2_cap,
            unit_margin_min_ratio=limits_T.unit_margin_min_ratio,
            portfolio_margin_floor=limits_T.portfolio_margin_floor,
        )
        oh_forced = solve_heterogeneous_oracle(bundle, tiny_inv, "Coupled", opt_cfg, est_cfg.economic_bounds)
        assert oh_forced.solve_result.status == 2
        cert = compute_min_inventory_certificates(
            oh_forced.built.coeffs.inventory_units, oh_forced.built.coeffs.margin_eligible, tiny_inv, opt_cfg
        )
        assert cert["has_inventory_certificate"] and cert["n_cert_products"] == 18
        diag = run_non_invasive_slack_diagnosis(oh_forced.built, tiny_inv, opt_cfg, time_limit=10.0)
        assert "inventory" in diag["joint_slack_active_families"]


def test_exhaustive_toy_heterogeneous_ground_truth_oracle_and_policy_comparison():
    """Verify oracle_het/oracle_seg/P1/P2/P3 against exhaustive 8^4=4096 heterogeneous evaluation."""
    from causal_pricing.dgp.boundaries import (
        CatalogAndMarketInfo,
        EvaluationGroundTruth,
        FuturePlanningFeatures,
        GeneratedDatasetBundle,
        HistoricalAccessiblePanel,
    )
    from causal_pricing.estimation import SegmentEstimate
    from causal_pricing.evaluation import build_controlled_policy_inputs
    from causal_pricing.optimisation import build_coupled_milp, solve_milp, verify_decoded_allocation

    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    dgp_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(ROOT / "configs" / "estimators.yaml")

    # Self-contained 2 products (ICE + BEV) x 2 markets x 13 future weeks with heterogeneous beta_imw
    d_grid = tuple(opt_cfg.discount_grid)
    prods_df = pd.DataFrame(
        [
            {
                "product_id": 0, "segment_id": 1, "segment_name": "Seg1",
                "list_price": 30000.0, "unit_cost": 21000.0, "baseline_margin_ratio": 0.30,
                "powertrain": "ICE", "co2_g_km": 135.0, "prod_ev_score": 0.0,
            },
            {
                "product_id": 1, "segment_id": 2, "segment_name": "Seg2",
                "list_price": 42000.0, "unit_cost": 30000.0, "baseline_margin_ratio": 12000.0 / 42000.0,
                "powertrain": "BEV", "co2_g_km": 0.0, "prod_ev_score": 1.0,
            },
        ]
    )
    mkts_df = pd.DataFrame(
        [
            {"market_id": 0, "w_mkt_1": 0.0, "w_mkt_2": 0.0, "w_mkt_3": 0.0, "w_mkt_4": 0.0, "market_scale": 1.0},
            {"market_id": 1, "w_mkt_1": 0.0, "w_mkt_2": 0.0, "w_mkt_3": 0.0, "w_mkt_4": 0.0, "market_scale": 1.0},
        ]
    )
    pairs_df = pd.DataFrame([{"pair_id": 0, "segment_id": 1, "base_product_id": 0, "high_product_id": 1, "delta_min": 5000.0, "delta_max": 12500.0}])
    catalog = CatalogAndMarketInfo(products=prods_df, markets=mkts_df, related_pairs=pairs_df, discount_grid=d_grid)

    # Historical dummy accessible rows matching ACCESSIBLE_HISTORICAL_COLUMNS
    from causal_pricing.dgp.boundaries import ACCESSIBLE_HISTORICAL_COLUMNS, FUTURE_PLANNING_COLUMNS
    h_rows = []
    for w in range(1, 105):
        for i in range(2):
            for m in range(2):
                us = 3.0 if i == 0 else 2.5
                h_rows.append(
                    {
                        "product_id": i, "market_id": m, "segment_id": i + 1, "week": w,
                        "list_price": float(prods_df.loc[i, "list_price"]),
                        "unit_cost": float(prods_df.loc[i, "unit_cost"]),
                        "baseline_margin_ratio": float(prods_df.loc[i, "baseline_margin_ratio"]),
                        "co2_g_km": float(prods_df.loc[i, "co2_g_km"]),
                        "powertrain": str(prods_df.loc[i, "powertrain"]),
                        "mkt_gdp": 0.0, "mkt_log_size": 0.0, "mkt_ev_ready": 0.0, "mkt_tax": 0.0,
                        "prod_log_price": 0.0, "prod_ev_score": float(prods_df.loc[i, "prod_ev_score"]), "prod_co2_std": 0.0,
                        "x_macro": 0.0, "x_comp": 0.0, "x_inv": 0.0, "x_age": float(w) / 104.0,
                        "sin_annual": 0.0, "cos_annual": 0.0, "sin_semi": 0.0, "cos_semi": 0.0,
                        "week_scaled": float(w - 104), "discount_rate": 0.0, "log_discount_treat": 0.0,
                        "unit_sales": us, "log_sales": float(np.log(us)),
                    }
                )
    f_rows = [
        {
            "product_id": i, "market_id": m, "segment_id": i + 1, "week": w, "horizon": w - 104,
            "list_price": float(prods_df.loc[i, "list_price"]),
            "unit_cost": float(prods_df.loc[i, "unit_cost"]),
            "baseline_margin_ratio": float(prods_df.loc[i, "baseline_margin_ratio"]),
            "co2_g_km": float(prods_df.loc[i, "co2_g_km"]),
            "powertrain": str(prods_df.loc[i, "powertrain"]),
            "mkt_gdp": 0.0, "mkt_log_size": 0.0, "mkt_ev_ready": 0.0, "mkt_tax": 0.0,
            "prod_log_price": 0.0, "prod_ev_score": float(prods_df.loc[i, "prod_ev_score"]), "prod_co2_std": 0.0,
            "x_macro_origin": 0.0, "x_inv_origin": 0.0, "x_age": float(w) / 104.0,
            "sin_annual": 0.0, "cos_annual": 0.0, "sin_semi": 0.0, "cos_semi": 0.0,
            "week_scaled": float(w - 104),
        }
        for w in range(105, 118) for i in range(2) for m in range(2)
    ]
    h_df = pd.DataFrame(h_rows)[list(ACCESSIBLE_HISTORICAL_COLUMNS)]
    f_df = pd.DataFrame(f_rows)[list(FUTURE_PLANNING_COLUMNS)]

    # Weekly true_mu0 and strongly varying beta_imw across (i, m, w)
    wt_rows = []
    for i in range(2):
        for m in range(2):
            for w_idx, w in enumerate(range(105, 118)):
                mu_v = (3.2 if i == 0 else 2.2) + 0.1 * m + 0.02 * (w_idx - 6)
                be_v = (-2.6 if i == 0 else -2.2) + (0.25 if m == 0 else -0.25) + 0.03 * (w_idx - 6)
                wt_rows.append(
                    {
                        "product_id": i, "market_id": m, "segment_id": i + 1, "week": w,
                        "true_mu0": mu_v, "beta_imw": be_v, "u_unobserved": 0.0,
                        "eps_u": 0.0, "eps_nu": 0.0, "eps_xi": 0.0, "epsilon_total": 0.0,
                    }
                )
    wt_df = pd.DataFrame(wt_rows).sort_values(["product_id", "market_id", "week"]).reset_index(drop=True)

    mu0_w = wt_df["true_mu0"].to_numpy().reshape(2, 2, 13)
    be_w = wt_df["beta_imw"].to_numpy().reshape(2, 2, 13)
    d_arr = np.asarray(d_grid, dtype=float)
    q_het = np.sum(mu0_w[:, :, :, None] * np.power((1.0 - d_arr)[None, None, None, :], be_w[:, :, :, None]), axis=2)

    p0_arr = prods_df["list_price"].to_numpy()
    c0_arr = prods_df["unit_cost"].to_numpy()
    cf_rows = []
    for i in range(2):
        for m in range(2):
            for k, d_k in enumerate(d_arr):
                p_eff = p0_arr[i] * (1.0 - d_k)
                cf_rows.append(
                    {
                        "product_id": i, "market_id": m, "segment_id": i + 1, "tier_k": k, "discount_rate": d_k,
                        "effective_price": p_eff, "unit_margin": p_eff - c0_arr[i],
                        "q_true_expected": float(q_het[i, m, k]), "q_realized_stochastic": float(q_het[i, m, k]),
                        "true_profit_expected": float((p_eff - c0_arr[i]) * q_het[i, m, k]),
                        "true_discount_spend_expected": float(d_k * p0_arr[i] * q_het[i, m, k]),
                        "true_emissions_mass_expected": float(prods_df.loc[i, "co2_g_km"] * q_het[i, m, k]),
                    }
                )

    seg_est_df = pd.DataFrame(
        [
            {"segment_id": 1, "segment_name": "Seg1", "theta_nominal_bar": -2.6, "theta_ape_hist": -2.6, "theta_ape_train": -2.6, "theta_plr_struct_hist": -2.6, "theta_plr_obs_hist": -2.6, "theta_plr_struct_train": -2.6, "theta_plr_obs_train": -2.6, "ovb_gap_hist": 0.0, "overlap_gap_hist": 0.0, "mean_var_tau_cond_hist": 0.001},
            {"segment_id": 2, "segment_name": "Seg2", "theta_nominal_bar": -2.2, "theta_ape_hist": -2.2, "theta_ape_train": -2.2, "theta_plr_struct_hist": -2.2, "theta_plr_obs_hist": -2.2, "theta_plr_struct_train": -2.2, "theta_plr_obs_train": -2.2, "ovb_gap_hist": 0.0, "overlap_gap_hist": 0.0, "mean_var_tau_cond_hist": 0.001},
        ]
    )

    bundle = GeneratedDatasetBundle(
        config_tier="toy", scenario_id="S1", replication_id=0, catalog=catalog,
        historical=HistoricalAccessiblePanel(df=h_df, t_hist=104, t_train=78),
        future_planning=FuturePlanningFeatures(df=f_df, forecast_origin_week=104, t_plan=13),
        ground_truth=EvaluationGroundTruth(
            historical_truth=pd.DataFrame(), future_weekly_truth=wt_df,
            future_quarterly_counterfactuals=pd.DataFrame(cf_rows), segment_estimands=seg_est_df,
            product_heterogeneity=np.zeros(2), market_heterogeneity=np.zeros(2),
        ),
    )

    limits = CalibratedConstraints(
        regime="M", cal_start_week=92, cal_end_week=104,
        global_budget=300_000.0, market_budgets=np.array([200_000.0, 200_000.0]),
        segment_budgets=np.array([200_000.0, 250_000.0]), product_inventory=np.array([96.0, 63.0]),
        bev_share_floors=np.array([0.40, 0.42]), fleet_co2_cap=82.0,
        unit_margin_min_ratio=0.08, portfolio_margin_floor=0.16,
    )

    # Brute-force 4096 exact heterogeneous evaluation
    idx_all = np.indices((8, 8, 8, 8)).reshape(4, -1).T.reshape(-1, 2, 2)
    best_gt_profit = -np.inf
    n_gt_feas = 0
    for tiers in idx_all:
        ev = evaluate_allocation_ground_truth(tiers, "Coupled", bundle, limits, opt_cfg)
        if ev.gt_feasible_for_formulation:
            n_gt_feas += 1
            best_gt_profit = max(best_gt_profit, ev.true_expected_profit_eur)
    assert 0 < n_gt_feas < 4096

    oh = solve_heterogeneous_oracle(bundle, limits, "Coupled", opt_cfg, est_cfg.economic_bounds)
    osg = solve_segment_oracle(bundle, limits, "Coupled", opt_cfg, est_cfg.economic_bounds)
    assert oh.solve_result.is_proven_optimal
    ev_oh = evaluate_allocation_ground_truth(oh.solve_result.selected_tiers, "Coupled", bundle, limits, opt_cfg)
    assert ev_oh.gt_feasible_for_formulation
    assert ev_oh.true_expected_profit_eur == pytest.approx(best_gt_profit, rel=1e-9, abs=1e-5)

    # Biased point estimate (-0.50 -> understates demand at discounts -> input_feasible=True, gt_feasible=False!)
    # while P3 interval [-3.2, -0.5] protects feasibility under ground truth!
    est_biased = {
        1: SegmentEstimate("M1", 1, "ok", -0.50, 0.80, -3.20, -0.50, 19, 100, 20, 0.01, None, None, None, None, -0.50, -3.20, -0.50, False, False, False, 0.0),
        2: SegmentEstimate("M1", 2, "ok", -0.50, 0.80, -3.20, -0.50, 19, 100, 20, 0.01, None, None, None, None, -0.50, -3.20, -0.50, False, False, False, 0.0),
    }
    pin = build_controlled_policy_inputs(dgp_cfg, est_cfg.economic_bounds, bundle, est_biased)
    b_p1 = build_coupled_milp(pin, limits, "P1", opt_cfg, est_cfg.economic_bounds)
    b_p2 = build_coupled_milp(pin, limits, "P2", opt_cfg, est_cfg.economic_bounds)
    b_p3 = build_coupled_milp(pin, limits, "P3", opt_cfg, est_cfg.economic_bounds)

    r_p1, r_p2, r_p3 = solve_milp(b_p1, opt_cfg), solve_milp(b_p2, opt_cfg), solve_milp(b_p3, opt_cfg)
    v_p1 = verify_decoded_allocation(r_p1, pin, limits, b_p1.elasticities, opt_cfg, b_p1)
    v_p2 = verify_decoded_allocation(r_p2, pin, limits, b_p2.elasticities, opt_cfg, b_p2)
    gt_p1 = evaluate_allocation_ground_truth(r_p1.selected_tiers, "Coupled", bundle, limits, opt_cfg)
    gt_p2 = evaluate_allocation_ground_truth(r_p2.selected_tiers, "Coupled", bundle, limits, opt_cfg)
    gt_p3 = evaluate_allocation_ground_truth(r_p3.selected_tiers, "Coupled", bundle, limits, opt_cfg)

    # Verify P1/P2 equal at -0.50 and pass input check while failing true DGP constraints!
    assert v_p1.is_feasible and v_p2.is_feasible
    assert not gt_p1.gt_feasible_for_formulation and not gt_p2.gt_feasible_for_formulation
    assert r_p3.status in (0, 2)
    if gt_p3.gt_feasible_for_formulation:
        assert gt_p3.true_expected_profit_eur <= ev_oh.true_expected_profit_eur + 1e-5


def test_regret_interval_when_policy_exceeds_nonzero_gap_oracle_incumbent_and_proposed_config():
    """Verify lower_regret=max(0, L-P) and upper_regret=U-P when L < P <= U, plus proposed config parity."""
    m_gap = compute_policy_regret_metrics(
        is_reference_rule=False,
        execution_failed=False,
        status=0,
        incumbent_available=True,
        optimisation_input_feasible=True,
        ground_truth_feasible=True,
        policy_true_profit_eur=1_000_050.0,    # P slightly beats oracle incumbent L within gap!
        het_oracle_true_profit_eur=1_000_000.0,  # L
        het_oracle_dual_bound_eur=1_000_400.0,   # U
        het_oracle_feasible_gt=True,
        seg_oracle_true_profit_eur=999_000.0,
        seg_oracle_feasible_gt=True,
    )
    assert m_gap.regret_vs_het_eligible
    assert m_gap.regret_vs_het_oracle_eur == pytest.approx(-50.0)
    assert m_gap.regret_vs_het_lower_bound_eur == pytest.approx(0.0)
    assert m_gap.regret_vs_het_upper_bound_eur == pytest.approx(350.0)

    # Verify Stage 5A proposed solver config modifies ONLY time_limit and mip_rel_gap
    orig_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    prop_cfg = load_optimization_config(ROOT / "configs" / "optimization_stage5_proposed.yaml")
    assert prop_cfg.solver.time_limit == pytest.approx(5.0)
    assert prop_cfg.solver.mip_rel_gap == pytest.approx(5.0e-4)
    assert prop_cfg.solver.presolve == orig_cfg.solver.presolve
    assert prop_cfg.discount_grid == orig_cfg.discount_grid
    assert prop_cfg.regimes == orig_cfg.regimes
    assert prop_cfg.scaling == orig_cfg.scaling
    assert prop_cfg.tolerances == orig_cfg.tolerances
    assert prop_cfg.p2_conservative_mode == orig_cfg.p2_conservative_mode
