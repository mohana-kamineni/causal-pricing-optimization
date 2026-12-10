"""Stage 4A mathematical, structural, robustness, and exhaustive enumeration tests for MILP optimisation."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from causal_pricing.config import (
    EconomicBoundsConfig,
    OptimizationConfig,
    load_dgp_config,
    load_estimators_config,
    load_forecasting_config,
    load_optimization_config,
)
from causal_pricing.dgp import simulate_replication
from causal_pricing.estimation import fit_adjusted_ols, prepare_segment_estimation_frame
from causal_pricing.forecasting import (
    AccessibleCalibrationInputs,
    OptimisationPolicyInputs,
    build_optimisation_policy_inputs,
    compute_accessible_calibration_inputs,
    run_operational_forecast_tracks,
)
from causal_pricing.optimisation import (
    CalibratedConstraints,
    OptimisationInputError,
    SolveMILPResult,
    build_basic_milp,
    build_coupled_milp,
    build_milp,
    calibrate_business_constraints,
    compute_discount_coefficient_grid,
    extract_policy_elasticities,
    solve_milp,
    validate_optimisation_inputs,
    verify_decoded_allocation,
)


ROOT = Path(__file__).resolve().parents[1]


def _make_toy_inputs(
    opt_cfg: OptimizationConfig,
    *,
    p0: Tuple[float, float] = (30000.0, 42000.0),
    c0: Tuple[float, float] = (23000.0, 31000.0),
    co2: Tuple[float, float] = (140.0, 0.0),
    powertrain: Tuple[str, str] = ("ICE", "BEV"),
    mu0: Tuple[Tuple[float, float], Tuple[float, float]] = ((40.0, 35.0), (20.0, 25.0)),
    eps_point: Tuple[float, float] = (-2.4, -1.8),
    eps_lo: Tuple[float, float] = (-3.0, -2.3),
    eps_hi: Tuple[float, float] = (-1.8, -1.3),
    cal_global_rev: float = 2_500_000.0,
    cal_mkt_rev: Tuple[float, float] = (1_200_000.0, 1_300_000.0),
    cal_seg_rev: Tuple[float, float] = (1_200_000.0, 1_300_000.0),
    cal_prod_q: Tuple[float, float] = (90.0, 50.0),
    cal_bev_share: Tuple[float, float] = (0.35, 0.42),
    cal_fleet_co2: float = 110.0,
    delta_min: float = 4000.0,
    delta_max: float = 13000.0,
    is_deployable: Tuple[bool, bool] = (True, True),
) -> OptimisationPolicyInputs:
    """Build a self-contained 2-product x 2-market x 2-segment toy OptimisationPolicyInputs."""
    pm_rows = []
    for i in range(2):
        for m in range(2):
            pm_rows.append(
                {
                    "product_id": i,
                    "market_id": m,
                    "segment_id": i + 1,
                    "powertrain": powertrain[i],
                    "list_price": float(p0[i]),
                    "unit_cost": float(c0[i]),
                    "co2_g_km": float(co2[i]),
                    "mu0_hat_quarterly": float(mu0[i][m]),
                }
            )
    pm_df = pd.DataFrame(pm_rows)

    seg_rows = []
    for s_idx in range(2):
        ep, elo, ehi = float(eps_point[s_idx]), float(eps_lo[s_idx]), float(eps_hi[s_idx])
        dep = bool(is_deployable[s_idx])
        seg_rows.append(
            {
                "segment_id": s_idx + 1,
                "theta_hat": ep,
                "ci_stat_low": elo,
                "ci_stat_high": ehi,
                "econ_point": ep if dep else float("nan"),
                "econ_ci_low": elo if dep else float("nan"),
                "econ_ci_high": ehi if dep else float("nan"),
                "empty_econ_intersection": False,
                "sign_violation": False,
                "bound_violation": False,
                "is_deployable": dep,
            }
        )
    seg_df = pd.DataFrame(seg_rows)

    pairs_df = pd.DataFrame(
        [
            {
                "pair_id": 1,
                "base_product_id": 0,
                "high_product_id": 1,
                "delta_min": float(delta_min),
                "delta_max": float(delta_max),
            }
        ]
    )

    d_grid = tuple(opt_cfg.discount_grid)
    opt_rows = []
    for i in range(2):
        for k, d_val in enumerate(d_grid):
            p_eff = p0[i] * (1.0 - d_val)
            u_m = p_eff - c0[i]
            opt_rows.append(
                {
                    "product_id": i,
                    "tier_k": k,
                    "discount_rate": float(d_val),
                    "effective_price": p_eff,
                    "unit_margin": u_m,
                    "margin_eligible": bool(u_m >= opt_cfg.unit_margin_min_ratio * p0[i] - 1e-12),
                }
            )

    cal = AccessibleCalibrationInputs(
        cal_start_week=92,
        cal_end_week=104,
        product_market_cal=pm_df[["product_id", "market_id"]].assign(q_obs_cal=25.0),
        product_cal=pd.DataFrame({"product_id": [0, 1], "q_obs_cal_i": list(cal_prod_q)}),
        market_cal=pd.DataFrame(
            {
                "market_id": [0, 1],
                "r_obs_cal_m": list(cal_mkt_rev),
                "s_bev_obs_cal_m": list(cal_bev_share),
            }
        ),
        segment_cal=pd.DataFrame({"segment_id": [1, 2], "r_obs_cal_s": list(cal_seg_rev)}),
        global_revenue_cal=float(cal_global_rev),
        fleet_co2_obs_cal=float(cal_fleet_co2),
    )

    return OptimisationPolicyInputs(
        config_tier="toy",
        scenario_id="S1",
        replication_id=0,
        track_name="toy",
        estimator_source="toy",
        t_hist=104,
        t_plan=13,
        plan_start=105,
        plan_end=117,
        discount_grid=d_grid,
        product_market_df=pm_df,
        segment_elasticity_df=seg_df,
        related_pairs_df=pairs_df,
        discount_options_df=pd.DataFrame(opt_rows),
        calibration=cal,
    )


def _exhaustive_solve_toy(
    inputs: OptimisationPolicyInputs,
    limits: CalibratedConstraints,
    formulation: str,
    policy_mode: str,
    opt_cfg: OptimizationConfig,
    econ_bounds: EconomicBoundsConfig,
) -> Dict[str, object]:
    """Brute-force vectorized enumeration of all K^(2*2) allocations in raw unscaled arithmetic."""
    d_grid = np.asarray(inputs.discount_grid, dtype=float)
    n_k = len(d_grid)
    pm = inputs.product_market_df.sort_values(["product_id", "market_id"]).reset_index(drop=True)
    p0 = pm["list_price"].to_numpy(dtype=float).reshape(2, 2)[:, 0]
    c0 = pm["unit_cost"].to_numpy(dtype=float).reshape(2, 2)[:, 0]
    co2 = pm["co2_g_km"].to_numpy(dtype=float).reshape(2, 2)[:, 0]
    is_bev = (pm["powertrain"].to_numpy().reshape(2, 2)[:, 0] == "BEV").astype(float)
    mu0 = pm["mu0_hat_quarterly"].to_numpy(dtype=float).reshape(2, 2)

    el = extract_policy_elasticities(inputs, policy_mode, opt_cfg, econ_bounds)
    eps_lo = el.robust_low_elasticity[:, None]
    eps_hi = el.robust_high_elasticity[:, None]

    # All n_k^4 tier tuples reshaped as (N_alloc, 2, 2)
    grid_idx = np.indices((n_k, n_k, n_k, n_k)).reshape(4, -1).T.reshape(-1, 2, 2)
    n_alloc = grid_idx.shape[0]
    d_sel = d_grid[grid_idx]                            # (N, 2, 2)
    p_sel = p0[None, :, None] * (1.0 - d_sel)           # (N, 2, 2)
    m_sel = p_sel - c0[None, :, None]                   # (N, 2, 2)

    q_low = mu0[None, :, :] * np.power(1.0 - d_sel, eps_hi[None, :, :])
    q_high = mu0[None, :, :] * np.power(1.0 - d_sel, eps_lo[None, :, :])

    feasible = np.ones(n_alloc, dtype=bool)
    # 1. Unit margin >= 8% P0
    feasible &= np.all(m_sel >= opt_cfg.unit_margin_min_ratio * p0[None, :, None] - 1e-12, axis=(1, 2))

    # 2. Budgets (worst-case q_high)
    spend = (d_sel * p0[None, :, None]) * q_high
    feasible &= np.sum(spend, axis=(1, 2)) <= limits.global_budget + 1e-6
    feasible &= np.all(np.sum(spend, axis=1) <= limits.market_budgets[None, :] + 1e-6, axis=1)
    feasible &= np.all(np.sum(spend, axis=2) <= limits.segment_budgets[None, :] + 1e-6, axis=1)

    # 3. Inventory (worst-case q_high)
    feasible &= np.all(np.sum(q_high, axis=2) <= limits.product_inventory[None, :] + 1e-6, axis=1)

    # 4. Portfolio margin floor (>= 0 mixed-sign inner approx)
    a_pm = m_sel - limits.portfolio_margin_floor * p_sel
    q_pm = np.where(a_pm >= 0.0, q_low, q_high)
    feasible &= np.sum(a_pm * q_pm, axis=(1, 2)) >= -1e-6

    if formulation == "Coupled":
        # 5. Market BEV floors
        for m in range(2):
            a_bev_m = is_bev - limits.bev_share_floors[m]
            q_bev_m = np.where(a_bev_m[None, :] >= 0.0, q_low[:, :, m], q_high[:, :, m])
            feasible &= np.sum(a_bev_m[None, :] * q_bev_m, axis=1) >= -1e-9

        # 6. Fleet CO2 cap
        a_co2 = (co2 - limits.fleet_co2_cap)[:, None]
        q_co2 = np.where(a_co2[None, :, :] >= 0.0, q_high, q_low)
        feasible &= np.sum(a_co2[None, :, :] * q_co2, axis=(1, 2)) <= 1e-9

        # 7. Price gap [delta_min, delta_max] for pair (0, 1)
        pair_row = inputs.related_pairs_df.iloc[0]
        gap = p_sel[:, 1, :] - p_sel[:, 0, :]
        feasible &= np.all(gap >= float(pair_row["delta_min"]) - 1e-7, axis=1)
        feasible &= np.all(gap <= float(pair_row["delta_max"]) + 1e-7, axis=1)

    # Objective worst-case profit
    q_obj = np.where(m_sel >= 0.0, q_low, q_high)
    profits = np.sum(m_sel * q_obj, axis=(1, 2))

    feas_idx = np.where(feasible)[0]
    best_profit = float(np.max(profits[feas_idx])) if len(feas_idx) > 0 else float("nan")
    best_tiers = grid_idx[feas_idx[int(np.argmax(profits[feas_idx]))]] if len(feas_idx) > 0 else None
    return {
        "n_total": n_alloc,
        "n_feasible": int(len(feas_idx)),
        "best_profit": best_profit,
        "best_tiers": best_tiers,
        "all_profits": profits,
        "all_feasible": feasible,
        "all_tiers": grid_idx,
    }


@pytest.fixture(scope="module")
def dev_fixture():
    """Shared Dev S1 rep=0 policy inputs built cleanly via Stage 3B readiness pipeline."""
    dgp_cfg = load_dgp_config(ROOT / "configs" / "dgp_dev.yaml")
    est_cfg = load_estimators_config(ROOT / "configs" / "estimators.yaml")
    fcast_cfg = load_forecasting_config(ROOT / "configs" / "forecasting.yaml")
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")

    bundle = simulate_replication(dgp_cfg, "S1", 0)
    seg_ids = [s.segment_id for s in dgp_cfg.segments]
    val_est = {
        "M2_Adjusted_OLS": {
            sid: fit_adjusted_ols(prepare_segment_estimation_frame(bundle.historical, sid, "train"), est_cfg)
            for sid in seg_ids
        }
    }
    full_est = {
        "M2_Adjusted_OLS": {
            sid: fit_adjusted_ols(prepare_segment_estimation_frame(bundle.historical, sid, "hist"), est_cfg)
            for sid in seg_ids
        }
    }
    suite = run_operational_forecast_tracks(
        panel=bundle.historical,
        future_planning=bundle.future_planning,
        val_estimates_by_estimator=val_est,
        full_estimates_by_estimator=full_est,
        expected_segment_ids=seg_ids,
        forecast_cfg=fcast_cfg,
        econ_bounds=est_cfg.economic_bounds,
        shared_reference_estimator="M2_Adjusted_OLS",
    )
    inputs = build_optimisation_policy_inputs(
        dgp_cfg, est_cfg.economic_bounds, "S1", 0, bundle.historical, bundle.catalog,
        bundle.future_planning, suite.shared_baseline, full_est["M2_Adjusted_OLS"],
    )
    return dgp_cfg, est_cfg, opt_cfg, bundle, inputs


def test_optimisation_modules_never_import_ground_truth():
    """Static AST audit: src/causal_pricing/optimisation/ never imports simulator or ground truth."""
    opt_dir = ROOT / "src" / "causal_pricing" / "optimisation"
    forbidden = {"EvaluationGroundTruth", "true_mu0", "beta_imw", "oracle_elasticities"}
    for py_path in opt_dir.glob("*.py"):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "simulator" not in node.module, f"{py_path.name} imports simulator"
                for alias in node.names:
                    assert alias.name not in forbidden, f"{py_path.name} imports {alias.name}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden, f"{py_path.name} references {node.id}"


def test_calibration_identical_across_policies_and_monotonic_regimes(dev_fixture):
    """L/M/T limits are calibrated solely from accessible W_cal, monotonic in tightness, and identical across policies."""
    _, _, opt_cfg, _, inputs = dev_fixture
    limits_L = calibrate_business_constraints(inputs.calibration, opt_cfg, "L")
    limits_M = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")
    limits_T = calibrate_business_constraints(inputs.calibration, opt_cfg, "T")

    assert limits_L.cal_start_week == 92 and limits_L.cal_end_week == 104
    assert limits_L.global_budget > limits_M.global_budget > limits_T.global_budget
    assert np.all(limits_L.market_budgets > limits_M.market_budgets)
    assert np.all(limits_M.market_budgets > limits_T.market_budgets)
    assert np.all(limits_L.product_inventory > limits_M.product_inventory)
    assert np.all(limits_M.product_inventory > limits_T.product_inventory)
    assert np.all(limits_L.bev_share_floors <= limits_M.bev_share_floors)
    assert np.all(limits_M.bev_share_floors <= limits_T.bev_share_floors)
    assert limits_L.fleet_co2_cap > limits_M.fleet_co2_cap > limits_T.fleet_co2_cap

    # Exact calibration ratios against raw W_cal sums
    assert limits_M.global_budget == pytest.approx(opt_cfg.regimes["M"].global_budget_mult * inputs.calibration.global_revenue_cal)

    # P1/P2/P3 all receive the exact same CalibratedConstraints object/values
    limits_M_2 = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")
    assert limits_M.global_budget == limits_M_2.global_budget
    assert np.array_equal(limits_M.market_budgets, limits_M_2.market_budgets)


def test_discount_algebra_margin_eligibility_and_scaling_equivalence(dev_fixture):
    """Verify (1-d)^eps demand formula, d=0 identity, 8% margin cutoff ub=0, and scaled vs unscaled solve match."""
    _, est_cfg, opt_cfg, _, inputs = dev_fixture
    limits_M = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")
    el = extract_policy_elasticities(inputs, "P1", opt_cfg, est_cfg.economic_bounds)
    coeffs = compute_discount_coefficient_grid(inputs, el, limits_M, opt_cfg)

    # d=0 identity: effective_price == list_price and q_nominal[:,:,0] == mu0
    assert coeffs.discount_grid[0] == 0.0
    np.testing.assert_allclose(
        coeffs.effective_price[:, :, 0],
        np.broadcast_to(coeffs.list_price[:, None], coeffs.effective_price[:, :, 0].shape),
        atol=1e-12,
    )
    np.testing.assert_allclose(coeffs.q_nominal[:, :, 0], coeffs.mu0_quarterly, atol=1e-12)
    assert np.all(coeffs.budget_spend[:, :, 0] == 0.0)

    # Exact formula check for k=4 (d=0.08)
    k = 4
    d_k = coeffs.discount_grid[k]
    for i in range(coeffs.n_products):
        eps_i = el.econ_point[coeffs.product_segments[i] - 1]
        expected_q = coeffs.mu0_quarterly[i, :] * ((1.0 - d_k) ** eps_i)
        np.testing.assert_allclose(coeffs.q_nominal[i, :, k], expected_q, rtol=1e-12)
        expected_m = coeffs.list_price[i] * (1.0 - d_k) - coeffs.unit_cost[i]
        np.testing.assert_allclose(coeffs.unit_margin[i, :, k], expected_m, rtol=1e-12)

    # 8% margin eligibility must match coeffs.margin_eligible -> var_ub on Dev, and force var_ub==0 on low-margin products
    built_scaled = build_coupled_milp(inputs, limits_M, "P1", opt_cfg, est_cfg.economic_bounds)
    expected_ub = np.where(coeffs.margin_eligible.ravel(), 1.0, 0.0)
    np.testing.assert_array_equal(built_scaled.var_ub, expected_ub)

    low_margin_inputs = _make_toy_inputs(opt_cfg, p0=(30000.0, 42000.0), c0=(24600.0, 31000.0))  # prod 0 baseline margin = 18% -> d>=0.12 breaches 8%
    lm_built = build_basic_milp(
        low_margin_inputs, calibrate_business_constraints(low_margin_inputs.calibration, opt_cfg, "L"),
        "P1", opt_cfg, est_cfg.economic_bounds
    )
    ub_3d = lm_built.var_ub.reshape(2, 2, 8)
    assert np.all(ub_3d[0, :, :6] == 1.0)
    assert np.all(ub_3d[0, :, 6:] == 0.0)  # d in {0.12, 0.15} blocked by 8% margin floor!

    # Unscaled solve (scales = 1.0) vs scaled solve (1e-6, 1e-3, 1e-3) must produce identical unscaled profit
    # Use relaxed feasible inventory cap on Dev 18x10 inputs so both scaled and unscaled hit proven optimum
    mu0_by_p = inputs.product_market_df.groupby("product_id")["mu0_hat_quarterly"].sum().to_numpy()
    limits_feas = CalibratedConstraints(
        regime="L",
        cal_start_week=limits_M.cal_start_week,
        cal_end_week=limits_M.cal_end_week,
        global_budget=limits_M.global_budget * 2.0,
        market_budgets=limits_M.market_budgets * 2.0,
        segment_budgets=limits_M.segment_budgets * 2.0,
        product_inventory=np.maximum(limits_M.product_inventory, 1.50 * mu0_by_p),
        bev_share_floors=limits_M.bev_share_floors * 0.70,
        fleet_co2_cap=limits_M.fleet_co2_cap * 1.25,
        unit_margin_min_ratio=limits_M.unit_margin_min_ratio,
        portfolio_margin_floor=limits_M.portfolio_margin_floor,
    )
    unscaled_cfg = opt_cfg.model_copy(
        update={
            "scaling": opt_cfg.scaling.model_copy(
                update={"monetary_scale": 1.0, "unit_scale": 1.0, "price_gap_scale": 1.0}
            )
        }
    )
    built_scaled_ok = build_coupled_milp(inputs, limits_feas, "P1", opt_cfg, est_cfg.economic_bounds)
    built_unscaled = build_coupled_milp(inputs, limits_feas, "P1", unscaled_cfg, est_cfg.economic_bounds)
    res_scaled = solve_milp(built_scaled_ok, opt_cfg)
    res_unscaled = solve_milp(built_unscaled, unscaled_cfg)

    assert res_scaled.is_proven_optimal and res_unscaled.is_proven_optimal
    assert res_scaled.unscaled_profit_eur == pytest.approx(res_unscaled.unscaled_profit_eur, rel=1e-6)
    rep = verify_decoded_allocation(res_scaled, inputs, limits_feas, built_scaled_ok.elasticities, opt_cfg, built_scaled_ok)
    assert rep.is_feasible
    assert rep.objective_diff_eur < 1e-4


def test_basic_vs_coupled_sparse_structure_and_price_gaps(dev_fixture):
    """Verify Basic/Coupled constraint counts, CSC nnz integrity, and related-pair gap bounds."""
    _, est_cfg, opt_cfg, _, inputs = dev_fixture
    limits_L = calibrate_business_constraints(inputs.calibration, opt_cfg, "L")

    built_b = build_basic_milp(inputs, limits_L, "P1", opt_cfg, est_cfg.economic_bounds)
    built_c = build_coupled_milp(inputs, limits_L, "P1", opt_cfg, est_cfg.economic_bounds)

    # Dev: 18 products, 10 markets, 6 segments, 8 tiers, 6 related pairs
    assert built_b.n_vars == 18 * 10 * 8 == 1440
    assert built_b.n_constraints == 180 + 1 + 10 + 6 + 18 + 1 == 216
    assert built_c.n_constraints == 216 + 10 + 1 + 6 * 10 == 287
    assert "bev_floor" not in built_b.constraint_groups
    assert "fleet_co2" not in built_b.constraint_groups
    assert "price_gap" not in built_b.constraint_groups
    assert built_c.constraint_groups.count("price_gap") == 60
    assert built_b.nnz == built_b.A.nnz
    assert built_c.nnz == built_c.A.nnz

    # Verify c == -monetary_scale * obj_profit
    np.testing.assert_allclose(built_b.c, -opt_cfg.scaling.monetary_scale * built_b.coeffs.obj_profit.ravel())

    # Note: raw Dev S1 rep=0 Q4->Q1 seasonal trough + forecast overshoot makes Dev raw L genuinely infeasible
    res_raw_L = solve_milp(built_c, opt_cfg)
    assert res_raw_L.status == 2 and res_raw_L.status_label == "infeasible"

    # With sufficient feasible inventory/BEV bounds on the same 18x10 structure, verify Coupled solve & price gaps
    mu0_by_p = inputs.product_market_df.groupby("product_id")["mu0_hat_quarterly"].sum().to_numpy()
    limits_ok = CalibratedConstraints(
        regime="L",
        cal_start_week=limits_L.cal_start_week,
        cal_end_week=limits_L.cal_end_week,
        global_budget=limits_L.global_budget,
        market_budgets=limits_L.market_budgets,
        segment_budgets=limits_L.segment_budgets,
        product_inventory=np.maximum(limits_L.product_inventory, 1.50 * mu0_by_p),
        bev_share_floors=limits_L.bev_share_floors * 0.70,
        fleet_co2_cap=limits_L.fleet_co2_cap * 1.25,
        unit_margin_min_ratio=limits_L.unit_margin_min_ratio,
        portfolio_margin_floor=limits_L.portfolio_margin_floor,
    )
    built_c_ok = build_coupled_milp(inputs, limits_ok, "P1", opt_cfg, est_cfg.economic_bounds)
    res_c = solve_milp(built_c_ok, opt_cfg)
    assert res_c.is_proven_optimal
    rep_c = verify_decoded_allocation(res_c, inputs, limits_ok, built_c_ok.elasticities, opt_cfg, built_c_ok)
    assert rep_c.is_feasible

    # Check every related pair price gap on decoded effective prices
    dec = res_c.decisions_df.set_index(["product_id", "market_id"])["effective_price"]
    for _, prow in inputs.related_pairs_df.iterrows():
        i1, i2 = int(prow["base_product_id"]), int(prow["high_product_id"])
        for m in range(10):
            gap = float(dec.loc[(i2, m)] - dec.loc[(i1, m)])
            assert float(prow["delta_min"]) - 1e-7 <= gap <= float(prow["delta_max"]) + 1e-7


def test_zero_discount_not_assumed_feasible_while_discounted_solution_exists():
    """Construct an instance where d=0 violates BEV share and CO2 cap, yet non-zero BEV discounts are feasible."""
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    econ_bounds = EconomicBoundsConfig(min_elasticity=-10.0, max_elasticity=-0.05)

    # At d=0: ICE has mu0=70 (co2=150), BEV has mu0=30 (co2=0) -> s_BEV = 0.30, CO2 = 105.0.
    # Under M (bev_mult=1.02, co2_mult=0.96): s_BEV_floor=0.408, CO2_cap=86.4 -> zero discount is INFEASIBLE,
    # whereas discounting BEV (e.g. d=0.15) pushes BEV share ~0.431 >= 0.408 and CO2 ~85.4 <= 86.4!
    inputs = _make_toy_inputs(
        opt_cfg,
        p0=(30000.0, 42000.0),
        c0=(21000.0, 30000.0),
        co2=(150.0, 0.0),
        mu0=((70.0, 70.0), (30.0, 30.0)),
        eps_point=(-1.5, -3.5),
        eps_lo=(-1.7, -3.7),
        eps_hi=(-1.3, -3.3),
        cal_global_rev=15_000_000.0,
        cal_mkt_rev=(8_000_000.0, 8_000_000.0),
        cal_seg_rev=(8_000_000.0, 8_000_000.0),
        cal_prod_q=(200.0, 200.0),
        cal_bev_share=(0.40, 0.40),
        cal_fleet_co2=90.0,
        delta_min=0.0,
        delta_max=20000.0,
    )
    limits_M = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")
    built = build_coupled_milp(inputs, limits_M, "P1", opt_cfg, econ_bounds)
    res = solve_milp(built, opt_cfg)

    assert res.is_proven_optimal
    rep = verify_decoded_allocation(res, inputs, limits_M, built.elasticities, opt_cfg, built)
    assert rep.is_feasible
    assert rep.realized_min_market_bev_share >= limits_M.bev_share_floors[0] - 1e-7
    assert rep.realized_fleet_co2_g_km <= limits_M.fleet_co2_cap + 1e-7
    # BEV (product_id=1) MUST receive a strictly positive discount
    assert np.all(res.selected_tiers[1, :] > 0)


def test_p3_signed_endpoints_mixed_sign_inner_approximation_and_p1_p2_equivalence():
    """Verify signed endpoint inequalities, mixed-sign portfolio/BEV/CO2 terms, P3==P1 when degenerate, and P2=eps_U."""
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    econ_bounds = EconomicBoundsConfig(min_elasticity=-10.0, max_elasticity=-0.05)

    # Product 0: negative margin possible at high d (d=0.15: p_eff=25500 < c0=26000) & negative a_pm; Prod 1 positive
    inputs = _make_toy_inputs(
        opt_cfg,
        p0=(30000.0, 42000.0),
        c0=(26000.0, 31000.0),
        co2=(150.0, 0.0),
        eps_point=(-2.2, -1.8),
        eps_lo=(-3.0, -2.5),
        eps_hi=(-1.4, -1.1),
    )
    limits_M = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")

    el_p3 = extract_policy_elasticities(inputs, "P3", opt_cfg, econ_bounds)
    c_p3 = compute_discount_coefficient_grid(inputs, el_p3, limits_M, opt_cfg)

    # Strictly ordered demand interval for all d > 0
    assert np.all(c_p3.q_low[:, :, 1:] < c_p3.q_high[:, :, 1:])
    np.testing.assert_allclose(c_p3.q_low[:, :, 0], c_p3.q_high[:, :, 0])

    # Check signed mixed coefficients explicitly:
    # Prod 0 at d=0.15 (index 7): p_eff=25500, c0=26000 -> unit_margin=-500 < 0 -> obj_profit uses q_high!
    k_neg = 7  # d=0.15
    assert c_p3.unit_margin[0, 0, k_neg] < 0.0
    assert c_p3.obj_profit[0, 0, k_neg] == pytest.approx(c_p3.unit_margin[0, 0, k_neg] * c_p3.q_high[0, 0, k_neg])
    # Prod 1 at d=0.06 (index 3): unit_margin > 0 -> obj_profit uses q_low!
    assert c_p3.unit_margin[1, 0, 3] > 0.0
    assert c_p3.obj_profit[1, 0, 3] == pytest.approx(c_p3.unit_margin[1, 0, 3] * c_p3.q_low[1, 0, 3])
    # Fleet CO2: ICE (150 > cap) uses q_high, BEV (0 < cap) uses q_low
    assert c_p3.fleet_co2_lhs[0, 0, 3] == pytest.approx((150.0 - limits_M.fleet_co2_cap) * c_p3.q_high[0, 0, 3])
    assert c_p3.fleet_co2_lhs[1, 0, 3] == pytest.approx((0.0 - limits_M.fleet_co2_cap) * c_p3.q_low[1, 0, 3])
    # BEV mix floor: ICE (0 - floor < 0) uses q_high, BEV (1 - floor >= 0) uses q_low
    f0 = limits_M.bev_share_floors[0]
    assert c_p3.bev_mix_lhs[0, 0, 3] == pytest.approx((0.0 - f0) * c_p3.q_high[0, 0, 3])
    assert c_p3.bev_mix_lhs[1, 0, 3] == pytest.approx((1.0 - f0) * c_p3.q_low[1, 0, 3])

    # Degenerate P3 (ci_low == ci_high == point) must match P1 identically
    inputs_deg = _make_toy_inputs(
        opt_cfg,
        eps_point=(-2.2, -1.8),
        eps_lo=(-2.2, -1.8),
        eps_hi=(-2.2, -1.8),
    )
    b_p1 = build_coupled_milp(inputs_deg, limits_M, "P1", opt_cfg, econ_bounds)
    b_p3_deg = build_coupled_milp(inputs_deg, limits_M, "P3", opt_cfg, econ_bounds)
    np.testing.assert_allclose(b_p1.c, b_p3_deg.c)
    np.testing.assert_allclose(b_p1.A.toarray(), b_p3_deg.A.toarray())

    # P2 equals P1 evaluated with point = econ_ci_high
    b_p2 = build_coupled_milp(inputs, limits_M, "P2", opt_cfg, econ_bounds)
    inputs_at_hi = _make_toy_inputs(
        opt_cfg,
        p0=(30000.0, 42000.0),
        c0=(26000.0, 31000.0),
        co2=(150.0, 0.0),
        eps_point=(-1.4, -1.1),
        eps_lo=(-1.4, -1.1),
        eps_hi=(-1.4, -1.1),
    )
    b_p1_hi = build_coupled_milp(inputs_at_hi, limits_M, "P1", opt_cfg, econ_bounds)
    np.testing.assert_allclose(b_p2.c, b_p1_hi.c)
    np.testing.assert_allclose(b_p2.A.toarray(), b_p1_hi.A.toarray())


def test_undeployable_elasticity_raises_and_empty_econ_intersection_allowed():
    """Undeployable segments raise OptimisationInputError (never fall back to oracle); empty intersection singleton works."""
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    econ_bounds = EconomicBoundsConfig(min_elasticity=-10.0, max_elasticity=-0.05)

    bad_inputs = _make_toy_inputs(opt_cfg, is_deployable=(True, False))
    limits_L = calibrate_business_constraints(bad_inputs.calibration, opt_cfg, "L")
    with pytest.raises(OptimisationInputError, match="Undeployable"):
        build_basic_milp(bad_inputs, limits_L, "P1", opt_cfg, econ_bounds)

    # Empty intersection collapsed to admissible singleton [-0.05, -0.05] is deployable
    empty_int_inputs = _make_toy_inputs(
        opt_cfg,
        eps_point=(-0.05, -2.0),
        eps_lo=(-0.05, -2.3),
        eps_hi=(-0.05, -1.7),
    )
    el = extract_policy_elasticities(empty_int_inputs, "P3", opt_cfg, econ_bounds)
    assert el.robust_low_elasticity[0] == pytest.approx(-0.05)
    assert el.robust_high_elasticity[0] == pytest.approx(-0.05)
    built = build_coupled_milp(empty_int_inputs, limits_L, "P3", opt_cfg, econ_bounds)
    res = solve_milp(built, opt_cfg)
    assert res.is_proven_optimal


@pytest.mark.parametrize("formulation", ["Basic", "Coupled"])
@pytest.mark.parametrize("policy_mode", ["P1", "P2", "P3"])
def test_exhaustive_enumeration_matches_milp_and_verifier(formulation: str, policy_mode: str):
    """Compare solve_milp and verify_decoded_allocation against exhaustive 8^4=4096 enumeration."""
    opt_cfg = load_optimization_config(ROOT / "configs" / "optimization.yaml")
    econ_bounds = EconomicBoundsConfig(min_elasticity=-10.0, max_elasticity=-0.05)

    # Non-trivial binding constraints across budgets, inventory, BEV floor, CO2 cap, and price gap
    inputs = _make_toy_inputs(
        opt_cfg,
        p0=(30000.0, 42000.0),
        c0=(22000.0, 30000.0),
        co2=(135.0, 0.0),
        mu0=((42.0, 36.0), (22.0, 26.0)),
        eps_point=(-2.5, -2.1),
        eps_lo=(-2.9, -2.4),
        eps_hi=(-2.1, -1.8),
        cal_global_rev=4_000_000.0,
        cal_mkt_rev=(2_200_000.0, 2_200_000.0),
        cal_seg_rev=(2_200_000.0, 2_200_000.0),
        cal_prod_q=(95.0, 62.0),
        cal_bev_share=(0.36, 0.42),
        cal_fleet_co2=88.0,
        delta_min=6500.0,
        delta_max=11500.0,
    )
    limits_M = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")

    ex = _exhaustive_solve_toy(inputs, limits_M, formulation, policy_mode, opt_cfg, econ_bounds)
    assert 0 < ex["n_feasible"] < ex["n_total"], f"Expected tight non-trivial subset of feasible solutions, got {ex['n_feasible']}/{ex['n_total']}"

    built = build_milp(inputs, limits_M, formulation, policy_mode, opt_cfg, econ_bounds)
    res = solve_milp(built, opt_cfg)
    assert res.is_proven_optimal
    rep = verify_decoded_allocation(res, inputs, limits_M, built.elasticities, opt_cfg, built)
    assert rep.is_feasible
    assert rep.unscaled_recomputed_profit_eur == pytest.approx(ex["best_profit"], rel=1e-9, abs=1e-6)


def test_infeasible_timeout_and_tamper_detection(dev_fixture):
    """Verify infeasible status=2, timeout status=1 never marked optimal, and verifier catches constraint violations."""
    _, est_cfg, opt_cfg, _, inputs = dev_fixture
    limits_M = calibrate_business_constraints(inputs.calibration, opt_cfg, "M")

    # 1. Impossible BEV floor -> proven infeasible (status=2)
    impossible_limits = CalibratedConstraints(
        regime=limits_M.regime,
        cal_start_week=limits_M.cal_start_week,
        cal_end_week=limits_M.cal_end_week,
        global_budget=limits_M.global_budget,
        market_budgets=limits_M.market_budgets,
        segment_budgets=limits_M.segment_budgets,
        product_inventory=limits_M.product_inventory,
        bev_share_floors=np.full_like(limits_M.bev_share_floors, 0.9999),
        fleet_co2_cap=limits_M.fleet_co2_cap,
        unit_margin_min_ratio=limits_M.unit_margin_min_ratio,
        portfolio_margin_floor=limits_M.portfolio_margin_floor,
    )
    built_inf = build_coupled_milp(inputs, impossible_limits, "P1", opt_cfg, est_cfg.economic_bounds)
    res_inf = solve_milp(built_inf, opt_cfg)
    assert res_inf.status == 2
    assert res_inf.status_label == "infeasible"
    assert not res_inf.is_proven_optimal
    assert not res_inf.incumbent_available
    rep_inf = verify_decoded_allocation(res_inf, inputs, impossible_limits, built_inf.elasticities, opt_cfg, built_inf)
    assert not rep_inf.has_incumbent and not rep_inf.is_feasible

    # Construct feasible Dev 18x10 limits for testing timeout and tamper detection
    mu0_by_p = inputs.product_market_df.groupby("product_id")["mu0_hat_quarterly"].sum().to_numpy()
    limits_ok = CalibratedConstraints(
        regime="L",
        cal_start_week=limits_M.cal_start_week,
        cal_end_week=limits_M.cal_end_week,
        global_budget=limits_M.global_budget * 2.0,
        market_budgets=limits_M.market_budgets * 2.0,
        segment_budgets=limits_M.segment_budgets * 2.0,
        product_inventory=np.maximum(limits_M.product_inventory, 1.50 * mu0_by_p),
        bev_share_floors=limits_M.bev_share_floors * 0.70,
        fleet_co2_cap=limits_M.fleet_co2_cap * 1.25,
        unit_margin_min_ratio=limits_M.unit_margin_min_ratio,
        portfolio_margin_floor=limits_M.portfolio_margin_floor,
    )

    # 2. Timeout (tiny time_limit) never falsely claims proven_optimal
    built_ok = build_coupled_milp(inputs, limits_ok, "P3", opt_cfg, est_cfg.economic_bounds)
    res_to = solve_milp(built_ok, opt_cfg, time_limit=1e-7, presolve=False)
    assert res_to.status in (0, 1)
    if res_to.status == 1:
        assert not res_to.is_proven_optimal
        assert res_to.status_label in ("feasible_timeout_incumbent", "timeout_no_incumbent")

    # 3. Verifier catches tampered allocation violating unit margin and global budget
    res_ok = solve_milp(built_ok, opt_cfg)
    assert res_ok.is_proven_optimal
    bad_z = np.zeros_like(res_ok.z_raw).reshape(built_ok.n_products, built_ok.n_markets, built_ok.n_tiers)
    bad_z[:, :, -1] = 1.0  # force maximum 15% discount everywhere -> breaches unit margin & budgets
    tampered = SolveMILPResult(
        formulation=res_ok.formulation,
        policy_mode=res_ok.policy_mode,
        regime=res_ok.regime,
        status=res_ok.status,
        status_label=res_ok.status_label,
        solver_message=res_ok.solver_message,
        incumbent_available=True,
        is_proven_optimal=res_ok.is_proven_optimal,
        runtime_sec=res_ok.runtime_sec,
        scaled_obj=res_ok.scaled_obj,
        unscaled_profit_eur=res_ok.unscaled_profit_eur,
        dual_bound_scaled=res_ok.dual_bound_scaled,
        dual_bound_eur=res_ok.dual_bound_eur,
        mip_rel_gap=res_ok.mip_rel_gap,
        node_count=res_ok.node_count,
        n_vars=res_ok.n_vars,
        n_constraints=res_ok.n_constraints,
        nnz=res_ok.nnz,
        rss_mb=res_ok.rss_mb,
        peak_wset_mb=res_ok.peak_wset_mb,
        z_raw=bad_z.ravel(),
        selected_tiers=np.full_like(res_ok.selected_tiers, built_ok.n_tiers - 1),
        decisions_df=res_ok.decisions_df,
    )
    rep_bad = verify_decoded_allocation(tampered, inputs, limits_ok, built_ok.elasticities, opt_cfg, built_ok)
    assert not rep_bad.is_feasible
    assert "global_budget" in rep_bad.violated_constraints

    # Also verify explicit unit_margin_eligibility detection on a low-margin product forced to d=0.15
    lm_inputs = _make_toy_inputs(opt_cfg, p0=(30000.0, 42000.0), c0=(24600.0, 31000.0))
    lm_lim = calibrate_business_constraints(lm_inputs.calibration, opt_cfg, "L")
    lm_built = build_basic_milp(lm_inputs, lm_lim, "P1", opt_cfg, est_cfg.economic_bounds)
    lm_res = solve_milp(lm_built, opt_cfg)
    assert lm_res.is_proven_optimal
    bad_lm_z = np.zeros_like(lm_res.z_raw).reshape(2, 2, 8)
    bad_lm_z[:, :, -1] = 1.0
    tampered_lm = SolveMILPResult(
        formulation=lm_res.formulation, policy_mode=lm_res.policy_mode, regime=lm_res.regime,
        status=0, status_label="proven_optimal", solver_message="tampered",
        incumbent_available=True, is_proven_optimal=False, runtime_sec=0.0,
        scaled_obj=0.0, unscaled_profit_eur=0.0, dual_bound_scaled=0.0, dual_bound_eur=0.0,
        mip_rel_gap=0.0, node_count=0, n_vars=lm_built.n_vars, n_constraints=lm_built.n_constraints,
        nnz=lm_built.nnz, rss_mb=0.0, peak_wset_mb=0.0,
        z_raw=bad_lm_z.ravel(), selected_tiers=np.full((2, 2), 7), decisions_df=lm_res.decisions_df,
    )
    rep_lm = verify_decoded_allocation(tampered_lm, lm_inputs, lm_lim, lm_built.elasticities, opt_cfg, lm_built)
    assert not rep_lm.is_feasible
    assert "unit_margin_eligibility" in rep_lm.violated_constraints
