"""Deterministic correctness tests for Gate 1B (DGP, config, schemas, and boundaries)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy import integrate, stats

from causal_pricing.config import DGPConfig, load_dgp_config
from causal_pricing.dgp import (
    ACCESSIBLE_HISTORICAL_COLUMNS,
    FUTURE_PLANNING_COLUMNS,
    FuturePlanningFeatures,
    HistoricalAccessiblePanel,
    TRUTH_ONLY_COLUMNS,
    assert_no_truth_columns,
    build_catalog_and_markets,
    compute_conditional_treatment_moments,
    doubly_censored_normal_moments,
    simulate_replication,
)
from causal_pricing.dgp.simulator import _simulate_stationary_ar1
from causal_pricing.seeding import get_catalog_rng, get_replication_streams


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dev_cfg() -> DGPConfig:
    return load_dgp_config(REPO_ROOT / "configs" / "dgp_dev.yaml")


@pytest.fixture(scope="module")
def main_cfg() -> DGPConfig:
    return load_dgp_config(REPO_ROOT / "configs" / "dgp_main.yaml")


@pytest.fixture(scope="module")
def fallback_cfg() -> DGPConfig:
    return load_dgp_config(REPO_ROOT / "configs" / "dgp_fallback_mid.yaml")


def test_config_validation_rejects_invalid_inputs(dev_cfg: DGPConfig):
    bad_grid = dev_cfg.model_copy(update={"discount_grid": [0.02, 0.05]})
    with pytest.raises(ValidationError):
        DGPConfig.model_validate(bad_grid.model_dump())

    bad_split = dev_cfg.model_copy(
        update={"panel": dev_cfg.panel.model_copy(update={"t_val": 10})}
    )
    with pytest.raises(ValidationError):
        DGPConfig.model_validate(bad_split.model_dump())

    bad_prod = dev_cfg.model_copy(
        update={"panel": dev_cfg.panel.model_copy(update={"n_products": 19})}
    )
    with pytest.raises(ValidationError):
        DGPConfig.model_validate(bad_prod.model_dump())


def test_panel_dimensions_keys_and_boundaries(
    dev_cfg: DGPConfig, main_cfg: DGPConfig, fallback_cfg: DGPConfig
):
    assert main_cfg.panel.n_products == 36
    assert main_cfg.panel.n_markets == 20
    assert main_cfg.panel.t_hist == 208
    assert main_cfg.panel.t_plan == 13
    assert fallback_cfg.panel.n_products == 36
    assert fallback_cfg.panel.t_hist == 104

    bundle = simulate_replication(dev_cfg, "S1", 0)
    n_hist_expected = dev_cfg.panel.n_products * dev_cfg.panel.n_markets * dev_cfg.panel.t_hist
    n_fut_expected = dev_cfg.panel.n_products * dev_cfg.panel.n_markets * dev_cfg.panel.t_plan
    assert len(bundle.historical.df) == n_hist_expected
    assert len(bundle.future_planning.df) == n_fut_expected
    assert len(bundle.ground_truth.historical_truth) == n_hist_expected
    assert len(bundle.ground_truth.future_weekly_truth) == n_fut_expected

    assert not bundle.historical.df.duplicated(subset=["product_id", "market_id", "week"]).any()
    assert not bundle.future_planning.df.duplicated(subset=["product_id", "market_id", "week"]).any()

    assert bundle.historical.df["week"].min() == 1
    assert bundle.historical.df["week"].max() == dev_cfg.panel.t_hist
    assert bundle.historical.train_view["week"].max() == dev_cfg.panel.t_train
    assert bundle.historical.validation_view["week"].min() == dev_cfg.panel.t_train + 1
    assert bundle.future_planning.df["week"].min() == dev_cfg.panel.t_hist + 1
    assert bundle.future_planning.df["week"].max() == dev_cfg.panel.t_hist + dev_cfg.panel.t_plan


def test_reproducibility_and_independent_streams(dev_cfg: DGPConfig):
    b1 = simulate_replication(dev_cfg, "S3", 1)
    b2 = simulate_replication(dev_cfg, "S3", 1)
    pd.testing.assert_frame_equal(b1.historical.df, b2.historical.df)
    pd.testing.assert_frame_equal(b1.future_planning.df, b2.future_planning.df)
    pd.testing.assert_frame_equal(
        b1.ground_truth.future_quarterly_counterfactuals,
        b2.ground_truth.future_quarterly_counterfactuals,
    )

    b_other_rep = simulate_replication(dev_cfg, "S3", 2)
    assert not np.allclose(
        b1.historical.df["log_sales"].to_numpy(),
        b_other_rep.historical.df["log_sales"].to_numpy(),
    )

    # Stream independence: child RNG streams must produce uncorrelated draws
    s = get_replication_streams(dev_cfg.root_seed, "dev", "S1", 0)
    a = s.covariates.normal(size=5000)
    b = s.shocks.normal(size=5000)
    c = s.treatment_noise.normal(size=5000)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.06
    assert abs(np.corrcoef(a, c)[0, 1]) < 0.06
    assert abs(np.corrcoef(b, c)[0, 1]) < 0.06
    cat1 = get_catalog_rng(dev_cfg.root_seed, "main").random(10)
    cat2 = get_catalog_rng(dev_cfg.root_seed, "main").random(10)
    assert np.array_equal(cat1, cat2)


def test_catalog_pairs_prices_margins_and_powertrains(main_cfg: DGPConfig, dev_cfg: DGPConfig):
    cat_main = build_catalog_and_markets(main_cfg)
    cat_dev = build_catalog_and_markets(dev_cfg)

    assert len(cat_main.products) == 36
    assert len(cat_main.markets) == 20
    assert len(cat_main.related_pairs) == 18
    assert len(cat_dev.products) == 18
    assert len(cat_dev.markets) == 10
    assert len(cat_dev.related_pairs) == 6

    for cat in (cat_main, cat_dev):
        prods = cat.products
        assert np.allclose(
            prods["unit_cost"],
            prods["list_price"] * (1.0 - prods["baseline_margin_ratio"]),
            rtol=1e-12,
        )
        assert (prods.loc[prods["powertrain"] == "BEV", "co2_g_km"] == 0.0).all()
        assert (prods.loc[prods["powertrain"] == "PHEV", "co2_g_km"] >= 28.0).all()
        assert (prods.loc[prods["powertrain"] == "ICE", "co2_g_km"] >= 132.0).all()

        for _, pair in cat.related_pairs.iterrows():
            p_base = float(prods.loc[int(pair["base_product_id"]), "list_price"])
            p_high = float(prods.loc[int(pair["high_product_id"]), "list_price"])
            m_base = float(prods.loc[int(pair["base_product_id"]), "baseline_margin_ratio"])
            m_high = float(prods.loc[int(pair["high_product_id"]), "baseline_margin_ratio"])
            assert np.isclose(p_high, 1.14 * p_base)
            assert np.isclose(m_high, m_base + 0.015)
            assert pair["delta_min"] < pair["list_price_gap"] < pair["delta_max"]


def test_discount_bounds_elasticity_centering_and_clipping(dev_cfg: DGPConfig):
    bundle = simulate_replication(dev_cfg, "S3", 0)
    hist = bundle.historical.df
    truth = bundle.ground_truth.historical_truth

    d = hist["discount_rate"].to_numpy()
    tau = hist["log_discount_treat"].to_numpy()
    assert np.all((d >= 0.0) & (d <= 0.20))
    assert np.allclose(tau, np.log(1.0 - d), atol=1e-12)
    assert np.all((tau >= np.log(0.80) - 1e-12) & (tau <= 0.0))

    # Product heterogeneity centered within each segment; market heterogeneity centered globally
    seg_ids = bundle.catalog.products["segment_id"].to_numpy()
    delta_prod = bundle.ground_truth.product_heterogeneity
    for sid in np.unique(seg_ids):
        assert abs(delta_prod[seg_ids == sid].mean()) < 1e-12
    assert abs(bundle.ground_truth.market_heterogeneity.mean()) < 1e-12

    assert (truth["beta_imw"] <= dev_cfg.dgp_params.beta_max_clip + 1e-12).all()


def test_ar1_stationarity_and_demand_jensen_identity(dev_cfg: DGPConfig):
    rng = np.random.default_rng(2026)
    sim = _simulate_stationary_ar1(rng, (4000,), total_steps=50, burn_in=26, rho=0.88, marginal_std=1.0)
    assert abs(sim[:, 0].std() - 1.0) < 0.04
    assert abs(sim[:, -1].std() - 1.0) < 0.04
    corr_lag1 = np.corrcoef(sim[:, 10], sim[:, 11])[0, 1]
    assert abs(corr_lag1 - 0.88) < 0.02

    bundle = simulate_replication(dev_cfg, "S2", 0)
    hist = bundle.historical.df
    truth = bundle.ground_truth.historical_truth
    sigma_sq = dev_cfg.dgp_params.total_error_variance

    reconstructed_log_sales = (
        np.log(truth["true_mu0"].to_numpy())
        + truth["beta_imw"].to_numpy() * hist["log_discount_treat"].to_numpy()
        - 0.5 * sigma_sq
        + truth["epsilon_total"].to_numpy()
    )
    assert np.allclose(hist["log_sales"].to_numpy(), reconstructed_log_sales, atol=1e-12)
    assert np.allclose(hist["unit_sales"].to_numpy(), np.exp(hist["log_sales"].to_numpy()), rtol=1e-12)

    # Monte Carlo Jensen correction verification
    eps_mc = rng.normal(0.0, np.sqrt(sigma_sq), size=250_000)
    assert abs(np.exp(-0.5 * sigma_sq + eps_mc).mean() - 1.0) < 0.002

    # Exact weekly-summed future counterfactual demand identity
    cf = bundle.ground_truth.future_quarterly_counterfactuals
    fut_truth = bundle.ground_truth.future_weekly_truth
    sample_row = cf.loc[(cf["product_id"] == 0) & (cf["market_id"] == 0) & (cf["tier_k"] == 3)].iloc[0]
    w_rows = fut_truth.loc[(fut_truth["product_id"] == 0) & (fut_truth["market_id"] == 0)]
    manual_q = float((w_rows["true_mu0"] * ((1.0 - sample_row["discount_rate"]) ** w_rows["beta_imw"])).sum())
    assert np.isclose(sample_row["q_true_expected"], manual_q, rtol=1e-12)


def test_analytical_clipped_moments_against_numerical_integration():
    sigma = 0.030
    tau_min = float(np.log(0.80))
    for mu in [-0.21, -0.078, -0.015]:
        m1, m2, var = doubly_censored_normal_moments(np.array([mu]), sigma=sigma, tau_min=tau_min, tau_max=0.0)
        # Independent numerical integration over clipped normal
        def f1(z: float) -> float:
            t = float(np.clip(mu + sigma * z, tau_min, 0.0))
            return t * stats.norm.pdf(z)

        def f2(z: float) -> float:
            t = float(np.clip(mu + sigma * z, tau_min, 0.0))
            return (t**2) * stats.norm.pdf(z)

        q1, _ = integrate.quad(f1, -10.0, 10.0, epsabs=1e-11, epsrel=1e-11)
        q2, _ = integrate.quad(f2, -10.0, 10.0, epsabs=1e-11, epsrel=1e-11)
        assert abs(m1[0] - q1) < 1e-8
        assert abs(m2[0] - q2) < 1e-8
        assert abs(var[0] - (q2 - q1**2)) < 1e-8

    # S4 2D quadrature check against Monte Carlo / nested quad
    mu_lat = np.array([-0.085])
    psi_d = -0.04
    m0_gh, var_gh, cov_gh = compute_conditional_treatment_moments(mu_lat, sigma, tau_min, psi_d)

    def g_m1(u: float) -> float:
        m1_u, _, _ = doubly_censored_normal_moments(mu_lat[0] + psi_d * u, sigma, tau_min, 0.0)
        return float(m1_u) * stats.norm.pdf(u)

    def g_m2(u: float) -> float:
        _, m2_u, _ = doubly_censored_normal_moments(mu_lat[0] + psi_d * u, sigma, tau_min, 0.0)
        return float(m2_u) * stats.norm.pdf(u)

    def g_cov(u: float) -> float:
        m1_u, _, _ = doubly_censored_normal_moments(mu_lat[0] + psi_d * u, sigma, tau_min, 0.0)
        return u * float(m1_u) * stats.norm.pdf(u)

    ref_m1, _ = integrate.quad(g_m1, -8.0, 8.0, epsabs=1e-9, epsrel=1e-9)
    ref_m2, _ = integrate.quad(g_m2, -8.0, 8.0, epsabs=1e-9, epsrel=1e-9)
    ref_cov, _ = integrate.quad(g_cov, -8.0, 8.0, epsabs=1e-9, epsrel=1e-9)
    assert abs(m0_gh[0] - ref_m1) < 1e-6
    assert abs(var_gh[0] - (ref_m2 - ref_m1**2)) < 1e-6
    assert abs(cov_gh[0] - ref_cov) < 1e-6


def test_ground_truth_estimand_and_s4_ovb_sign(dev_cfg: DGPConfig):
    b_s1 = simulate_replication(dev_cfg, "S1", 0)
    est_s1 = b_s1.ground_truth.segment_estimands
    assert np.allclose(est_s1["ovb_gap_hist"], 0.0, atol=1e-12)
    assert np.allclose(est_s1["theta_plr_obs_hist"], est_s1["theta_plr_struct_hist"], atol=1e-12)

    b_s4 = simulate_replication(dev_cfg, "S4", 0)
    est_s4 = b_s4.ground_truth.segment_estimands
    # psi_y = +0.25, psi_d = -0.04 => negative confounding => downward bias in signed elasticity
    assert (est_s4["ovb_gap_hist"] < 0.0).all()
    assert (est_s4["theta_plr_obs_hist"] < est_s4["theta_plr_struct_hist"]).all()


def test_data_boundary_and_information_isolation(dev_cfg: DGPConfig):
    bundle = simulate_replication(dev_cfg, "S4", 0)

    # Accessible tables contain zero truth-only columns
    assert set(bundle.historical.df.columns) == set(ACCESSIBLE_HISTORICAL_COLUMNS)
    assert set(bundle.future_planning.df.columns) == set(FUTURE_PLANNING_COLUMNS)
    assert TRUTH_ONLY_COLUMNS.isdisjoint(bundle.historical.df.columns)
    assert TRUTH_ONLY_COLUMNS.isdisjoint(bundle.future_planning.df.columns)
    assert TRUTH_ONLY_COLUMNS.isdisjoint(bundle.catalog.products.columns)
    assert TRUTH_ONLY_COLUMNS.isdisjoint(bundle.catalog.markets.columns)

    # Future planning origin-frozen states equal w = t_hist values identically across all 13 future weeks
    t_hist = dev_cfg.panel.t_hist
    w_last = bundle.historical.df.loc[bundle.historical.df["week"] == t_hist].sort_values(
        ["product_id", "market_id"]
    )
    for h in range(1, dev_cfg.panel.t_plan + 1):
        fut_h = bundle.future_planning.df.loc[bundle.future_planning.df["horizon"] == h].sort_values(
            ["product_id", "market_id"]
        )
        assert np.array_equal(fut_h["x_macro_origin"].to_numpy(), w_last["x_macro"].to_numpy())
        assert np.array_equal(fut_h["x_inv_origin"].to_numpy(), w_last["x_inv"].to_numpy())

    # Boundary rejection checks
    leaked_hist = bundle.historical.df.copy()
    leaked_hist["beta_imw"] = -2.0
    with pytest.raises(ValueError, match="Truth-only"):
        assert_no_truth_columns(leaked_hist, "test")

    bad_fut = bundle.future_planning.df.copy()
    bad_fut["unit_sales"] = 10.0
    with pytest.raises(ValueError):
        FuturePlanningFeatures(df=bad_fut, forecast_origin_week=t_hist, t_plan=dev_cfg.panel.t_plan)

    bad_weeks = bundle.historical.df.copy()
    bad_weeks.loc[0, "week"] = t_hist + 1
    with pytest.raises(ValueError):
        HistoricalAccessiblePanel(df=bad_weeks, t_hist=t_hist, t_train=dev_cfg.panel.t_train)


def test_independent_reference_estimands_and_s4_decomposition(dev_cfg: DGPConfig):
    """Independently recompute APE, PLR, S4 pseudo-true limit, and OVB gap without simulator helpers."""
    tau_min = float(np.log(1.0 - dev_cfg.dgp_params.d_clip_max))
    sigma_tau = dev_cfg.dgp_params.sigma_tau
    sigma_delta = float(
        np.sqrt(dev_cfg.dgp_params.sigma_prod_het**2 + dev_cfg.dgp_params.sigma_mkt_het**2)
    )
    beta_clip = dev_cfg.dgp_params.beta_max_clip

    # Independent 2D/1D trapezoidal quadrature grid over standard normal [-7, 7]
    grid = np.linspace(-7.0, 7.0, 401)
    pdf_grid = stats.norm.pdf(grid)

    def indep_tobit_moments(mu_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = (tau_min - mu_arr) / sigma_tau
        b = (0.0 - mu_arr) / sigma_tau
        phi_a = stats.norm.cdf(a)
        phi_b = stats.norm.cdf(b)
        pdf_a = stats.norm.pdf(a)
        pdf_b = stats.norm.pdf(b)
        mid = phi_b - phi_a
        m1 = tau_min * phi_a + mu_arr * mid - sigma_tau * (pdf_b - pdf_a)
        m2 = (
            (tau_min**2) * phi_a
            + (mu_arr**2 + sigma_tau**2) * mid
            + sigma_tau * ((tau_min + mu_arr) * pdf_a - mu_arr * pdf_b)
        )
        return m1, m2

    for scen_id in ("S3", "S4"):
        bundle = simulate_replication(dev_cfg, scen_id, 0)
        scen = dev_cfg.scenarios[scen_id]
        hist = bundle.historical.df
        truth = bundle.ground_truth.historical_truth
        est_df = bundle.ground_truth.segment_estimands

        for seg in dev_cfg.segments:
            mask = (hist["segment_id"] == seg.segment_id).to_numpy()
            beta_s = truth["beta_imw"].to_numpy()[mask]
            m0_lat_s = truth["m0_lat"].to_numpy()[mask]
            x1_s = hist["x_macro"].to_numpy()[mask]
            w_ev_s = hist["prod_ev_score"].to_numpy()[mask]
            w_m3_s = hist["mkt_ev_ready"].to_numpy()[mask]
            delta_x_s = dev_cfg.dgp_params.dx_macro * x1_s + dev_cfg.dgp_params.dx_ev * (w_ev_s * w_m3_s)

            # Independent APE
            ref_ape = float(np.mean(beta_s))

            # Independent E[beta | X] via trapezoidal integration over delta ~ N(0, sigma_delta^2)
            beta_draws = np.minimum(
                beta_clip,
                (seg.mean_elasticity + delta_x_s)[:, None] + (sigma_delta * grid)[None, :],
            )
            beta_bar_x = np.trapezoid(beta_draws * pdf_grid[None, :], grid, axis=1)

            if abs(scen.psi_d) < 1e-15:
                m1_x, m2_x = indep_tobit_moments(m0_lat_s)
                var_x = m2_x - m1_x**2
                cov_u_x = np.zeros_like(var_x)
            else:
                mu_u = m0_lat_s[:, None] + scen.psi_d * grid[None, :]
                m1_u, m2_u = indep_tobit_moments(mu_u)
                m1_x = np.trapezoid(m1_u * pdf_grid[None, :], grid, axis=1)
                m2_x = np.trapezoid(m2_u * pdf_grid[None, :], grid, axis=1)
                var_x = m2_x - m1_x**2
                cov_u_x = np.trapezoid((m1_u * grid[None, :]) * pdf_grid[None, :], grid, axis=1)

            denom = float(np.mean(var_x))
            ref_plr_struct = float(np.mean(beta_bar_x * var_x) / denom)
            ref_ovb_gap = float(scen.psi_y * np.mean(cov_u_x) / denom)
            ref_plr_obs = ref_plr_struct + ref_ovb_gap

            row = est_df.loc[est_df["segment_id"] == seg.segment_id].iloc[0]
            assert abs(row["theta_ape_hist"] - ref_ape) < 1e-12
            assert abs(row["theta_plr_struct_hist"] - ref_plr_struct) < 1e-6
            assert abs(row["theta_plr_obs_hist"] - ref_plr_obs) < 1e-5
            assert abs(row["ovb_gap_hist"] - ref_ovb_gap) < 1e-5


def test_main_configuration_s4_smoke(main_cfg: DGPConfig):
    """Generate one Main S4 replication and verify full shapes, boundaries, and exact Q* sums."""
    bundle = simulate_replication(main_cfg, "S4", 0)
    hist = bundle.historical.df
    fut = bundle.future_planning.df
    cf = bundle.ground_truth.future_quarterly_counterfactuals
    fut_truth = bundle.ground_truth.future_weekly_truth

    assert len(hist) == 149_760
    assert len(fut) == 9_360
    assert len(cf) == 5_760

    assert not hist.duplicated(subset=["product_id", "market_id", "week"]).any()
    assert not fut.duplicated(subset=["product_id", "market_id", "week"]).any()
    assert not cf.duplicated(subset=["product_id", "market_id", "tier_k"]).any()

    assert hist["week"].min() == 1 and hist["week"].max() == 208
    assert bundle.historical.train_view["week"].max() == 182
    assert bundle.historical.validation_view["week"].min() == 183
    assert fut["week"].min() == 209 and fut["week"].max() == 221

    assert TRUTH_ONLY_COLUMNS.isdisjoint(hist.columns)
    assert TRUTH_ONLY_COLUMNS.isdisjoint(fut.columns)

    # Verify exact weekly-to-quarterly aggregation across all 5,760 counterfactual rows
    d_grid = np.asarray(main_cfg.discount_grid, dtype=float)
    mu_mat = (
        fut_truth.sort_values(["product_id", "market_id", "week"])["true_mu0"]
        .to_numpy()
        .reshape(36, 20, 13)
    )
    beta_mat = (
        fut_truth.sort_values(["product_id", "market_id", "week"])["beta_imw"]
        .to_numpy()
        .reshape(36, 20, 13)
    )
    recomputed_q = (mu_mat[:, :, :, None] * ((1.0 - d_grid)[None, None, None, :] ** beta_mat[:, :, :, None])).sum(
        axis=2
    )
    cf_sorted = cf.sort_values(["product_id", "market_id", "tier_k"])["q_true_expected"].to_numpy()
    assert np.allclose(cf_sorted, recomputed_q.ravel(), rtol=1e-11, atol=1e-11)

