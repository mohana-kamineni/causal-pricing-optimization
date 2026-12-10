"""Weekly panel DGP, analytical doubly-censored treatment moments, and ground-truth estimands."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtr

from causal_pricing.config import DGPConfig, ScenarioId
from causal_pricing.dgp.boundaries import (
    ACCESSIBLE_HISTORICAL_COLUMNS,
    CatalogAndMarketInfo,
    EvaluationGroundTruth,
    FUTURE_PLANNING_COLUMNS,
    FuturePlanningFeatures,
    GeneratedDatasetBundle,
    HistoricalAccessiblePanel,
)
from causal_pricing.dgp.catalog import build_catalog_and_markets
from causal_pricing.seeding import get_replication_streams


_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
_GH_POINTS, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(41)
_GH_Z = _GH_POINTS * np.sqrt(2.0)
_GH_W = _GH_WEIGHTS / np.sqrt(np.pi)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * np.square(x))


def doubly_censored_normal_moments(
    mu: np.ndarray,
    sigma: float,
    tau_min: float,
    tau_max: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact E[tau|mu], E[tau^2|mu], and Var(tau|mu) for clip(N(mu, sigma^2), tau_min, tau_max)."""
    mu_arr = np.asarray(mu, dtype=float)
    a = (tau_min - mu_arr) / sigma
    b = (tau_max - mu_arr) / sigma

    phi_a = ndtr(a)
    phi_b = ndtr(b)
    pdf_a = _norm_pdf(a)
    pdf_b = _norm_pdf(b)

    mid_prob = phi_b - phi_a
    mean_tau = (
        tau_min * phi_a
        + mu_arr * mid_prob
        - sigma * (pdf_b - pdf_a)
        + tau_max * (1.0 - phi_b)
    )
    second_moment = (
        (tau_min**2) * phi_a
        + (np.square(mu_arr) + sigma**2) * mid_prob
        + sigma * ((tau_min + mu_arr) * pdf_a - (tau_max + mu_arr) * pdf_b)
        + (tau_max**2) * (1.0 - phi_b)
    )
    var_tau = np.maximum(0.0, second_moment - np.square(mean_tau))
    return mean_tau, second_moment, var_tau


def compute_conditional_treatment_moments(
    m0_lat: np.ndarray,
    sigma_tau: float,
    tau_min: float,
    psi_d: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (m0_obs(X), var_tau_cond(X), cov_u_tau_cond(X)) analytically or via 41-pt GH quadrature."""
    if abs(psi_d) < 1e-15:
        m0_obs, _, var_tau = doubly_censored_normal_moments(
            m0_lat, sigma=sigma_tau, tau_min=tau_min, tau_max=0.0
        )
        cov_u_tau = np.zeros_like(m0_obs)
        return m0_obs, var_tau, cov_u_tau

    # S4: integrate U ~ N(0, 1) using 41-point Gauss-Hermite quadrature
    # Shape: (n_obs, 41)
    flat_lat = m0_lat.ravel()
    mu_grid = flat_lat[:, None] + psi_d * _GH_Z[None, :]
    m1_grid, m2_grid, _ = doubly_censored_normal_moments(
        mu_grid, sigma=sigma_tau, tau_min=tau_min, tau_max=0.0
    )
    m0_obs = (m1_grid @ _GH_W).reshape(m0_lat.shape)
    m2_obs = (m2_grid @ _GH_W).reshape(m0_lat.shape)
    var_tau = np.maximum(0.0, m2_obs - np.square(m0_obs))
    cov_u_tau = ((m1_grid * _GH_Z[None, :]) @ _GH_W).reshape(m0_lat.shape)
    return m0_obs, var_tau, cov_u_tau


def _simulate_stationary_ar1(
    rng: np.random.Generator,
    shape_prefix: Tuple[int, ...],
    total_steps: int,
    burn_in: int,
    rho: float,
    marginal_std: float = 1.0,
) -> np.ndarray:
    """Simulate stationary AR(1) series z_t = rho * z_{t-1} + eta_t with burn-in."""
    innov_std = marginal_std * np.sqrt(1.0 - rho**2)
    z = rng.normal(0.0, marginal_std, size=shape_prefix)
    for _ in range(burn_in):
        z = rho * z + rng.normal(0.0, innov_std, size=shape_prefix)
    out = np.empty((*shape_prefix, total_steps), dtype=float)
    for step in range(total_steps):
        z = rho * z + rng.normal(0.0, innov_std, size=shape_prefix)
        out[..., step] = z
    return out


def _expected_clipped_beta_given_x(
    beta_mean_s: np.ndarray,
    delta_x: np.ndarray,
    sigma_delta: float,
    beta_max_clip: float,
) -> np.ndarray:
    """Compute E[min(beta_max_clip, beta_bar_s + delta + delta_x) | X] via 41-pt GH quadrature."""
    base = (beta_mean_s + delta_x).ravel()
    draws = np.minimum(beta_max_clip, base[:, None] + sigma_delta * _GH_Z[None, :])
    return (draws @ _GH_W).reshape(delta_x.shape)


def simulate_replication(
    cfg: DGPConfig,
    scenario_id: ScenarioId,
    replication_id: int,
    catalog: CatalogAndMarketInfo | None = None,
) -> GeneratedDatasetBundle:
    """Generate one deterministic scenario-replication bundle with strict data/truth boundaries."""
    if catalog is None:
        catalog = build_catalog_and_markets(cfg)

    p = cfg.dgp_params
    scen = cfg.scenarios[scenario_id]
    n_p = cfg.panel.n_products
    n_m = cfg.panel.n_markets
    t_hist = cfg.panel.t_hist
    t_train = cfg.panel.t_train
    t_plan = cfg.panel.t_plan
    t_total = t_hist + t_plan

    streams = get_replication_streams(cfg.root_seed, cfg.config_tier, scenario_id, replication_id)

    prod_df = catalog.products
    mkt_df = catalog.markets
    seg_ids = prod_df["segment_id"].to_numpy()
    seg_beta_map = {s.segment_id: s.mean_elasticity for s in cfg.segments}
    beta_bar_i = np.array([seg_beta_map[sid] for sid in seg_ids], dtype=float)

    # 1. Fixed within-segment elasticity heterogeneity (exact centering before clipping)
    delta_prod_raw = streams.heterogeneity.normal(0.0, p.sigma_prod_het, size=n_p)
    delta_prod = np.empty(n_p, dtype=float)
    for sid in np.unique(seg_ids):
        mask = seg_ids == sid
        delta_prod[mask] = delta_prod_raw[mask] - delta_prod_raw[mask].mean()

    delta_mkt_raw = streams.heterogeneity.normal(0.0, p.sigma_mkt_het, size=n_m)
    delta_mkt = delta_mkt_raw - delta_mkt_raw.mean()

    # 2. Covariates over t_total weeks (1 .. t_hist + t_plan)
    weeks = np.arange(1, t_total + 1, dtype=int)
    x_macro_mw = _simulate_stationary_ar1(
        streams.covariates, (n_m,), t_total, p.ar_burn_in, p.rho_macro, 1.0
    )  # (n_m, t_total)
    x_comp_imw = _simulate_stationary_ar1(
        streams.covariates, (n_p, n_m), t_total, p.ar_burn_in, p.rho_comp, 1.0
    )
    x_inv_imw = _simulate_stationary_ar1(
        streams.covariates, (n_p, n_m), t_total, p.ar_burn_in, p.rho_inv, 1.0
    )

    phi_phase = np.floor(np.arange(n_p) * t_hist / n_p).astype(int)
    x_age_iw = ((weeks[None, :] - 1 + phi_phase[:, None]) % t_hist) / float(t_hist - 1)

    sin_annual = np.sin(2.0 * np.pi * weeks / 52.0)
    cos_annual = np.cos(2.0 * np.pi * weeks / 52.0)
    sin_semi = np.sin(4.0 * np.pi * weeks / 52.0)
    cos_semi = np.cos(4.0 * np.pi * weeks / 52.0)
    week_scaled = weeks / float(t_hist)

    # Broadcast shapes to (n_p, n_m, t_total)
    w_m1 = mkt_df["mkt_gdp"].to_numpy()[None, :, None]
    w_m2 = mkt_df["mkt_log_size"].to_numpy()[None, :, None]
    w_m3 = mkt_df["mkt_ev_ready"].to_numpy()[None, :, None]
    w_m4 = mkt_df["mkt_tax"].to_numpy()[None, :, None]

    w_i1 = prod_df["prod_log_price"].to_numpy()[:, None, None]
    w_i2 = prod_df["prod_ev_score"].to_numpy()[:, None, None]

    x1 = np.broadcast_to(x_macro_mw[None, :, :], (n_p, n_m, t_total))
    x2 = x_comp_imw
    x3 = x_inv_imw
    x4 = np.broadcast_to(x_age_iw[:, None, :], (n_p, n_m, t_total))
    x5 = sin_annual[None, None, :]
    x6 = cos_annual[None, None, :]

    # 3. Structural heterogeneity & final beta_imw clip
    delta_x = p.dx_macro * x1 + p.dx_ev * (w_i2 * w_m3)
    beta_unc = (
        beta_bar_i[:, None, None]
        + delta_prod[:, None, None]
        + delta_mkt[None, :, None]
        + delta_x
    )
    beta_imw = np.minimum(p.beta_max_clip, beta_unc)

    # 4. Unobserved shock U (S4 only) and clustered noise epsilon = u + nu + xi
    if abs(scen.psi_y) > 0.0 or abs(scen.psi_d) > 0.0:
        u_unobs = streams.unobserved_u.normal(0.0, 1.0, size=(n_p, n_m, t_total))
    else:
        u_unobs = np.zeros((n_p, n_m, t_total), dtype=float)

    eps_u = streams.shocks.normal(0.0, p.sigma_u_shock, size=(n_p, n_m))[:, :, None]
    eps_u_full = np.broadcast_to(eps_u, (n_p, n_m, t_total))
    eps_nu_mw = _simulate_stationary_ar1(
        streams.shocks, (n_m,), t_total, p.ar_burn_in, p.rho_nu_shock, p.sigma_nu_shock
    )
    eps_nu_full = np.broadcast_to(eps_nu_mw[None, :, :], (n_p, n_m, t_total))
    eps_xi = streams.shocks.normal(0.0, p.sigma_xi_shock, size=(n_p, n_m, t_total))
    eps_total = eps_u_full + eps_nu_full + eps_xi

    # 5. Outcome baseline & treatment assignment
    phi_alpha = (
        0.75 * w_m2
        + 0.20 * w_m1
        - 0.25 * w_i1
        + 0.15 * (w_i2 * w_m3)
        + 0.08 * w_m4
    )
    gamma_w = (0.0005 * (weeks - 104.0) + 0.08 * sin_annual - 0.05 * cos_annual)[None, None, :]

    g_y_lin = (
        0.28 * x1
        - 0.18 * x2
        + 0.08 * x3
        + 0.12 * (w_i2 * w_m3)
        + 0.10 * x5
        - 0.06 * x6
    )
    if scen.nonlinear_outcome:
        g_y = (
            g_y_lin
            + 0.26 * np.sin(2.0 * x1)
            - 0.30 * np.tanh(1.5 * (x3 - 0.4))
            + 0.22 * np.square(x4 - 0.5)
            - 0.24 * (x1 * x2)
            + 0.18 * (x3 > 0.75).astype(float) * w_i2
        )
    else:
        g_y = g_y_lin

    ln_mu0 = p.alpha_0 + phi_alpha + gamma_w + g_y + scen.psi_y * u_unobs
    true_mu0 = np.exp(ln_mu0)

    if scen.confounding_mode == "randomized":
        m0_lat = np.full((n_p, n_m, t_total), p.tau_0, dtype=float)
    elif scen.confounding_mode == "weak_linear":
        m0_lat = p.tau_0 + 0.010 * x1 - 0.014 * x3 + 0.008 * x2
    else:  # strong_nonlinear
        m0_lat = (
            p.tau_0
            + 0.022 * np.tanh(1.8 * x3)
            - 0.018 * np.sin(2.0 * x1)
            - 0.016 * (x1 * x2)
            - 0.014 * (x3 > 0.75).astype(float)
        )

    eta_tau = streams.treatment_noise.normal(0.0, p.sigma_tau, size=(n_p, n_m, t_total))
    latent_tau = m0_lat + scen.psi_d * u_unobs + eta_tau
    tau_min = float(np.log(1.0 - p.d_clip_max))
    discount_rate = np.clip(1.0 - np.exp(latent_tau), p.d_clip_min, p.d_clip_max)
    log_discount_treat = np.log(1.0 - discount_rate)

    sigma_eps_sq = p.total_error_variance
    expected_demand_obs = true_mu0 * np.exp(beta_imw * log_discount_treat)
    log_sales = ln_mu0 + beta_imw * log_discount_treat - 0.5 * sigma_eps_sq + eps_total
    unit_sales = np.exp(log_sales)

    # 6. Analytical / quadrature clipped conditional moments on historical weeks (1..t_hist)
    m0_obs_hist, var_tau_hist, cov_u_tau_hist = compute_conditional_treatment_moments(
        m0_lat[:, :, :t_hist],
        sigma_tau=p.sigma_tau,
        tau_min=tau_min,
        psi_d=scen.psi_d,
    )

    sigma_delta = float(np.sqrt(p.sigma_prod_het**2 + p.sigma_mkt_het**2))
    beta_bar_grid = np.broadcast_to(beta_bar_i[:, None, None], (n_p, n_m, t_hist))
    beta_cond_x_hist = _expected_clipped_beta_given_x(
        beta_bar_grid,
        delta_x[:, :, :t_hist],
        sigma_delta=sigma_delta,
        beta_max_clip=p.beta_max_clip,
    )

    # 7. Ground-truth segment estimands
    est_rows: List[Dict] = []
    for seg in cfg.segments:
        s_idx = seg_ids == seg.segment_id
        beta_seg_hist = beta_imw[s_idx, :, :t_hist]
        beta_x_seg_hist = beta_cond_x_hist[s_idx, :, :]
        var_seg_hist = var_tau_hist[s_idx, :, :]
        cov_seg_hist = cov_u_tau_hist[s_idx, :, :]

        theta_ape_hist = float(beta_seg_hist.mean())
        theta_ape_train = float(beta_imw[s_idx, :, :t_train].mean())

        denom_hist = float(var_seg_hist.mean())
        theta_plr_hist = float((beta_x_seg_hist * var_seg_hist).mean() / denom_hist)
        theta_plr_obs_hist = float(
            ((beta_x_seg_hist * var_seg_hist) + scen.psi_y * cov_seg_hist).mean() / denom_hist
        )

        var_seg_train = var_seg_hist[:, :, :t_train]
        cov_seg_train = cov_seg_hist[:, :, :t_train]
        beta_x_seg_train = beta_x_seg_hist[:, :, :t_train]
        denom_train = float(var_seg_train.mean())
        theta_plr_train = float((beta_x_seg_train * var_seg_train).mean() / denom_train)
        theta_plr_obs_train = float(
            ((beta_x_seg_train * var_seg_train) + scen.psi_y * cov_seg_train).mean() / denom_train
        )

        est_rows.append(
            {
                "segment_id": seg.segment_id,
                "segment_name": seg.name,
                "theta_nominal_bar": seg.mean_elasticity,
                "theta_ape_hist": theta_ape_hist,
                "theta_ape_train": theta_ape_train,
                "theta_plr_struct_hist": theta_plr_hist,
                "theta_plr_obs_hist": theta_plr_obs_hist,
                "theta_plr_struct_train": theta_plr_train,
                "theta_plr_obs_train": theta_plr_obs_train,
                "ovb_gap_hist": theta_plr_obs_hist - theta_plr_hist,
                "overlap_gap_hist": theta_plr_hist - theta_ape_hist,
                "mean_var_tau_cond_hist": denom_hist,
            }
        )
    segment_estimands_df = pd.DataFrame(est_rows)

    # 8. Build flattened DataFrames strictly separated by boundary
    # Index grid order: (product_id, market_id, week)
    p_grid, m_grid, w_hist_grid = np.meshgrid(
        np.arange(n_p), np.arange(n_m), weeks[:t_hist], indexing="ij"
    )
    p_flat_h = p_grid.ravel()
    m_flat_h = m_grid.ravel()
    w_flat_h = w_hist_grid.ravel()

    hist_dict = {
        "product_id": p_flat_h,
        "market_id": m_flat_h,
        "segment_id": prod_df["segment_id"].to_numpy()[p_flat_h],
        "week": w_flat_h,
        "list_price": prod_df["list_price"].to_numpy()[p_flat_h],
        "unit_cost": prod_df["unit_cost"].to_numpy()[p_flat_h],
        "baseline_margin_ratio": prod_df["baseline_margin_ratio"].to_numpy()[p_flat_h],
        "co2_g_km": prod_df["co2_g_km"].to_numpy()[p_flat_h],
        "powertrain": prod_df["powertrain"].to_numpy()[p_flat_h],
        "mkt_gdp": mkt_df["mkt_gdp"].to_numpy()[m_flat_h],
        "mkt_log_size": mkt_df["mkt_log_size"].to_numpy()[m_flat_h],
        "mkt_ev_ready": mkt_df["mkt_ev_ready"].to_numpy()[m_flat_h],
        "mkt_tax": mkt_df["mkt_tax"].to_numpy()[m_flat_h],
        "prod_log_price": prod_df["prod_log_price"].to_numpy()[p_flat_h],
        "prod_ev_score": prod_df["prod_ev_score"].to_numpy()[p_flat_h],
        "prod_co2_std": prod_df["prod_co2_std"].to_numpy()[p_flat_h],
        "x_macro": x1[:, :, :t_hist].ravel(),
        "x_comp": x2[:, :, :t_hist].ravel(),
        "x_inv": x3[:, :, :t_hist].ravel(),
        "x_age": x4[:, :, :t_hist].ravel(),
        "sin_annual": np.broadcast_to(sin_annual[:t_hist][None, None, :], (n_p, n_m, t_hist)).ravel(),
        "cos_annual": np.broadcast_to(cos_annual[:t_hist][None, None, :], (n_p, n_m, t_hist)).ravel(),
        "sin_semi": np.broadcast_to(sin_semi[:t_hist][None, None, :], (n_p, n_m, t_hist)).ravel(),
        "cos_semi": np.broadcast_to(cos_semi[:t_hist][None, None, :], (n_p, n_m, t_hist)).ravel(),
        "week_scaled": np.broadcast_to(week_scaled[:t_hist][None, None, :], (n_p, n_m, t_hist)).ravel(),
        "discount_rate": discount_rate[:, :, :t_hist].ravel(),
        "log_discount_treat": log_discount_treat[:, :, :t_hist].ravel(),
        "unit_sales": unit_sales[:, :, :t_hist].ravel(),
        "log_sales": log_sales[:, :, :t_hist].ravel(),
    }
    hist_df = pd.DataFrame(hist_dict, columns=list(ACCESSIBLE_HISTORICAL_COLUMNS))

    hist_truth_df = pd.DataFrame(
        {
            "product_id": p_flat_h,
            "market_id": m_flat_h,
            "segment_id": prod_df["segment_id"].to_numpy()[p_flat_h],
            "week": w_flat_h,
            "true_mu0": true_mu0[:, :, :t_hist].ravel(),
            "beta_imw": beta_imw[:, :, :t_hist].ravel(),
            "latent_tau": latent_tau[:, :, :t_hist].ravel(),
            "u_unobserved": u_unobs[:, :, :t_hist].ravel(),
            "eps_u": eps_u_full[:, :, :t_hist].ravel(),
            "eps_nu": eps_nu_full[:, :, :t_hist].ravel(),
            "eps_xi": eps_xi[:, :, :t_hist].ravel(),
            "epsilon_total": eps_total[:, :, :t_hist].ravel(),
            "m0_lat": m0_lat[:, :, :t_hist].ravel(),
            "m0_obs": m0_obs_hist.ravel(),
            "var_tau_cond": var_tau_hist.ravel(),
            "cov_u_tau_cond": cov_u_tau_hist.ravel(),
            "expected_demand_obs": expected_demand_obs[:, :, :t_hist].ravel(),
        }
    )

    # Future planning horizon Q* = t_hist + 1 .. t_hist + t_plan
    p_grid_f, m_grid_f, w_fut_grid = np.meshgrid(
        np.arange(n_p), np.arange(n_m), weeks[t_hist:], indexing="ij"
    )
    p_flat_f = p_grid_f.ravel()
    m_flat_f = m_grid_f.ravel()
    w_flat_f = w_fut_grid.ravel()
    origin_idx = t_hist - 1

    x_macro_origin = np.broadcast_to(x1[:, :, origin_idx : origin_idx + 1], (n_p, n_m, t_plan)).ravel()
    x_inv_origin = np.broadcast_to(x3[:, :, origin_idx : origin_idx + 1], (n_p, n_m, t_plan)).ravel()

    fut_dict = {
        "product_id": p_flat_f,
        "market_id": m_flat_f,
        "segment_id": prod_df["segment_id"].to_numpy()[p_flat_f],
        "week": w_flat_f,
        "horizon": w_flat_f - t_hist,
        "list_price": prod_df["list_price"].to_numpy()[p_flat_f],
        "unit_cost": prod_df["unit_cost"].to_numpy()[p_flat_f],
        "baseline_margin_ratio": prod_df["baseline_margin_ratio"].to_numpy()[p_flat_f],
        "co2_g_km": prod_df["co2_g_km"].to_numpy()[p_flat_f],
        "powertrain": prod_df["powertrain"].to_numpy()[p_flat_f],
        "mkt_gdp": mkt_df["mkt_gdp"].to_numpy()[m_flat_f],
        "mkt_log_size": mkt_df["mkt_log_size"].to_numpy()[m_flat_f],
        "mkt_ev_ready": mkt_df["mkt_ev_ready"].to_numpy()[m_flat_f],
        "mkt_tax": mkt_df["mkt_tax"].to_numpy()[m_flat_f],
        "prod_log_price": prod_df["prod_log_price"].to_numpy()[p_flat_f],
        "prod_ev_score": prod_df["prod_ev_score"].to_numpy()[p_flat_f],
        "prod_co2_std": prod_df["prod_co2_std"].to_numpy()[p_flat_f],
        "x_macro_origin": x_macro_origin,
        "x_inv_origin": x_inv_origin,
        "x_age": x4[:, :, t_hist:].ravel(),
        "sin_annual": np.broadcast_to(sin_annual[t_hist:][None, None, :], (n_p, n_m, t_plan)).ravel(),
        "cos_annual": np.broadcast_to(cos_annual[t_hist:][None, None, :], (n_p, n_m, t_plan)).ravel(),
        "sin_semi": np.broadcast_to(sin_semi[t_hist:][None, None, :], (n_p, n_m, t_plan)).ravel(),
        "cos_semi": np.broadcast_to(cos_semi[t_hist:][None, None, :], (n_p, n_m, t_plan)).ravel(),
        "week_scaled": np.broadcast_to(week_scaled[t_hist:][None, None, :], (n_p, n_m, t_plan)).ravel(),
    }
    fut_df = pd.DataFrame(fut_dict, columns=list(FUTURE_PLANNING_COLUMNS))

    fut_truth_df = pd.DataFrame(
        {
            "product_id": p_flat_f,
            "market_id": m_flat_f,
            "segment_id": prod_df["segment_id"].to_numpy()[p_flat_f],
            "week": w_flat_f,
            "true_mu0": true_mu0[:, :, t_hist:].ravel(),
            "beta_imw": beta_imw[:, :, t_hist:].ravel(),
            "u_unobserved": u_unobs[:, :, t_hist:].ravel(),
            "eps_u": eps_u_full[:, :, t_hist:].ravel(),
            "eps_nu": eps_nu_full[:, :, t_hist:].ravel(),
            "eps_xi": eps_xi[:, :, t_hist:].ravel(),
            "epsilon_total": eps_total[:, :, t_hist:].ravel(),
        }
    )

    # 9. Exact heterogeneous weekly-summed future counterfactual demand over Q*
    mu0_q = true_mu0[:, :, t_hist:]  # (n_p, n_m, t_plan)
    beta_q = beta_imw[:, :, t_hist:]
    real_factor_q = np.exp(-0.5 * sigma_eps_sq + eps_total[:, :, t_hist:])

    d_arr = np.asarray(cfg.discount_grid, dtype=float)
    n_k = len(d_arr)
    # Shape: (n_p, n_m, n_k)
    one_minus_d = (1.0 - d_arr)[None, None, None, :]
    q_weekly_expected = mu0_q[:, :, :, None] * np.power(one_minus_d, beta_q[:, :, :, None])
    q_true_expected = q_weekly_expected.sum(axis=2)
    q_realized_stoch = (q_weekly_expected * real_factor_q[:, :, :, None]).sum(axis=2)

    p0_i = prod_df["list_price"].to_numpy()[:, None, None]
    c_i = prod_df["unit_cost"].to_numpy()[:, None, None]
    e_i = prod_df["co2_g_km"].to_numpy()[:, None, None]

    eff_price = np.broadcast_to(p0_i * (1.0 - d_arr)[None, None, :], (n_p, n_m, n_k))
    unit_margin = np.broadcast_to(eff_price - c_i, (n_p, n_m, n_k))
    profit_expected = unit_margin * q_true_expected
    spend_expected = (d_arr[None, None, :] * p0_i) * q_true_expected
    emissions_expected = e_i * q_true_expected

    pk, mk, kk = np.meshgrid(np.arange(n_p), np.arange(n_m), np.arange(n_k), indexing="ij")
    pk_f, mk_f, kk_f = pk.ravel(), mk.ravel(), kk.ravel()
    cf_df = pd.DataFrame(
        {
            "product_id": pk_f,
            "market_id": mk_f,
            "segment_id": prod_df["segment_id"].to_numpy()[pk_f],
            "tier_k": kk_f,
            "discount_rate": d_arr[kk_f],
            "effective_price": eff_price.ravel(),
            "unit_margin": unit_margin.ravel(),
            "q_true_expected": q_true_expected.ravel(),
            "q_realized_stochastic": q_realized_stoch.ravel(),
            "true_profit_expected": profit_expected.ravel(),
            "true_discount_spend_expected": spend_expected.ravel(),
            "true_emissions_mass_expected": emissions_expected.ravel(),
        }
    )

    return GeneratedDatasetBundle(
        config_tier=cfg.config_tier,
        scenario_id=scenario_id,
        replication_id=replication_id,
        catalog=catalog,
        historical=HistoricalAccessiblePanel(df=hist_df, t_hist=t_hist, t_train=t_train),
        future_planning=FuturePlanningFeatures(df=fut_df, forecast_origin_week=t_hist, t_plan=t_plan),
        ground_truth=EvaluationGroundTruth(
            historical_truth=hist_truth_df,
            future_weekly_truth=fut_truth_df,
            future_quarterly_counterfactuals=cf_df,
            segment_estimands=segment_estimands_df,
            product_heterogeneity=delta_prod,
            market_heterogeneity=delta_mkt,
        ),
    )
