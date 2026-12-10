"""Synthetic scalability instance construction and feasible-reference verification for Stage 6.

Preserves frozen Stage 5 business constraint multipliers (Regime M), discount ladder,
monetary/unit scaling, and economic segment parameters without invoking Stage 2/3/5B
causal estimation or forecasting pipelines, and strictly separates synthetic
scalability instances from Stage 5B benchmark datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from causal_pricing.config import (
    DGPConfig,
    EconomicBoundsConfig,
    OptimizationConfig,
    RegimeId,
    ScalabilityConfig,
    ScalabilityTierConfig,
)
from causal_pricing.dgp.boundaries import CatalogAndMarketInfo
from causal_pricing.forecasting.readiness import (
    AccessibleCalibrationInputs,
    OptimisationPolicyInputs,
)
from causal_pricing.optimisation.calibration import (
    CalibratedConstraints,
    calibrate_business_constraints,
)
from causal_pricing.optimisation.contracts import extract_policy_elasticities
from causal_pricing.optimisation.solver import SolveMILPResult
from causal_pricing.optimisation.verifier import (
    IndependentVerificationReport,
    verify_decoded_allocation,
)

_EV_SCORE = {"ICE": 0.0, "PHEV": 0.5, "BEV": 1.0}


@dataclass(frozen=True)
class ScalabilityInstancePackage:
    """Self-contained synthetic Stage 6 scalability instance with verified reference."""

    scale_tier: str
    instance_id: int
    instance_seed: int
    n_products: int
    n_markets: int
    n_segments: int
    n_tiers: int
    n_trim_pairs: int
    catalog: CatalogAndMarketInfo
    policy_inputs: OptimisationPolicyInputs
    limits: CalibratedConstraints
    ref_tiers: np.ndarray
    ref_basic_report: IndependentVerificationReport
    ref_coupled_report: IndependentVerificationReport


def derive_scalability_instance_seed(
    root_seed: int,
    seed_offset: int,
    tier_index: int,
    instance_id: int,
) -> int:
    """Derive deterministic integer seed for one (tier_index, instance_id) cell."""
    ss = np.random.SeedSequence([int(root_seed), int(seed_offset), int(tier_index), int(instance_id)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def build_scalable_catalog_and_markets(
    *,
    tier_cfg: ScalabilityTierConfig,
    dgp_ref_cfg: DGPConfig,
    rng: np.random.Generator,
) -> CatalogAndMarketInfo:
    """Build an economically valid catalog of N_p products (N_p/2 trim pairs) and N_m markets.

    Resolves the frozen protocol's Stage 0 ambiguity for non-multiple-of-6 product counts
    (100, 250, 500) by assigning the N_p/2 base/high trim pairs round-robin across S=6
    frozen segments and cycling each segment's frozen 3 powertrain pairs.
    """
    n_p = int(tier_cfg.n_products)
    n_m = int(tier_cfg.n_markets)
    n_s = int(dgp_ref_cfg.panel.n_segments)
    p = dgp_ref_cfg.dgp_params
    n_pairs_total = n_p // 2

    # Count pairs allocated to each segment round-robin: sums exactly to n_pairs_total
    pairs_per_seg: List[int] = [n_pairs_total // n_s + (1 if s < (n_pairs_total % n_s) else 0) for s in range(n_s)]

    product_rows: List[Dict] = []
    pair_rows: List[Dict] = []
    prod_counter = 0

    for seg_idx, seg in enumerate(dgp_ref_cfg.segments):
        n_pairs_seg = pairs_per_seg[seg_idx]
        n_prod_seg = 2 * n_pairs_seg

        base_prices = np.linspace(
            seg.price_min,
            seg.price_max / p.high_trim_price_mult,
            n_pairs_seg,
        )
        base_margins = np.linspace(
            seg.margin_min,
            seg.margin_max - p.high_trim_margin_add,
            n_pairs_seg,
        )

        seg_start_id = prod_counter
        for r in range(n_pairs_seg):
            # Cycle frozen 3 pairs per segment so BEV share and base/high ordering stay valid
            pt_idx = r % (len(seg.powertrains) // 2)
            pt_base = seg.powertrains[2 * pt_idx]
            pt_high = seg.powertrains[2 * pt_idx + 1]

            p_base = float(base_prices[r])
            m_base = float(base_margins[r])
            p_high = float(p_base * p.high_trim_price_mult)
            m_high = float(m_base + p.high_trim_margin_add)

            for offset, (lp, mr, pt) in enumerate(((p_base, m_base, pt_base), (p_high, m_high, pt_high))):
                product_rows.append(
                    {
                        "product_id": prod_counter,
                        "segment_id": int(seg.segment_id),
                        "segment_name": seg.name,
                        "list_price": lp,
                        "unit_cost": lp * (1.0 - mr),
                        "baseline_margin_ratio": mr,
                        "powertrain": pt,
                        "prod_ev_score": _EV_SCORE[pt],
                        "co2_g_km": 0.0,
                    }
                )
                prod_counter += 1

            base_id = seg_start_id + 2 * r
            high_id = seg_start_id + 2 * r + 1
            list_gap = float(p_high - p_base)
            pair_rows.append(
                {
                    "pair_id": len(pair_rows),
                    "segment_id": int(seg.segment_id),
                    "base_product_id": base_id,
                    "high_product_id": high_id,
                    "list_price_gap": list_gap,
                    "delta_min": p.price_gap_min_mult * list_gap,
                    "delta_max": p.price_gap_max_mult * list_gap,
                }
            )

        assert prod_counter - seg_start_id == n_prod_seg

    products_df = pd.DataFrame(product_rows)
    phev_mask = products_df["powertrain"] == "PHEV"
    ice_mask = products_df["powertrain"] == "ICE"
    n_phev = int(phev_mask.sum())
    n_ice = int(ice_mask.sum())
    if n_phev == 1:
        products_df.loc[phev_mask, "co2_g_km"] = 0.5 * (p.phev_co2_min + p.phev_co2_max)
    elif n_phev > 1:
        products_df.loc[phev_mask, "co2_g_km"] = np.linspace(p.phev_co2_min, p.phev_co2_max, n_phev)
    if n_ice == 1:
        products_df.loc[ice_mask, "co2_g_km"] = 0.5 * (p.ice_co2_min + p.ice_co2_max)
    elif n_ice > 1:
        products_df.loc[ice_mask, "co2_g_km"] = np.linspace(p.ice_co2_min, p.ice_co2_max, n_ice)

    ln_p = np.log(products_df["list_price"].to_numpy())
    products_df["prod_log_price"] = (ln_p - ln_p.mean()) / ln_p.std(ddof=0)
    co2_vals = products_df["co2_g_km"].to_numpy()
    products_df["prod_co2_std"] = (co2_vals - co2_vals.mean()) / max(1e-12, co2_vals.std(ddof=0))

    gdp_raw = rng.uniform(p.mkt_gdp_min, p.mkt_gdp_max, size=n_m)
    mkt_gdp = (gdp_raw - gdp_raw.mean()) / max(1e-12, gdp_raw.std(ddof=0))
    size_raw = np.clip(
        np.exp(rng.normal(0.0, p.mkt_size_lognorm_sigma, size=n_m)),
        p.mkt_size_clip_min,
        p.mkt_size_clip_max,
    )
    a_m = size_raw / size_raw.mean()
    mkt_log_size = np.log(a_m)
    mkt_ev_ready = np.clip(rng.normal(0.0, 1.0, size=n_m), -p.mkt_idx_clip, p.mkt_idx_clip)
    mkt_tax = np.clip(rng.normal(0.0, 1.0, size=n_m), -p.mkt_idx_clip, p.mkt_idx_clip)

    markets_df = pd.DataFrame(
        {
            "market_id": np.arange(n_m, dtype=int),
            "mkt_gdp_raw": gdp_raw,
            "mkt_size_factor": a_m,
            "mkt_gdp": mkt_gdp,
            "mkt_log_size": mkt_log_size,
            "mkt_ev_ready": mkt_ev_ready,
            "mkt_tax": mkt_tax,
        }
    )

    pairs_df = pd.DataFrame(pair_rows)
    assert len(products_df) == n_p
    assert len(pairs_df) == n_pairs_total

    return CatalogAndMarketInfo(
        products=products_df,
        markets=markets_df,
        related_pairs=pairs_df,
        discount_grid=tuple(dgp_ref_cfg.discount_grid),
    )


def _verify_reference_allocation(
    *,
    inputs: OptimisationPolicyInputs,
    limits: CalibratedConstraints,
    opt_cfg: OptimizationConfig,
    econ_bounds: EconomicBoundsConfig,
    ref_tiers: np.ndarray,
    formulation: str,
) -> IndependentVerificationReport:
    """Wrap a known discrete reference allocation into SolveMILPResult and verify independently."""
    pm = inputs.product_market_df.sort_values(["product_id", "market_id"]).reset_index(drop=True)
    n_p = int(pm["product_id"].nunique())
    n_m = int(pm["market_id"].nunique())
    n_k = len(inputs.discount_grid)

    z_3d = np.zeros((n_p, n_m, n_k), dtype=float)
    pi_grid = np.arange(n_p)[:, None]
    mi_grid = np.arange(n_m)[None, :]
    z_3d[pi_grid, mi_grid, ref_tiers] = 1.0
    z_raw = z_3d.ravel()

    elasticities = extract_policy_elasticities(inputs, "P1", opt_cfg, econ_bounds)
    p0 = pm["list_price"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    c0 = pm["unit_cost"].to_numpy(dtype=float).reshape(n_p, n_m)[:, 0]
    seg_ids = pm["segment_id"].to_numpy(dtype=int).reshape(n_p, n_m)[:, 0]
    mu0 = pm["mu0_hat_quarterly"].to_numpy(dtype=float).reshape(n_p, n_m)
    d_grid = np.asarray(inputs.discount_grid, dtype=float)
    d_sel = d_grid[ref_tiers]
    p_sel = p0[:, None] * (1.0 - d_sel)
    m_sel = p_sel - c0[:, None]
    eps_act = elasticities.active_point_elasticity[seg_ids - 1][:, None]
    q_act = mu0 * np.power(1.0 - d_sel, eps_act)
    ref_profit = float(np.sum(m_sel * q_act))

    fake_res = SolveMILPResult(
        formulation=formulation,
        policy_mode="P1",
        regime=limits.regime,
        status=0,
        status_label="reference_allocation",
        solver_message="known_feasible_reference",
        incumbent_available=True,
        is_proven_optimal=False,
        runtime_sec=0.0,
        scaled_obj=-ref_profit * float(opt_cfg.scaling.monetary_scale),
        unscaled_profit_eur=ref_profit,
        dual_bound_scaled=float("nan"),
        dual_bound_eur=float("nan"),
        mip_rel_gap=float("nan"),
        node_count=None,
        n_vars=n_p * n_m * n_k,
        n_constraints=0,
        nnz=0,
        rss_mb=0.0,
        peak_wset_mb=0.0,
        z_raw=z_raw,
        selected_tiers=ref_tiers,
        decisions_df=pd.DataFrame(),
    )
    return verify_decoded_allocation(fake_res, inputs, limits, elasticities, opt_cfg)


def build_scalability_instance(
    *,
    tier_cfg: ScalabilityTierConfig,
    tier_index: int,
    instance_id: int,
    scal_cfg: ScalabilityConfig,
    dgp_ref_cfg: DGPConfig,
    opt_cfg: OptimizationConfig,
    econ_bounds: EconomicBoundsConfig,
) -> ScalabilityInstancePackage:
    """Construct one deterministic, feasible synthetic scalability instance and verify reference."""
    inst_seed = derive_scalability_instance_seed(
        root_seed=scal_cfg.root_seed,
        seed_offset=scal_cfg.seed_offset,
        tier_index=tier_index,
        instance_id=instance_id,
    )
    rng = np.random.default_rng(inst_seed)

    catalog = build_scalable_catalog_and_markets(
        tier_cfg=tier_cfg,
        dgp_ref_cfg=dgp_ref_cfg,
        rng=rng,
    )

    n_p = int(tier_cfg.n_products)
    n_m = int(tier_cfg.n_markets)
    n_s = int(dgp_ref_cfg.panel.n_segments)
    p = dgp_ref_cfg.dgp_params

    # Synthetic quarterly baseline demand matching Fallback-Mid/Main log-linear scale
    u_prod = rng.normal(0.0, p.sigma_prod_het, size=n_p)[:, None]
    u_mkt = rng.normal(0.0, p.sigma_mkt_het, size=n_m)[None, :]
    mkt_size = catalog.markets.sort_values("market_id")["mkt_log_size"].to_numpy(dtype=float)[None, :]
    cell_noise = rng.normal(0.0, 0.08, size=(n_p, n_m))
    t_plan = int(dgp_ref_cfg.panel.t_plan)
    mu0_q = t_plan * np.exp(p.alpha_0 + u_prod + u_mkt + mkt_size + cell_noise)

    # Synthetic segment elasticity estimates & economic intervals centered around frozen beta_s
    df_t = max(2, n_m - 1)
    t_crit = float(student_t.ppf(0.975, df=df_t))
    seg_rows = []
    for seg in dgp_ref_cfg.segments:
        theta_hat = float(
            np.clip(
                seg.mean_elasticity + rng.normal(0.0, 0.12),
                econ_bounds.min_elasticity + 0.10,
                econ_bounds.max_elasticity - 0.10,
            )
        )
        se_cr = float(rng.uniform(0.08, 0.16))
        ci_lo = theta_hat - t_crit * se_cr
        ci_hi = theta_hat + t_crit * se_cr
        econ_lo = max(float(econ_bounds.min_elasticity), ci_lo)
        econ_hi = min(float(econ_bounds.max_elasticity), ci_hi)
        if econ_lo > econ_hi:
            econ_lo = econ_hi = theta_hat
        seg_rows.append(
            {
                "segment_id": int(seg.segment_id),
                "segment_name": seg.name,
                "estimator": "Synthetic_Scalability",
                "status": "ok",
                "is_deployable": True,
                "theta_hat": theta_hat,
                "se_cr": se_cr,
                "ci_stat_low": ci_lo,
                "ci_stat_high": ci_hi,
                "econ_point": theta_hat,
                "econ_ci_low": econ_lo,
                "econ_ci_high": econ_hi,
                "empty_econ_intersection": False,
                "sign_violation": False,
                "bound_violation": False,
                "n_obs": 0,
                "n_clusters": n_m,
            }
        )
    seg_df = pd.DataFrame(seg_rows)

    # Synthetic calibration quarter Q^obs,cal (performance-independent, fixed formula):
    # Evaluates baseline demand under a mild non-BEV historical discount (4% ICE/PHEV, 0% BEV)
    # so frozen Regime M constraints (1.15x inv, 1.02x BEV floor, 0.96x CO2 cap) stay
    # strictly feasible at a nontrivial reference allocation without altering Stage 5B limits.
    prods = catalog.products.sort_values("product_id").copy()
    prods["contribution_margin_d0"] = prods["list_price"] - prods["unit_cost"]
    seg_theta_map = dict(zip(seg_df["segment_id"].astype(int), seg_df["econ_point"].astype(float)))
    theta_by_prod = prods["segment_id"].map(seg_theta_map).to_numpy(dtype=float)[:, None]
    d_cal_by_prod = np.where(prods["powertrain"].to_numpy() == "BEV", 0.00, 0.04)[:, None]
    q_cal_2d = mu0_q * np.power(1.0 - d_cal_by_prod, theta_by_prod)

    mkts = catalog.markets.sort_values("market_id")[["market_id"]].copy()
    prods["_k"] = 1
    mkts["_k"] = 1
    pm_df = prods.merge(mkts, on="_k").drop(columns=["_k"]).sort_values(["product_id", "market_id"]).reset_index(drop=True)
    pm_df["mu0_hat_quarterly"] = mu0_q.ravel()
    pm_df["q_obs_cal_im"] = q_cal_2d.ravel()
    pm_df["r_obs_cal_im"] = pm_df["list_price"] * pm_df["q_obs_cal_im"]

    prod_cal = (
        pm_df.groupby(["product_id", "segment_id", "powertrain", "co2_g_km"], as_index=False)
        .agg(q_obs_cal_i=("q_obs_cal_im", "sum"), r_obs_cal_i=("r_obs_cal_im", "sum"))
    )
    mkt_cal = (
        pm_df.assign(q_bev_cal_im=np.where(pm_df["powertrain"] == "BEV", pm_df["q_obs_cal_im"], 0.0))
        .groupby("market_id", as_index=False)
        .agg(
            q_obs_cal_m=("q_obs_cal_im", "sum"),
            r_obs_cal_m=("r_obs_cal_im", "sum"),
            q_bev_obs_cal_m=("q_bev_cal_im", "sum"),
        )
    )
    mkt_cal["s_bev_obs_cal_m"] = mkt_cal["q_bev_obs_cal_m"] / np.maximum(1e-12, mkt_cal["q_obs_cal_m"])
    seg_cal = pm_df.groupby("segment_id", as_index=False).agg(
        q_obs_cal_s=("q_obs_cal_im", "sum"), r_obs_cal_s=("r_obs_cal_im", "sum")
    )
    global_rev_cal = float(pm_df["r_obs_cal_im"].sum())
    fleet_co2_cal = float((pm_df["co2_g_km"] * pm_df["q_obs_cal_im"]).sum() / max(1e-12, pm_df["q_obs_cal_im"].sum()))

    cal = AccessibleCalibrationInputs(
        cal_start_week=1,
        cal_end_week=t_plan,
        product_market_cal=pm_df[["product_id", "market_id", "segment_id", "q_obs_cal_im", "r_obs_cal_im"]],
        product_cal=prod_cal,
        market_cal=mkt_cal,
        segment_cal=seg_cal,
        global_revenue_cal=global_rev_cal,
        fleet_co2_obs_cal=fleet_co2_cal,
    )

    # Discount options vectorised construction (fast even at N_p=500)
    d_grid = np.asarray(catalog.discount_grid, dtype=float)
    n_k = len(d_grid)
    p0_arr = prods["list_price"].to_numpy(dtype=float)
    c0_arr = prods["unit_cost"].to_numpy(dtype=float)
    sid_arr = prods["segment_id"].to_numpy(dtype=int)
    pid_arr = prods["product_id"].to_numpy(dtype=int)

    eff_p_2d = p0_arr[:, None] * (1.0 - d_grid[None, :])
    marg_2d = eff_p_2d - c0_arr[:, None]
    elig_2d = marg_2d >= (float(opt_cfg.unit_margin_min_ratio) * p0_arr[:, None] - 1e-12)
    d_opts_df = pd.DataFrame(
        {
            "product_id": np.repeat(pid_arr, n_k),
            "segment_id": np.repeat(sid_arr, n_k),
            "tier_k": np.tile(np.arange(n_k, dtype=int), n_p),
            "discount_rate": np.tile(d_grid, n_p),
            "effective_price": eff_p_2d.ravel(),
            "unit_margin": marg_2d.ravel(),
            "margin_eligible_8pct": elig_2d.ravel(),
        }
    )

    policy_inputs = OptimisationPolicyInputs(
        config_tier=tier_cfg.scale_tier,
        scenario_id="S1",  # structural schema field; labeled synthetic_scalability in estimator_source
        replication_id=instance_id,
        track_name="synthetic_scalability",
        estimator_source="Synthetic_Scalability",
        t_hist=t_plan,
        t_plan=t_plan,
        plan_start=1,
        plan_end=t_plan,
        discount_grid=tuple(catalog.discount_grid),
        product_market_df=pm_df[
            [
                "product_id",
                "market_id",
                "segment_id",
                "segment_name",
                "list_price",
                "unit_cost",
                "baseline_margin_ratio",
                "contribution_margin_d0",
                "powertrain",
                "co2_g_km",
                "prod_ev_score",
                "mu0_hat_quarterly",
                "q_obs_cal_im",
                "r_obs_cal_im",
            ]
        ],
        segment_elasticity_df=seg_df,
        related_pairs_df=catalog.related_pairs.sort_values("pair_id").reset_index(drop=True),
        discount_options_df=d_opts_df,
        calibration=cal,
    )

    regime: RegimeId = scal_cfg.regime
    limits = calibrate_business_constraints(cal, opt_cfg, regime)

    # Known feasible reference allocation: d=0.02 (tier_k=1) on BEV items, d=0.00 (tier_k=0) on ICE/PHEV
    tier_2pct = list(catalog.discount_grid).index(0.02)
    is_bev = (prods["powertrain"].to_numpy() == "BEV")
    ref_tiers = np.where(is_bev[:, None], tier_2pct, 0) * np.ones((n_p, n_m), dtype=int)

    ref_basic = _verify_reference_allocation(
        inputs=policy_inputs, limits=limits, opt_cfg=opt_cfg, econ_bounds=econ_bounds,
        ref_tiers=ref_tiers, formulation="Basic",
    )
    ref_coupled = _verify_reference_allocation(
        inputs=policy_inputs, limits=limits, opt_cfg=opt_cfg, econ_bounds=econ_bounds,
        ref_tiers=ref_tiers, formulation="Coupled",
    )

    return ScalabilityInstancePackage(
        scale_tier=tier_cfg.scale_tier,
        instance_id=instance_id,
        instance_seed=inst_seed,
        n_products=n_p,
        n_markets=n_m,
        n_segments=n_s,
        n_tiers=n_k,
        n_trim_pairs=int(len(catalog.related_pairs)),
        catalog=catalog,
        policy_inputs=policy_inputs,
        limits=limits,
        ref_tiers=ref_tiers,
        ref_basic_report=ref_basic,
        ref_coupled_report=ref_coupled,
    )
