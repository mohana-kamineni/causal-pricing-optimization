"""Deterministic synthetic product catalog, market attributes, and trim-pair builder."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from causal_pricing.config import DGPConfig
from causal_pricing.dgp.boundaries import CatalogAndMarketInfo
from causal_pricing.seeding import get_catalog_rng


_EV_SCORE = {"ICE": 0.0, "PHEV": 0.5, "BEV": 1.0}


def build_catalog_and_markets(cfg: DGPConfig) -> CatalogAndMarketInfo:
    """Construct the fixed product catalog, market attributes, and trim pairs for a tier."""
    rng = get_catalog_rng(cfg.root_seed, cfg.config_tier)
    p = cfg.dgp_params
    per_seg = cfg.panel.n_products // cfg.panel.n_segments

    product_rows: List[Dict] = []
    pair_rows: List[Dict] = []
    prod_counter = 0

    for seg in cfg.segments:
        n_pairs_seg = per_seg // 2
        if per_seg % 2 == 0:
            # Main / Fallback-Mid: 6 products = 3 pairs (0,1), (2,3), (4,5)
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
            seg_prices = np.empty(per_seg, dtype=float)
            seg_margins = np.empty(per_seg, dtype=float)
            for r in range(n_pairs_seg):
                seg_prices[2 * r] = base_prices[r]
                seg_prices[2 * r + 1] = base_prices[r] * p.high_trim_price_mult
                seg_margins[2 * r] = base_margins[r]
                seg_margins[2 * r + 1] = base_margins[r] + p.high_trim_margin_add
        else:
            # Dev: 3 products = pair (0,1) + standalone (2)
            base_p = seg.price_min
            base_m = seg.margin_min
            seg_prices = np.array(
                [base_p, base_p * p.high_trim_price_mult, seg.price_max],
                dtype=float,
            )
            seg_margins = np.array(
                [base_m, base_m + p.high_trim_margin_add, seg.margin_max],
                dtype=float,
            )

        seg_start_id = prod_counter
        for j in range(per_seg):
            list_price = float(seg_prices[j])
            margin_ratio = float(seg_margins[j])
            unit_cost = list_price * (1.0 - margin_ratio)
            pt = seg.powertrains[j]
            product_rows.append(
                {
                    "product_id": prod_counter,
                    "segment_id": seg.segment_id,
                    "segment_name": seg.name,
                    "list_price": list_price,
                    "unit_cost": unit_cost,
                    "baseline_margin_ratio": margin_ratio,
                    "powertrain": pt,
                    "prod_ev_score": _EV_SCORE[pt],
                    "co2_g_km": 0.0,  # filled below across catalog powertrains
                }
            )
            prod_counter += 1

        for r in range(n_pairs_seg):
            base_id = seg_start_id + 2 * r
            high_id = seg_start_id + 2 * r + 1
            list_gap = float(seg_prices[2 * r + 1] - seg_prices[2 * r])
            pair_rows.append(
                {
                    "pair_id": len(pair_rows),
                    "segment_id": seg.segment_id,
                    "base_product_id": base_id,
                    "high_product_id": high_id,
                    "list_price_gap": list_gap,
                    "delta_min": p.price_gap_min_mult * list_gap,
                    "delta_max": p.price_gap_max_mult * list_gap,
                }
            )

    products_df = pd.DataFrame(product_rows)

    # Deterministic synthetic CO2 ratings by powertrain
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

    # Standardized accessible product features across the catalog
    ln_p = np.log(products_df["list_price"].to_numpy())
    products_df["prod_log_price"] = (ln_p - ln_p.mean()) / ln_p.std(ddof=0)
    co2_vals = products_df["co2_g_km"].to_numpy()
    products_df["prod_co2_std"] = (co2_vals - co2_vals.mean()) / co2_vals.std(ddof=0)

    # Markets (deterministic draw from catalog RNG)
    n_m = cfg.panel.n_markets
    gdp_raw = rng.uniform(p.mkt_gdp_min, p.mkt_gdp_max, size=n_m)
    mkt_gdp = (gdp_raw - gdp_raw.mean()) / gdp_raw.std(ddof=0)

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

    return CatalogAndMarketInfo(
        products=products_df,
        markets=markets_df,
        related_pairs=pairs_df,
        discount_grid=tuple(cfg.discount_grid),
    )
