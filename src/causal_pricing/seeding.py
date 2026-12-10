"""Deterministic independent random stream registry built on numpy.random.SeedSequence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from causal_pricing.config import ConfigTier, ScenarioId


_TIER_CODE: Dict[ConfigTier, int] = {"dev": 0, "main": 1, "fallback_mid": 2}
_SCENARIO_CODE: Dict[ScenarioId, int] = {"S1": 1, "S2": 2, "S3": 3, "S4": 4}


@dataclass(frozen=True)
class ReplicationStreams:
    """Disjoint random number generators for one scenario-replication."""

    heterogeneity: np.random.Generator
    covariates: np.random.Generator
    shocks: np.random.Generator
    treatment_noise: np.random.Generator
    unobserved_u: np.random.Generator


def get_catalog_rng(root_seed: int, config_tier: ConfigTier) -> np.random.Generator:
    """Return the deterministic catalog RNG stream for a given config tier."""
    ss = np.random.SeedSequence([int(root_seed), 100, _TIER_CODE[config_tier]])
    return np.random.default_rng(ss)


def get_replication_streams(
    root_seed: int,
    config_tier: ConfigTier,
    scenario_id: ScenarioId,
    replication_id: int,
) -> ReplicationStreams:
    """Return five independent child RNG streams for a specific replication."""
    if replication_id < 0:
        raise ValueError("replication_id must be non-negative")
    ss = np.random.SeedSequence(
        [
            int(root_seed),
            200,
            _TIER_CODE[config_tier],
            _SCENARIO_CODE[scenario_id],
            int(replication_id),
        ]
    )
    children = ss.spawn(5)
    return ReplicationStreams(
        heterogeneity=np.random.default_rng(children[0]),
        covariates=np.random.default_rng(children[1]),
        shocks=np.random.default_rng(children[2]),
        treatment_noise=np.random.default_rng(children[3]),
        unobserved_u=np.random.default_rng(children[4]),
    )
