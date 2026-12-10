"""Deterministic market-grouped repeated cross-fitting splits for DoubleML and fallback."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class RepeatedGroupedSplits:
    """Validated observation- and cluster-level splits matching DoubleMLPLR.set_sample_splitting."""

    all_smpls: List[List[Tuple[np.ndarray, np.ndarray]]]
    all_smpls_cluster: List[List[Tuple[List[np.ndarray], List[np.ndarray]]]]
    n_folds: int
    n_rep: int
    n_obs: int
    n_clusters: int
    manifest_hash: str


def _canonical_partition_signature(
    cluster_folds: List[Tuple[List[np.ndarray], List[np.ndarray]]]
) -> Tuple[Tuple[int, ...], ...]:
    """Order-invariant representation of which clusters are held out in each fold."""
    held_out_sets = [tuple(sorted(int(c) for c in te_list[0])) for _, te_list in cluster_folds]
    return tuple(sorted(held_out_sets))


def generate_repeated_market_splits(
    clusters: np.ndarray,
    n_folds: int = 5,
    n_rep: int = 3,
    seed: int = 20261206,
) -> RepeatedGroupedSplits:
    """Generate deterministic, market-disjoint, distinct repeated K-fold splits."""
    cluster_arr = np.asarray(clusters, dtype=int)
    n_obs = len(cluster_arr)
    unique_clusters = np.sort(np.unique(cluster_arr))
    n_clusters = len(unique_clusters)

    if n_clusters < n_folds:
        raise ValueError(
            f"Cannot form n_folds={n_folds} market-grouped folds with only {n_clusters} clusters"
        )

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), n_folds, n_rep, n_clusters]))

    all_smpls: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    all_smpls_cluster: List[List[Tuple[List[np.ndarray], List[np.ndarray]]]] = []
    seen_signatures = set()

    for _ in range(n_rep):
        # Ensure repeated market partitions are genuinely distinct when mathematically possible
        attempts = 0
        while True:
            perm = rng.permutation(unique_clusters)
            fold_clusters = np.array_split(perm, n_folds)
            obs_folds: List[Tuple[np.ndarray, np.ndarray]] = []
            clu_folds: List[Tuple[List[np.ndarray], List[np.ndarray]]] = []

            for k in range(n_folds):
                te_c = np.sort(fold_clusters[k])
                tr_c = np.sort(np.setdiff1d(unique_clusters, te_c, assume_unique=True))
                te_mask = np.isin(cluster_arr, te_c)
                te_idx = np.flatnonzero(te_mask)
                tr_idx = np.flatnonzero(~te_mask)
                obs_folds.append((tr_idx, te_idx))
                clu_folds.append(([tr_c], [te_c]))

            sig = _canonical_partition_signature(clu_folds)
            attempts += 1
            if sig not in seen_signatures or attempts >= 100:
                seen_signatures.add(sig)
                all_smpls.append(obs_folds)
                all_smpls_cluster.append(clu_folds)
                break

    manifest_payload = [
        [
            {
                "fold": k,
                "train_clusters": [int(x) for x in clu_folds[k][0][0]],
                "test_clusters": [int(x) for x in clu_folds[k][1][0]],
                "n_train": int(len(obs_folds[k][0])),
                "n_test": int(len(obs_folds[k][1])),
            }
            for k in range(n_folds)
        ]
        for obs_folds, clu_folds in zip(all_smpls, all_smpls_cluster)
    ]
    manifest_hash = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return RepeatedGroupedSplits(
        all_smpls=all_smpls,
        all_smpls_cluster=all_smpls_cluster,
        n_folds=n_folds,
        n_rep=n_rep,
        n_obs=n_obs,
        n_clusters=n_clusters,
        manifest_hash=manifest_hash,
    )
