"""Fold-fitted multicollinearity control for handcrafted predictors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class FeatureSelectionResult:
    kept_indices: np.ndarray
    removed_rows: tuple[dict, ...]
    correlation_clusters: tuple[dict, ...]
    vif_rows: tuple[dict, ...]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _deterministic_sample(x: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if len(x) <= max_rows:
        return x
    rng = np.random.default_rng(seed)
    return x[np.sort(rng.choice(len(x), max_rows, replace=False))]


def _vif_values(x: np.ndarray) -> np.ndarray:
    if x.shape[1] == 1:
        return np.ones(1)
    std = np.std(x, axis=0)
    z = (x - np.mean(x, axis=0)) / np.where(std > 0, std, 1.0)
    corr = np.corrcoef(z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    inverse = np.linalg.pinv(corr, hermitian=True)
    return np.maximum(np.diag(inverse), 1.0)


def fit_multicollinearity_filter(
    x: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    correlation_threshold: float = 0.95,
    vif_threshold: float = 10.0,
    near_zero_std: float = 1e-10,
    max_rows: int = 10_000,
    seed: int = 0,
) -> FeatureSelectionResult:
    """Learn a feature mask using training rows only.

    Correlation clusters use absolute Spearman rho. The representative is the
    first feature in the frozen dictionary among tied complete/nonconstant
    features. Iterative VIF then removes the highest-VIF remaining predictor,
    with dictionary order as the deterministic tie-break.
    """

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(feature_names):
        raise ValueError("Feature matrix and feature-name dimensions differ")
    sampled = _deterministic_sample(x, max_rows, seed)
    removed: list[dict] = []

    finite = np.isfinite(sampled).all(axis=0)
    std = np.nanstd(sampled, axis=0)
    active = []
    for index, name in enumerate(feature_names):
        if not finite[index]:
            removed.append({"feature_index": index, "feature": name,
                            "stage": "nonfinite", "value": np.nan})
        elif std[index] <= near_zero_std:
            removed.append({"feature_index": index, "feature": name,
                            "stage": "near_zero_variance", "value": float(std[index])})
        else:
            active.append(index)

    clusters: list[dict] = []
    if len(active) > 1:
        with np.errstate(invalid="ignore"):
            corr = stats.spearmanr(sampled[:, active], axis=0).statistic
        corr = np.atleast_2d(np.nan_to_num(corr, nan=0.0))
        union = _UnionFind(len(active))
        for left in range(len(active)):
            for right in range(left + 1, len(active)):
                if abs(corr[left, right]) >= correlation_threshold:
                    union.union(left, right)
        grouped: dict[int, list[int]] = {}
        for local, global_index in enumerate(active):
            grouped.setdefault(union.find(local), []).append(global_index)
        retained = []
        for cluster_id, members in enumerate(sorted(grouped.values(), key=lambda m: min(m))):
            representative = min(members)
            retained.append(representative)
            if len(members) > 1:
                clusters.append({
                    "cluster_id": cluster_id,
                    "representative_index": representative,
                    "representative": feature_names[representative],
                    "members": "|".join(feature_names[index] for index in members),
                    "size": len(members),
                })
                for index in members:
                    if index != representative:
                        removed.append({
                            "feature_index": index,
                            "feature": feature_names[index],
                            "stage": "spearman_cluster",
                            "value": correlation_threshold,
                            "representative": feature_names[representative],
                        })
        active = sorted(retained)

    vif_rows: list[dict] = []
    while len(active) > 1:
        vifs = _vif_values(sampled[:, active])
        max_vif = float(np.max(vifs))
        for index, vif in zip(active, vifs):
            vif_rows.append({"iteration": len(vif_rows), "feature_index": index,
                             "feature": feature_names[index], "vif": float(vif)})
        if max_vif <= vif_threshold:
            break
        candidates = [active[i] for i, value in enumerate(vifs)
                      if np.isclose(value, max_vif, rtol=1e-9, atol=1e-9)]
        drop = max(candidates)  # preserve earlier frozen features on ties
        removed.append({"feature_index": drop, "feature": feature_names[drop],
                        "stage": "vif", "value": max_vif})
        active.remove(drop)

    return FeatureSelectionResult(
        kept_indices=np.asarray(active, dtype=np.int64),
        removed_rows=tuple(removed),
        correlation_clusters=tuple(clusters),
        vif_rows=tuple(vif_rows),
    )


def apply_feature_filter(x: np.ndarray, result: FeatureSelectionResult) -> np.ndarray:
    return np.asarray(x)[:, result.kept_indices]
