"""Cluster bootstrap: resample whole clusters (stores, series or cities), never rows.

Rows inside a series or store are related, so row-level resampling would give intervals that
are far too narrow. Each statistic is computed from per-cluster sums, so memory stays small.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

SEED = 20261224
N_BOOT = 2000
CHUNK = 200

Arrays = Mapping[str, npt.NDArray[np.float64]]
Statistic = Callable[[Arrays], float]


@dataclass(frozen=True)
class Estimate:
    value: float
    lo: float  # 2.5th percentile of the bootstrap distribution
    hi: float  # 97.5th percentile
    n_clusters: int
    n_boot: int
    cluster: str

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "value": self.value,
            "ci95_lo": self.lo,
            "ci95_hi": self.hi,
            "n_clusters": self.n_clusters,
            "n_boot": self.n_boot,
            "cluster": self.cluster,
        }


def cluster_bootstrap(
    clusters: Arrays,
    stat: Statistic,
    cluster: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Estimate:
    """Percentile 95% CI of `stat`, resampling clusters with replacement."""
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in clusters.items()}
    sizes = {len(v) for v in arrays.values()}
    if len(sizes) != 1:
        raise ValueError("all cluster arrays must have the same length")
    n = sizes.pop()
    if n < 2:
        raise ValueError("need at least 2 clusters")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    done = 0
    while done < n_boot:
        m = min(CHUNK, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        for j in range(m):
            draws[done + j] = stat({k: v[idx[j]] for k, v in arrays.items()})
        done += m
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return Estimate(float(stat(arrays)), float(lo), float(hi), n, n_boot, cluster)


def ratio(num: str, den: str) -> Statistic:
    """sum(num) / sum(den) over the (resampled) clusters."""

    def stat(a: Arrays) -> float:
        d = float(a[den].sum())
        return float(a[num].sum()) / d if d else float("nan")

    return stat


def ratio_of_ratios(num1: str, den1: str, num2: str, den2: str) -> Statistic:
    """(sum num1 / sum den1) / (sum num2 / sum den2)."""
    r1, r2 = ratio(num1, den1), ratio(num2, den2)

    def stat(a: Arrays) -> float:
        b = r2(a)
        return r1(a) / b if b else float("nan")

    return stat


def difference_of_ratios(num1: str, den1: str, num2: str, den2: str) -> Statistic:
    """(sum num1 / sum den1) - (sum num2 / sum den2)."""
    r1, r2 = ratio(num1, den1), ratio(num2, den2)
    return lambda a: r1(a) - r2(a)


def cluster_ratio(
    num: npt.NDArray[np.float64],
    den: npt.NDArray[np.float64],
    cluster: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Estimate:
    """Vectorised cluster bootstrap of sum(num) / sum(den); same resampling scheme as
    cluster_bootstrap with ratio(), computed in chunks of whole replicates."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    n = len(num)
    if n != len(den) or n < 2:
        raise ValueError("need two equal-length arrays with at least 2 clusters")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    done = 0
    while done < n_boot:
        m = min(CHUNK, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        d = den[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[done : done + m] = np.where(d > 0, num[idx].sum(axis=1) / d, np.nan)
        done += m
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    total = den.sum()
    value = float(num.sum() / total) if total else float("nan")
    return Estimate(value, float(lo), float(hi), n, n_boot, cluster)
