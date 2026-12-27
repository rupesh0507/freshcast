"""Method 3: pooled hourly profile x day level, with Gamma-Poisson shrinkage of the day factor.

In simple words, for a series-day:
  expected hourly demand  e_h = L * p_h   (level and profile from as-of history, state.py)
  visible sales today     Y   = sum of observed sales in available hours (before AND after a gap)
  expected visible        mu_V = L * sum of p_h over available hours
  day factor              f   = (kappa + Y) / (kappa + mu_V)
      a Gamma(alpha, alpha) prior on f (mean 1) updated by a Poisson count model in which one
      notional item = c sales units; kappa = alpha * c. Few visible sales -> f stays near 1.
  hidden estimate         f * e_h for each unavailable hour.
80% interval: hidden count N ~ NegBin(r = alpha + Y/c, p = b / (b + mu_H / c)) with
  b = alpha + mu_V / c and mu_H = L * sum of p_h over unavailable hours; hidden demand = c * N.
kappa (and profile shrinkage k) move the point estimate only; c then sets interval width.
All three are tuned on the Fit hold-out only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import nbinom

from freshcast.recovery.fake import Cases
from freshcast.recovery.methods import INTERVAL, Estimates, apply_rules

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]


@dataclass
class Pre3:
    """As-of level and profile per case (filled by the engine on each case's day)."""

    level: F64  # (N,)
    profile: F32  # (N, H)

    @classmethod
    def empty(cls, n: int, n_hours: int) -> Pre3:
        return cls(np.zeros(n), np.zeros((n, n_hours), dtype=np.float32))


def estimate(
    cases: Cases,
    pre: Pre3,
    kappa: float,
    c: float,
    name: str = "3_profile",
    intervals: bool = True,
) -> Estimates:
    """intervals=False skips the NegBin quantiles (lo = hi = point): the WAPE grid only."""
    vis = ~cases.unavailable
    prof = pre.profile.astype(np.float64)
    e = pre.level[:, None] * prof
    y = (cases.observed * vis).sum(axis=1)
    mu_v = (e * vis).sum(axis=1)
    mu_h = (e * cases.unavailable).sum(axis=1)
    f = (kappa + y) / (kappa + mu_v)
    expected = f[:, None] * e
    if not intervals:
        est = apply_rules(cases, expected, np.zeros(len(y)), np.zeros(len(y)), name)
        est.expected = expected
        return est
    alpha = kappa / c
    r = alpha + y / c
    b = alpha + mu_v / c
    lam = mu_h / c
    p = np.where(lam > 0, b / (b + lam), 1.0)
    q_lo = nbinom.ppf(INTERVAL[0], r, p)
    q_hi = nbinom.ppf(INTERVAL[1], r, p)
    avail = (cases.observed * vis).sum(axis=1)
    est = apply_rules(cases, expected, avail + c * q_lo, avail + c * q_hi, name)
    est.expected = expected
    est.info = {"cases_zero_level": int((pre.level <= 0).sum())}
    return est
