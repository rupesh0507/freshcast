"""Running as-of history for methods 3 and 4. Before `advance(d)` is called, the state holds
only days < d, so anything computed from it for day d cannot see day d or later days.

Two histories for method 3 (profile x day level):
  visible_share (main): uses ALL visible in-stock hours, including partly stocked-out days.
      profile p_h  = series in-stock hourly mean, normalised, shrunk to the category profile
                     with weight n / (n + k), n = visible hour-observations;
      level  L     = sum of visible sales / sum over visible hour-observations of p_h
                     (visible sales divided by the expected share of the day that was visible).
  full_days: profile and level from fully in-stock days only (level = mean daily total).
A series with fewer than MIN_TYPE_OBS visible observations for the day's type uses both types.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube

F64 = npt.NDArray[np.float64]
MIN_TYPE_OBS = 54  # 3 per modelled hour


@dataclass(frozen=True)
class DayStats:
    level: F64  # (S,) expected day demand
    profile: F64  # (S, H) hourly shares summing to 1


class HistoryState:
    def __init__(self, cube: Cube) -> None:
        n_s, n_d, n_h = cube.sales.shape
        self.cube = cube
        self.vis = cube.visible
        self.num = np.zeros((2, n_s, n_h))
        self.cnt = np.zeros((2, n_s, n_h))
        self.full_num = np.zeros((2, n_s, n_h))
        self.full_n = np.zeros((2, n_s))
        self.daily_obs = np.full((n_s, n_d), np.nan)  # observed daily totals of past days
        self.next_day = 0
        cats, self.cat_index = np.unique(cube.category, return_inverse=True)
        self.n_cat = len(cats)

    def advance(self, d: int) -> None:
        if d != self.next_day:
            raise ValueError(f"days must be added in order (expected {self.next_day}, got {d})")
        c = self.cube
        t = int(c.day_type[d])
        v = self.vis[:, d, :]
        self.num[t] += np.where(v, c.sales[:, d, :], 0.0)
        self.cnt[t] += v
        full = ~c.stockout[:, d, :].any(axis=1) & ~c.nos[:, d]
        self.full_num[t][full] += c.sales[full, d, :]
        self.full_n[t][full] += 1
        self.daily_obs[:, d] = c.sales[:, d, :].sum(axis=1)
        self.next_day += 1

    def _check(self, d: int) -> None:
        if self.next_day != d:
            raise ValueError(f"state holds days < {self.next_day}, asked for day {d}")

    def _cat_profile(self, num: F64, cnt: F64) -> F64:
        cn = np.zeros((self.n_cat, num.shape[1]))
        cc = np.zeros_like(cn)
        np.add.at(cn, self.cat_index, num)
        np.add.at(cc, self.cat_index, cnt)
        m = cn / np.maximum(cc, 1)
        tot = m.sum(axis=1, keepdims=True)
        flat = np.full_like(m, 1.0 / m.shape[1])
        prof = np.where(tot > 0, m / np.where(tot > 0, tot, 1), flat)
        return np.asarray(prof[self.cat_index])

    @staticmethod
    def _shrink(raw_mean: F64, has: npt.NDArray[np.bool_], n: F64, cat: F64, k: float) -> F64:
        filled = np.where(has, raw_mean, 0.0)
        tot = filled.sum(axis=1, keepdims=True)
        own = np.where(tot > 0, filled / np.where(tot > 0, tot, 1), cat)
        w = (n / (n + k))[:, None]
        p = w * own + (1 - w) * cat
        return np.asarray(p / p.sum(axis=1, keepdims=True))

    def _visible(self, t: int, k: float) -> tuple[F64, F64, F64]:
        use_t = self.cnt[t].sum(axis=1) >= MIN_TYPE_OBS
        num = np.where(use_t[:, None], self.num[t], self.num.sum(axis=0))
        cnt = np.where(use_t[:, None], self.cnt[t], self.cnt.sum(axis=0))
        cat = self._cat_profile(num, cnt)
        p = self._shrink(num / np.maximum(cnt, 1), cnt > 0, cnt.sum(axis=1), cat, k)
        return num, cnt, p

    def profile_for_type(self, t: int, k: float) -> F64:
        """Visible-share hourly profile for day type t from the days added so far (< next_day).
        Used by Module 4 to fix in-stock shares at a forecast origin."""
        return self._visible(t, k)[2]

    def day_stats(self, d: int, k: float, version: str = "visible_share") -> DayStats:
        self._check(d)
        t = int(self.cube.day_type[d])
        if version == "visible_share":
            num, cnt, p = self._visible(t, k)
            denom = (cnt * p).sum(axis=1)
            level = np.where(denom > 0, num.sum(axis=1) / np.where(denom > 0, denom, 1), 0.0)
            return DayStats(level=level, profile=p)
        if version == "full_days":
            use_t = self.full_n[t] >= 3
            fnum = np.where(use_t[:, None], self.full_num[t], self.full_num.sum(axis=0))
            fn = np.where(use_t, self.full_n[t], self.full_n.sum(axis=0))
            cat = self._cat_profile(fnum, np.repeat(fn[:, None], fnum.shape[1], axis=1))
            mean_h = fnum / np.maximum(fn, 1)[:, None]
            p = self._shrink(
                mean_h,
                (fn > 0)[:, None] & np.ones_like(mean_h, dtype=bool),
                fn * fnum.shape[1],
                cat,
                k,
            )
            level = np.where(fn > 0, fnum.sum(axis=1) / np.maximum(fn, 1), 0.0)
            return DayStats(level=level, profile=p)
        raise ValueError(f"unknown history version {version!r}")

    def trailing_mean(self, d: int, window: int) -> F64:
        self._check(d)
        lo = max(0, d - window)
        if d == lo:
            return np.full(self.daily_obs.shape[0], np.nan)
        return np.asarray(np.nanmean(self.daily_obs[:, lo:d], axis=1))
