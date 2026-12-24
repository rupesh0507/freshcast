"""Recovery methods 1 and 2, and the rules every method must satisfy.

Rules (enforced by `apply_rules`):
  - hours shown as available keep their observed sales unchanged;
  - recovered demand in an unavailable hour is never below its observed sales;
  - the 80% interval for total day demand satisfies lo <= point <= hi and lo >= observed total.
Method 1 (no recovery): estimate = observed sales.
Method 2 (cell average): for each unavailable hour, the series' mean in-stock sale for that hour
  and day type over EARLIER days (history.py). Interval: 10th-90th percentile of the series'
  historical totals over the same unavailable hours, on earlier days when all of those hours
  were in stock (same day type; both day types if fewer than MIN_INTERVAL_DAYS).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.history import HistoryMeans

F64 = npt.NDArray[np.float64]
MIN_INTERVAL_DAYS = 5
INTERVAL = (0.10, 0.90)


@dataclass
class Estimates:
    method: str
    hourly: F64  # (N, H) recovered demand (= observed where available)
    point: F64  # (N,) total day demand
    lo: F64  # (N,) 80% interval, total day demand
    hi: F64  # (N,)
    info: dict[str, int] = field(default_factory=dict)
    expected: F64 | None = None  # (N, H) the method's expected demand per hour (all hours)


def apply_rules(cases: Cases, raw_hourly: F64, lo: F64, hi: F64, method: str) -> Estimates:
    hourly = np.where(cases.unavailable, np.maximum(cases.observed, raw_hourly), cases.observed)
    point = hourly.sum(axis=1)
    observed_total = cases.observed.sum(axis=1)
    lo = np.maximum(np.minimum(lo, point), observed_total)
    hi = np.maximum(hi, point)
    return Estimates(method=method, hourly=hourly, point=point, lo=lo, hi=hi)


def method_1(cases: Cases) -> Estimates:
    total = cases.observed.sum(axis=1)
    return apply_rules(cases, cases.observed, total, total, "1_observed")


def probe_hour(cases: Cases) -> npt.NDArray[np.int64]:
    """The last available hour before the first unavailable hour (-1 if none). On Test A
    this is the run-out hour; methods are never told that its sale may be partial."""
    any_u = cases.unavailable.any(axis=1)
    first = cases.unavailable.argmax(axis=1)
    return np.where(any_u & (first >= 1), first - 1, -1).astype(np.int64)


def missed_estimate(cases: Cases, est: Estimates) -> F64:
    """Separate estimate of demand missed in the last in-stock hour before a gap:
    max(0, expected demand in that hour - observed sales). Kept out of every main metric."""
    j = probe_hour(cases)
    out = np.zeros(len(j))
    if est.expected is None:
        return out
    ok = j >= 0
    rows = np.nonzero(ok)[0]
    out[rows] = np.maximum(0.0, est.expected[rows, j[rows]] - cases.observed[rows, j[rows]])
    return out


def method_2(cube: Cube, history: HistoryMeans, cases: Cases) -> Estimates:
    n = len(cases.series)
    raw = np.zeros_like(cases.observed)
    level_counts = np.zeros(3, dtype=np.int64)
    for d in np.unique(cases.day):
        rows = np.nonzero(cases.day == d)[0]
        if int(d) not in history.hourly:
            raise KeyError(f"history means were not kept for day {d}")
        raw[rows] = history.hourly[int(d)][cases.series[rows]]
        lv = history.level[int(d)][cases.series[rows]]
        level_counts += np.bincount(lv[cases.unavailable[rows]], minlength=3)

    vis_cube = cube.visible
    lo = np.empty(n)
    hi = np.empty(n)
    no_interval = 0
    point_raw = np.where(cases.unavailable, np.maximum(cases.observed, raw), cases.observed)
    point = point_raw.sum(axis=1)
    for i in range(n):
        s, d, mask = cases.series[i], int(cases.day[i]), cases.unavailable[i]
        avail_total = cases.observed[i][~mask].sum()
        if not mask.any():
            lo[i] = hi[i] = point[i]
            continue
        prior = np.arange(d)
        usable = vis_cube[s, prior][:, mask].all(axis=1)
        same = usable & (cube.day_type[prior] == cube.day_type[d])
        chosen = prior[same] if same.sum() >= MIN_INTERVAL_DAYS else prior[usable]
        if len(chosen) < MIN_INTERVAL_DAYS:
            lo[i] = hi[i] = point[i]
            no_interval += 1
            continue
        totals = cube.sales[s, chosen][:, mask].sum(axis=1)
        q_lo, q_hi = np.quantile(totals, INTERVAL)
        lo[i], hi[i] = avail_total + q_lo, avail_total + q_hi
    est = apply_rules(cases, raw, lo, hi, "2_cell_average")
    est.expected = raw
    est.info = {
        "hours_cell_level": int(level_counts[0]),
        "hours_series_hour_level": int(level_counts[1]),
        "hours_no_history": int(level_counts[2]),
        "cases_without_interval_history": no_interval,
    }
    return est
