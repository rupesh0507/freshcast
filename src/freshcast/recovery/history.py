"""As-of history: per series, hour and day type, the mean sale over in-stock hours of EARLIER
days only (day < d). One running pass over days, so no estimate can see day d or later.

Fallback chain (level): 0 = series x hour x day type with >= MIN_CELL_OBS in-stock hours;
1 = series x hour over both day types with >= MIN_CELL_OBS; 2 = no history (mean 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube

MIN_CELL_OBS = 3

F64 = npt.NDArray[np.float64]


@dataclass
class HistoryMeans:
    expected_day: F64  # (S, D) sum of hourly means for day d's day type; NaN if no history
    hourly: dict[int, F64] = field(default_factory=dict)  # day -> (S, H) for kept days
    level: dict[int, npt.NDArray[np.int8]] = field(default_factory=dict)  # day -> (S, H)


def history_means(cube: Cube, keep_days: set[int] | None = None) -> HistoryMeans:
    keep = keep_days or set()
    n_s, n_d, n_h = cube.sales.shape
    if not set(np.unique(cube.day_type)) <= {0, 1}:
        raise ValueError("day_type must be 0/1")
    vis = cube.visible
    num = np.zeros((2, n_s, n_h))
    cnt = np.zeros((2, n_s, n_h))
    expected = np.full((n_s, n_d), np.nan)
    out = HistoryMeans(expected_day=expected)
    for d in range(n_d):
        t = int(cube.day_type[d])
        cell_ok = cnt[t] >= MIN_CELL_OBS
        all_num, all_cnt = num.sum(axis=0), cnt.sum(axis=0)
        sh_ok = all_cnt >= MIN_CELL_OBS
        mean = np.where(
            cell_ok,
            num[t] / np.maximum(cnt[t], 1),
            np.where(sh_ok, all_num / np.maximum(all_cnt, 1), 0.0),
        )
        level = np.where(cell_ok, 0, np.where(sh_ok, 1, 2)).astype(np.int8)
        has_history = (level < 2).any(axis=1)
        expected[:, d] = np.where(has_history, mean.sum(axis=1), np.nan)
        if d in keep:
            out.hourly[d] = mean
            out.level[d] = level
        v = vis[:, d, :]
        num[t] += np.where(v, cube.sales[:, d, :], 0.0)
        cnt[t] += v
    return out
