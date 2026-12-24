"""One running pass over days. On day d (before day d is added to the history) it fills method 3's
level/profile and method 4's feature rows for every case on day d, so no estimate can use day d's
hidden hours or any later day."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from freshcast.recovery import lgbm
from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.history import HistoryMeans
from freshcast.recovery.method3 import Pre3
from freshcast.recovery.state import HistoryState

VERSIONS = ("visible_share", "full_days")
F64 = npt.NDArray[np.float64]


@dataclass
class PassOutput:
    pre3: dict[str, dict[str, dict[float, Pre3]]] = field(default_factory=dict)
    rows: dict[str, lgbm.Rows] = field(default_factory=dict)
    train_rows: lgbm.Rows | None = None
    train_y: F64 | None = None
    seconds: float = 0.0


def concat_cases(name: str, parts: list[Cases]) -> Cases:
    return Cases(
        name=name,
        series=np.concatenate([p.series for p in parts]),
        day=np.concatenate([p.day for p in parts]),
        true=np.concatenate([p.true for p in parts]),
        observed=np.concatenate([p.observed for p in parts]),
        unavailable=np.concatenate([p.unavailable for p in parts]),
        scored=np.concatenate([p.scored for p in parts]),
        missed_in_runout=np.concatenate([p.missed_in_runout for p in parts]),
        pattern=[x for p in parts for x in (p.pattern or ["-"] * len(p.series))],
        counts={},
    )


def subset(cases: Cases, keep: npt.NDArray[np.int64]) -> Cases:
    return Cases(
        name=cases.name,
        series=cases.series[keep],
        day=cases.day[keep],
        true=cases.true[keep],
        observed=cases.observed[keep],
        unavailable=cases.unavailable[keep],
        scored=cases.scored[keep],
        missed_in_runout=cases.missed_in_runout[keep],
        pattern=[cases.pattern[i] for i in keep] if cases.pattern else [],
        counts=cases.counts,
    )


def _by_day(cases: Cases) -> dict[int, npt.NDArray[np.int64]]:
    order = np.argsort(cases.day, kind="stable")
    days, starts = np.unique(cases.day[order], return_index=True)
    bounds = [*starts.tolist(), len(order)]
    return {int(d): order[bounds[i] : bounds[i + 1]] for i, d in enumerate(days)}


def run_pass(
    cube: Cube,
    hist: HistoryMeans,
    sets: dict[str, Cases],
    train: Cases | None,
    k_values: tuple[float, ...],
    m4_k: float,
) -> PassOutput:
    started = time.perf_counter()
    out = PassOutput()
    n_h = cube.sales.shape[2]
    for name, cs in sets.items():
        out.pre3[name] = {
            v: {k: Pre3.empty(len(cs.series), n_h) for k in k_values} for v in VERSIONS
        }
    by_day = {name: _by_day(cs) for name, cs in sets.items()}
    train_by_day = _by_day(train) if train is not None else {}
    parts: dict[str, list[lgbm.Rows]] = {name: [] for name in sets}
    train_parts: list[lgbm.Rows] = []
    needed = set(train_by_day) | {d for m in by_day.values() for d in m}
    last = max(needed) if needed else -1
    state = HistoryState(cube)
    for d in range(last + 1):
        if d in needed:
            stats = {(v, k): state.day_stats(d, k, v) for v in VERSIONS for k in k_values}
            st4 = state.day_stats(d, m4_k, "visible_share")
            t7, t28 = state.trailing_mean(d, 7), state.trailing_mean(d, 28)
            cell = hist.hourly[d]
            for name, cs in sets.items():
                idx = by_day[name].get(d)
                if idx is None:
                    continue
                s = cs.series[idx]
                for (v, k), st in stats.items():
                    pre = out.pre3[name][v][k]
                    pre.level[idx] = st.level[s]
                    pre.profile[idx] = st.profile[s].astype(np.float32)
                parts[name].append(lgbm.build_rows(cube, cs, idx, d, st4, cell, t7, t28, True))
            if train is not None and d in train_by_day:
                train_parts.append(
                    lgbm.build_rows(cube, train, train_by_day[d], d, st4, cell, t7, t28, False)
                )
        state.advance(d)
    out.rows = {name: lgbm.concat(p) for name, p in parts.items()}
    if train is not None:
        tr = lgbm.concat(train_parts)
        out.train_rows = tr
        out.train_y = train.true[tr.case, tr.hour]
    out.seconds = time.perf_counter() - started
    return out
