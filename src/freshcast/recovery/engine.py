"""One running pass over days. On day d (before day d is added to the history) it fills method 3's
level/profile and method 4's feature rows for every case on day d, so no estimate can use day d's
hidden hours or any later day.

Method 3 is tuned INSIDE the pass: the tuning sets (Fit hold-out) get the whole (version, k) grid;
once the pass is past their last day, `tune` picks the settings and every later set stores only
the chosen k per version (the grid is never evaluated on Tune).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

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
Pre3Sets = dict[str, dict[str, dict[float, Pre3]]]
Tuner = Callable[[Pre3Sets], dict[str, dict[str, Any]]]


@dataclass
class PassOutput:
    pre3: Pre3Sets = field(default_factory=dict)
    rows: dict[str, lgbm.Rows] = field(default_factory=dict)
    train_rows: dict[str, lgbm.Rows] = field(default_factory=dict)
    train_y: dict[str, F64] = field(default_factory=dict)
    tuned: dict[str, dict[str, Any]] = field(default_factory=dict)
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
        pattern=[cases.pattern[i] for i in keep] if cases.pattern else [],
        counts=cases.counts,
    )


def _by_day(cases: Cases) -> dict[int, npt.NDArray[np.int64]]:
    order = np.argsort(cases.day, kind="stable")
    days, starts = np.unique(cases.day[order], return_index=True)
    bounds = [*starts.tolist(), len(order)]
    return {int(d): order[bounds[i] : bounds[i + 1]] for i, d in enumerate(days)}


def run_pass(  # noqa: PLR0912, PLR0915  (one loop, one branch per kind of set)
    cube: Cube,
    hist: HistoryMeans,
    sets: dict[str, Cases],
    train_sets: dict[str, Cases],
    k_values: tuple[float, ...],
    m4_k: float,
    tune: Tuner | None = None,
    tune_sets: tuple[str, ...] = (),
) -> PassOutput:
    started = time.perf_counter()
    out = PassOutput()
    n_h = cube.sales.shape[2]
    by_day = {name: _by_day(cs) for name, cs in sets.items()}
    train_by_day = {name: _by_day(cs) for name, cs in train_sets.items()}
    grid_sets = set(sets) if tune is None else set(tune_sets)
    for name in grid_sets:
        n = len(sets[name].series)
        out.pre3[name] = {v: {k: Pre3.empty(n, n_h) for k in k_values} for v in VERSIONS}
    tune_last = max((d for n in tune_sets for d in by_day[n]), default=-1)
    if tune is not None:
        early = [
            n for n in sets if n not in grid_sets and min(by_day[n], default=1 << 30) <= tune_last
        ]
        if early:
            raise ValueError(f"sets {early} have days inside the tuning period")
    chosen: dict[str, float] | None = None if tune is not None else {}

    def do_tune() -> dict[str, float]:
        assert tune is not None
        out.tuned = tune({n: out.pre3[n] for n in tune_sets})
        picked = {v: float(out.tuned[v]["k"]) for v in VERSIONS}
        for name, cs in sets.items():
            if name not in grid_sets:
                n = len(cs.series)
                out.pre3[name] = {v: {picked[v]: Pre3.empty(n, n_h)} for v in VERSIONS}
        return picked

    parts: dict[str, list[lgbm.Rows]] = {name: [] for name in sets}
    train_parts: dict[str, list[lgbm.Rows]] = {name: [] for name in train_sets}
    needed = {d for m in (*by_day.values(), *train_by_day.values()) for d in m}
    last = max(needed) if needed else -1
    state = HistoryState(cube)
    for d in range(last + 1):
        if chosen is None and d > tune_last:
            chosen = do_tune()
        if d in needed:
            grid_today = any(d in by_day[n] for n in grid_sets)
            pairs = {(v, k) for v in VERSIONS for k in k_values} if grid_today else set()
            if chosen:
                pairs |= {(v, k) for v, k in chosen.items()}
            stats = {(v, k): state.day_stats(d, k, v) for v, k in sorted(pairs)}
            st4 = state.day_stats(d, m4_k, "visible_share")
            t7, t28 = state.trailing_mean(d, 7), state.trailing_mean(d, 28)
            cell = hist.hourly[d]
            for name, cs in sets.items():
                idx = by_day[name].get(d)
                if idx is None:
                    continue
                s = cs.series[idx]
                for v, per_k in out.pre3[name].items():
                    for k, pre in per_k.items():
                        st = stats[(v, k)]
                        pre.level[idx] = st.level[s]
                        pre.profile[idx] = st.profile[s].astype(np.float32)
                parts[name].append(lgbm.build_rows(cube, cs, idx, d, st4, cell, t7, t28))
            for name, cs in train_sets.items():
                idx = train_by_day[name].get(d)
                if idx is not None:
                    train_parts[name].append(
                        lgbm.build_rows(cube, cs, idx, d, st4, cell, t7, t28, targets_only=True)
                    )
        state.advance(d)
    if chosen is None:
        do_tune()
    out.rows = {name: lgbm.concat(p) for name, p in parts.items()}
    for name, cs in train_sets.items():
        tr = lgbm.concat(train_parts[name])
        out.train_rows[name] = tr
        out.train_y[name] = cs.true[tr.case, tr.hour]
    out.seconds = time.perf_counter() - started
    return out
