"""Module 4 M4.1: daily panel targets (ADR 0004) and the June trend check."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from freshcast.config import Settings
from freshcast.forecast.panel import B_RULES, LOW_CONF_COLUMNS, build_arrays
from freshcast.forecast.run import panel_path, render, run_panel
from freshcast.forecast.trend import weekly_trend
from freshcast.recovery.cube import Cube
from freshcast.recovery.recover import run_recover
from freshcast.recovery.windows import N_HOURS
from tests.marts_helpers import FIXED
from tests.test_recovery_final import _final_with_gate, _fixture

H = N_HOURS


def _cube(n_s: int = 1, n_d: int = 6, start: date = date(2024, 3, 28)) -> Cube:
    return Cube(
        series_ids=np.arange(n_s, dtype=np.int64),
        store=np.arange(n_s, dtype=np.int64) % 2,
        category=np.zeros(n_s, dtype=np.int64),
        demand_type=["smooth"] * n_s,
        dates=[start + timedelta(days=i) for i in range(n_d)],
        day_type=np.zeros(n_d, dtype=np.int8),
        sales=np.ones((n_s, n_d, H)),
        stockout=np.zeros((n_s, n_d, H), dtype=bool),
        nos=np.zeros((n_s, n_d), dtype=bool),
        discount=np.zeros((n_s, n_d), dtype=np.int8),
        activity=np.zeros((n_s, n_d), dtype=np.int8),
    )


def _no_recovery() -> dict[str, Any]:
    out: dict[str, Any] = {
        "series_index": np.zeros(0, np.int64),
        "day": np.zeros(0, np.int64),
        "recovered_total": np.zeros(0),
        "recovered": np.zeros(0, bool),
    }
    return out | {c: np.zeros(0, bool) for c in LOW_CONF_COLUMNS}


def _flag(cube: Cube, d: int, hours: range) -> None:
    cube.stockout[0, d, list(hours)] = True
    cube.sales[0, d, list(hours)] = 0.0


def test_target_b_share_rule() -> None:
    cube = _cube()
    _flag(cube, 4, range(9, H))  # 9 of 18 hours in stock; history is flat -> share 0.5
    p = build_arrays(cube, _no_recovery())
    assert p.share[0, 4] == pytest.approx(0.5)
    assert p.target_b[0, 4] == pytest.approx(9 / 0.5)
    assert B_RULES[p.b_rule[0, 4]] == "share"
    assert p.target_a[0, 4] == 9.0
    assert p.target_b[0, 3] == p.target_a[0, 3] == 18.0  # fully in stock: b = a exactly
    assert p.fully_in_stock[0, 3] and not p.fully_in_stock[0, 4]


def test_target_b_low_share_uses_level_and_no_history_uses_observed() -> None:
    cube = _cube()
    _flag(cube, 4, range(2, H))  # share 2/18 < 0.2
    _flag(cube, 0, range(1, H))  # day 0: no history at all
    p = build_arrays(cube, _no_recovery())
    assert B_RULES[p.b_rule[0, 4]] == "level"
    assert p.target_b[0, 4] == pytest.approx(max(2.0, p.level[0, 4]))
    assert p.level[0, 4] > 2.0
    assert B_RULES[p.b_rule[0, 0]] == "observed" and p.target_b[0, 0] == 1.0


def test_nos_days_have_no_target_and_share_is_as_of() -> None:
    cube = _cube()
    _flag(cube, 4, range(9, H))
    cube.nos[0, 2] = True
    p = build_arrays(cube, _no_recovery())
    assert np.isnan([p.target_a[0, 2], p.target_b[0, 2], p.target_c[0, 2]]).all()
    assert B_RULES[p.b_rule[0, 2]] == "nos"
    later = _cube()
    _flag(later, 4, range(9, H))
    later.nos[0, 2] = True
    later.sales[0, 5:, :] *= 50  # later days must not change day 4's share or level
    q = build_arrays(later, _no_recovery())
    assert q.share[0, 4] == p.share[0, 4] and q.level[0, 4] == p.level[0, 4]


def test_target_c_comes_from_recovery_and_labels_only_recovered_days() -> None:
    cube = _cube()
    _flag(cube, 4, range(9, H))
    rec = _no_recovery() | {
        "series_index": np.array([0]),
        "day": np.array([4]),
        "recovered_total": np.array([25.0]),
        "recovered": np.array([True]),
    }
    rec |= {c: np.array([c.endswith(("any", "category"))]) for c in LOW_CONF_COLUMNS}
    p = build_arrays(cube, rec)
    assert p.target_c[0, 4] == 25.0 and p.target_c[0, 3] == 18.0
    assert p.recovered[0, 4] and not p.recovered[0, 3]
    assert p.low_conf["low_conf_any"][0, 4] and not p.low_conf["low_conf_any"][0, 3]
    assert not p.low_conf["low_conf_short_history"][0, 4]


def test_trend_index_on_known_rise() -> None:
    cube = _cube(n_s=4, n_d=90)
    june = np.array([d.month == 6 for d in cube.dates])
    cube.sales[:, june, :] = 1.5
    p = build_arrays(cube, _no_recovery())
    t = weekly_trend(p, cube.dates, cube.store, cube.day_type.tolist())
    assert t["base_week"] == "2024-04-15"
    assert t["june_vs_may"]["implied"]["value"] == pytest.approx(1.5)
    assert t["weeks"][0]["implied_index"]["value"] == pytest.approx(1.0)
    assert t["weeks"][-1]["implied_index"]["value"] == pytest.approx(1.5)


def test_build_panel_end_to_end_reads_no_eval(project: Settings) -> None:
    _fixture(project)
    _final_with_gate(project, passed=True)
    run_recover(project, now=lambda: FIXED)
    a = run_panel(project, now=lambda: FIXED)
    assert all(v == 0 for v in a["panel"]["checks"].values()), a["panel"]["checks"]
    assert "June" in render(a)
    clean = pq.read_table(panel_path(project))
    assert clean.num_rows == a["panel"]["series_days"]
    _fixture(project, poison_eval=True)
    run_recover(project, now=lambda: FIXED)
    b = run_panel(project, now=lambda: FIXED)
    assert a["panel"] == b["panel"] and a["trend"] == b["trend"]
    assert clean.equals(pq.read_table(panel_path(project)))
