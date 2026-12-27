"""Module 4 M4.3: LightGBM training rows, leakage and quantile order (ADR 0004)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np

from freshcast.config import Settings
from freshcast.forecast import gbm
from freshcast.forecast.gbm_run import _train_rows, render, run_lgbm
from freshcast.forecast.panel import LOW_CONF_COLUMNS, build_arrays
from freshcast.recovery.cube import Cube
from freshcast.recovery.recover import run_recover
from freshcast.recovery.windows import N_HOURS
from tests.marts_helpers import FIXED
from tests.test_recovery_final import _final_with_gate, _fixture

H = N_HOURS
ORIGIN = 61


def _cube(n_s: int = 8, n_d: int = 90, seed: int = 3) -> Cube:
    rng = np.random.default_rng(seed)
    return Cube(
        series_ids=np.arange(n_s, dtype=np.int64),
        store=np.arange(n_s, dtype=np.int64) % 4,
        category=np.arange(n_s, dtype=np.int64) % 2,
        demand_type=["smooth"] * n_s,
        dates=[date(2024, 3, 28) + timedelta(days=i) for i in range(n_d)],
        day_type=(np.arange(n_d) % 7 >= 5).astype(np.int8),
        sales=rng.gamma(2.0, 0.2, size=(n_s, n_d, H)),
        stockout=rng.random((n_s, n_d, H)) < 0.15,
        nos=rng.random((n_s, n_d)) < 0.02,
        discount=np.zeros((n_s, n_d), dtype=np.int8),
        activity=(rng.random((n_s, n_d)) < 0.3).astype(np.int8),
    )


def _no_recovery() -> dict[str, Any]:
    out: dict[str, Any] = {
        "series_index": np.zeros(0, np.int64),
        "day": np.zeros(0, np.int64),
        "recovered_total": np.zeros(0),
        "recovered": np.zeros(0, bool),
    }
    return out | {c: np.zeros(0, bool) for c in LOW_CONF_COLUMNS}


def _setup(cube: Cube) -> tuple[gbm.Inputs, dict[str, Any]]:
    panel = build_arrays(cube, _no_recovery())
    targets = {"a": panel.target_a, "b": panel.target_b, "c": panel.target_c}
    return gbm.inputs(cube, panel), targets


def test_labels_end_on_or_before_the_origin_and_rows_match_across_arms() -> None:
    inp, targets = _setup(_cube())
    x, ys, days = _train_rows(inp, targets, ORIGIN, gbm.FEATURES)
    assert days.max() <= ORIGIN and days.min() == ORIGIN - 28 + 1
    assert {len(v) for v in ys.values()} == {len(x)}  # one X, the same rows for every arm
    _, _, d2 = gbm.training_set(inp, targets["c"], ORIGIN, gbm.FEATURES)
    assert d2.max() <= ORIGIN


def test_forecasts_ignore_all_data_after_the_origin() -> None:
    def forecast(cube: Cube) -> Any:
        inp, targets = _setup(cube)
        x, ys, _ = _train_rows(inp, targets, ORIGIN, gbm.FEATURES + gbm.RECOVERED_FEATURES)
        m = gbm.fit_arm(x, ys["c"], gbm.FEATURES + gbm.RECOVERED_FEATURES, 7, 5, 20)
        xp, lv = gbm.features_at(inp, ORIGIN, gbm.FEATURES + gbm.RECOVERED_FEATURES)
        rows = np.arange(len(xp))
        q, mean, _ = gbm.predict(m, xp, lv, rows)
        return q, mean

    base = forecast(_cube())
    later = _cube()
    after = slice(ORIGIN + 1, None)
    later.sales[:, after, :] *= 25  # sales, stock flags and NOS after the origin
    later.stockout[:, after, :] = ~later.stockout[:, after, :]
    later.nos[:, after] = ~later.nos[:, after]
    moved = forecast(later)
    np.testing.assert_array_equal(base[0], moved[0])
    np.testing.assert_array_equal(base[1], moved[1])


def test_quantile_crossing_is_fixed_and_counted() -> None:
    q = np.array([[1.0, 5.0, 2.0], [2.0, 4.0, 2.0], [3.0, 3.0, 9.0]])
    fixed, n = gbm.fix_crossing(q)
    assert n == 1  # only the middle column crossed (5 > 4 > 3)
    assert (np.diff(fixed, axis=0) >= 0).all()


def test_features_differ_only_by_name_list() -> None:
    inp, _ = _setup(_cube())
    x1, lv1 = gbm.features_at(inp, ORIGIN, gbm.FEATURES)
    names2 = tuple(f for f in gbm.FEATURES if f not in gbm.SENSITIVITY_DROP)
    x2, lv2 = gbm.features_at(inp, ORIGIN, names2)
    keep = [gbm.FEATURES.index(n) for n in names2]
    np.testing.assert_array_equal(x1[:, keep], x2)
    np.testing.assert_array_equal(lv1, lv2)


def test_backtest_lgbm_end_to_end_reads_no_eval(project: Settings, monkeypatch: Any) -> None:
    monkeypatch.setattr(gbm, "GRID", ((7, 5),))
    monkeypatch.setattr(gbm, "TREES", (5, 10))
    _fixture(project)
    _final_with_gate(project, passed=True)
    run_recover(project, now=lambda: FIXED)
    a = run_lgbm(project, now=lambda: FIXED)
    assert len(a["search"]) == 2 and all(a["label_days_end_on_or_before_origin"].values())
    assert a["provisional_selection"] in {"lgbm_a", "lgbm_b", "lgbm_c", "ma7_c"}
    assert "Search" in render(a)
    _fixture(project, poison_eval=True)
    run_recover(project, now=lambda: FIXED)
    b = run_lgbm(project, now=lambda: FIXED)
    for k in ("pooled_compare", "search", "status", "arm_comparisons"):
        assert a[k] == b[k], k
