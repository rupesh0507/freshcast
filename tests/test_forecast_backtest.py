"""Module 4 M4.2: scorer, folds, baselines and leakage (ADR 0004)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest

from freshcast.config import Settings
from freshcast.forecast import backtest as bt
from freshcast.forecast.baselines import model_names, render, run_baselines
from freshcast.forecast.panel import LOW_CONF_COLUMNS, build_arrays
from freshcast.recovery.cube import Cube
from freshcast.recovery.recover import run_recover
from freshcast.recovery.windows import N_HOURS
from tests.marts_helpers import FIXED
from tests.test_recovery_final import _final_with_gate, _fixture

H = N_HOURS


def _cube(n_s: int = 6, n_d: int = 90, seed: int = 1) -> Cube:
    rng = np.random.default_rng(seed)
    return Cube(
        series_ids=np.arange(n_s, dtype=np.int64),
        store=np.arange(n_s, dtype=np.int64) % 3,
        category=np.zeros(n_s, dtype=np.int64),
        demand_type=["smooth"] * n_s,
        dates=[date(2024, 3, 28) + timedelta(days=i) for i in range(n_d)],
        day_type=(np.arange(n_d) % 7 >= 5).astype(np.int8),
        sales=rng.gamma(2.0, 0.2, size=(n_s, n_d, H)),
        stockout=rng.random((n_s, n_d, H)) < 0.15,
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


ORIGIN = 61  # 28 May 2024 in a cube starting 28 March


# ---------- scorer on hand-made cases ----------


def test_perfect_forecast_scores_zero() -> None:
    y = np.array([4.0, 2.0, 6.0])
    share = np.array([1.0, 0.5, 0.25])
    q = np.tile(y / share, (3, 1))  # scaled forecast equals the truth exactly
    sc = bt.row_scores(y, q, share)
    assert sc["pin"].sum() == 0 and sc["abs"].sum() == 0 and sc["cov"].all()
    s = bt.summarise(np.array([0, 1, 2]), sc, np.ones(3, bool), with_ci=False)
    assert s["pinball"]["value"] == 0 and s["wape"]["value"] == 0 and s["bias"]["value"] == 0
    assert s["coverage80"]["value"] == 1.0


def test_partial_day_known_answer() -> None:
    y = np.array([6.0])
    q = np.array([[10.0], [18.0], [20.0]])  # daily quantiles; half the day in stock
    sc = bt.row_scores(y, q, np.array([0.5]))  # scaled: 5, 9, 10
    assert sc["abs"][0] == pytest.approx(3.0) and sc["err"][0] == pytest.approx(3.0)
    assert sc["pin"][0] == pytest.approx(0.1 * 1 + 0.5 * 3 + 0.1 * 4)  # 2.0
    assert sc["cov"][0] == 1.0
    s = bt.summarise(np.array([0]), sc, np.ones(1, bool), with_ci=False)
    assert s["pinball"]["value"] == pytest.approx(2.0 / 18.0)
    assert s["wape"]["value"] == pytest.approx(0.5) and s["bias"]["value"] == pytest.approx(0.5)


# ---------- same rows and shares for every arm; shares from data up to the origin ----------


def test_scored_rows_and_shares_do_not_depend_on_the_arm() -> None:
    cube = _cube()
    panel = build_arrays(cube, _no_recovery())
    prof = bt.origin_profiles(cube, [ORIGIN])[ORIGIN]
    fold = bt.make_fold(cube, panel, ORIGIN, prof, "tune")
    targets = {"a": panel.target_a, "b": panel.target_b, "c": panel.target_c * 3}
    ys = {a: bt.row_scores(fold.truth, bt.forecast_rows(fold, t, "ma7"), fold.share)["y"]
          for a, t in targets.items()}  # fmt: skip
    assert all(np.array_equal(ys["a"], v) for v in ys.values())
    other = build_arrays(cube, _no_recovery())
    other.target_c[:] = 99.0  # a different target must not change the scored rows
    fold2 = bt.make_fold(cube, other, ORIGIN, prof, "tune")
    for k in ("series", "day", "truth", "share", "fully"):
        assert np.array_equal(getattr(fold, k), getattr(fold2, k))
    assert (fold.share[fold.fully] == 1.0).all() and (fold.share[~fold.fully] < 1.0).all()
    assert fold.day.min() == ORIGIN + 1 and fold.day.max() == ORIGIN + 7


def test_shares_and_baselines_use_only_data_up_to_the_origin() -> None:
    cube = _cube()
    panel = build_arrays(cube, _no_recovery())
    prof = bt.origin_profiles(cube, [ORIGIN])[ORIGIN]
    fold = bt.make_fold(cube, panel, ORIGIN, prof, "tune")
    q = {k: bt.forecast_rows(fold, panel.target_b, k) for k in bt.BASELINES}
    later = _cube()
    later.sales[:, ORIGIN + 1 :, :] *= 40  # every later sale
    prof2 = bt.origin_profiles(later, [ORIGIN])[ORIGIN]
    np.testing.assert_array_equal(prof, prof2)
    target = panel.target_b.copy()
    target[:, ORIGIN + 1 :] = 1e6  # every later target value
    for k in bt.BASELINES:
        np.testing.assert_array_equal(q[k], bt.forecast_rows(fold, target, k))
    later.stockout[:, ORIGIN + 1 :, :] = ~later.stockout[:, ORIGIN + 1 :, :]
    np.testing.assert_array_equal(prof, bt.origin_profiles(later, [ORIGIN])[ORIGIN])


def test_baseline_hand_values_and_ordered_quantiles() -> None:
    t = np.tile(np.arange(70, dtype=float), (2, 1))
    t[1, 66] = np.nan
    point, lo, hi = bt.baseline(t, 69, "ma7")
    assert point[0, 0] == pytest.approx(np.mean(np.arange(63, 70)))
    assert point[1, 0] == pytest.approx(np.mean([63, 64, 65, 67, 68, 69]))  # NaN skipped
    sn, _, _ = bt.baseline(t, 69, "snaive")
    assert sn[0].tolist() == [63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0]  # same weekday
    assert sn[1, 3] == pytest.approx(point[1, 0])  # NaN last week -> 7-day mean
    cube = _cube()
    panel = build_arrays(cube, _no_recovery())
    fold = bt.make_fold(cube, panel, ORIGIN, bt.origin_profiles(cube, [ORIGIN])[ORIGIN], "x")
    for k in bt.BASELINES:
        q = bt.forecast_rows(fold, panel.target_a, k)
        assert (q[0] <= q[1]).all() and (q[1] <= q[2]).all() and (q >= 0).all()
    assert lo.shape == hi.shape == (2,)


# ---------- end to end ----------


def test_backtest_baselines_end_to_end_reads_no_eval(project: Settings) -> None:
    _fixture(project)
    _final_with_gate(project, passed=True)
    run_recover(project, now=lambda: FIXED)
    a = run_baselines(project, now=lambda: FIXED)
    assert a["best_baseline"] in model_names()
    assert [f["role"] for f in a["folds"]] == ["tune", "compare", "compare", "compare"]
    assert len(a["per_fold"]["ma7_a"]) == 4
    assert "bias_test" in a and "Every fold" in render(a)
    _fixture(project, poison_eval=True)
    run_recover(project, now=lambda: FIXED)
    b = run_baselines(project, now=lambda: FIXED)
    for k in ("pooled_compare", "per_fold", "best_baseline", "bias_test", "scored_rows_and_shares"):
        assert a[k] == b[k], k
