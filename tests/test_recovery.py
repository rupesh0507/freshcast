from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest

from freshcast.config import Settings
from freshcast.recovery import fake, methods, metrics
from freshcast.recovery.cube import Cube
from freshcast.recovery.evaluate import run_evaluation
from freshcast.recovery.fake import Cases, RFit
from freshcast.recovery.history import history_means
from freshcast.recovery.report import render
from freshcast.recovery.windows import N_HOURS, window_days
from freshcast.recovery.windows import TestWindowError as WindowGuardError
from tests.factory import make_split_pair
from tests.marts_helpers import build, failed, validate_rows

FIXED = datetime(2026, 1, 1, tzinfo=UTC)
TIMING_KEYS = {
    "run_at_utc",
    "runtime_seconds",
    "peak_rss_mb",
    "code",
    "train_seconds_chosen",
    "peak_rss_mb_during_training",
    "fit_seconds",
}  # wall-clock values, not results
H = N_HOURS


# ---------- depletion (Test A) ----------


def test_depletion_hand_cases() -> None:
    true = np.array([[1.0] * H, [1.0] * H, [0.0, 2.0] + [0.0] * (H - 2)])
    stock = np.array([2.5, 100.0, 2.0])
    runout, observed = fake.depletion(true, stock)
    assert runout.tolist() == [2, -1, 1]
    assert observed[0, :2].tolist() == [1.0, 1.0]
    assert observed[0, 2] == pytest.approx(0.5)  # partial sale in the run-out hour
    assert observed[0, 3:].sum() == 0.0
    assert np.array_equal(observed[1], true[1])  # never ran out: untouched
    assert observed[2, 1] == pytest.approx(2.0) and observed[2, 2:].sum() == 0.0


def test_busy_day_sells_out_slow_day_with_same_stock_does_not() -> None:
    busy = np.full(H, 0.5)
    slow = np.full(H, 0.1)
    runout, _ = fake.depletion(np.stack([busy, slow]), np.array([3.0, 3.0]))
    assert runout[0] >= 0  # 0.5 per hour exhausts 3.0 by hour index 5
    assert runout[1] == -1  # 0.1 x 18 = 1.8 never reaches 3.0


def test_r_does_not_depend_on_the_days_sales() -> None:
    ids = np.array([5, 7, 9], dtype=np.int64)
    z = fake.draw_z(ids, 10)
    z_alone = fake.draw_z(np.array([7], dtype=np.int64), 10)
    assert np.array_equal(z[1], z_alone[0])  # seeded by series id only, not by data or order
    fit = RFit(mu=0.1, sigma=0.4, ks_expected=0.0, n_days=1)
    e = np.array([2.0, 3.0, 4.0])
    s1 = fake.stock_level(e, z[:, 3], fit)
    assert np.allclose(s1, np.exp(0.1 + 0.4 * z[:, 3]) * e)  # no sales argument exists


def _toy_cube(n_s: int = 3, n_d: int = 20, seed: int = 0) -> Cube:
    rng = np.random.default_rng(seed)
    sales = rng.gamma(1.0, 0.1, size=(n_s, n_d, H))
    stockout = rng.random((n_s, n_d, H)) < 0.15
    return Cube(
        series_ids=np.arange(n_s, dtype=np.int64) * 1000,
        store=np.arange(n_s, dtype=np.int64),
        category=np.zeros(n_s, dtype=np.int64),
        demand_type=["smooth"] * n_s,
        dates=[datetime(2024, 3, 28).date()] * n_d,
        day_type=(np.arange(n_d) % 3 == 0).astype(np.int8),
        sales=sales,
        stockout=stockout,
        nos=np.zeros((n_s, n_d), dtype=bool),
        discount=np.zeros((n_s, n_d), dtype=np.int8),
        activity=np.zeros((n_s, n_d), dtype=np.int8),
    )


def test_expected_day_demand_uses_only_earlier_days() -> None:
    cube = _toy_cube()
    d = 12
    base = history_means(cube, {d})
    cube.sales[:, d:, :] *= 1000.0  # change day d and every later day
    after = history_means(cube, {d})
    assert np.allclose(base.expected_day[:, d], after.expected_day[:, d])
    assert np.allclose(base.hourly[d], after.hourly[d])


# ---------- distributions ----------


def test_ks_hand_case() -> None:
    assert fake.ks(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])) == pytest.approx(1.0)
    assert fake.ks(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.0)


def test_expected_start_probs_match_simulation() -> None:
    rng = np.random.default_rng(3)
    true = rng.gamma(1.0, 0.2, size=(400, H))
    e = true.sum(axis=1) * rng.uniform(0.8, 1.2, 400)
    with np.errstate(divide="ignore"):
        log_ratio = np.log(np.cumsum(true, axis=1) / e[:, None])
    probs, _ = fake.expected_start_probs(log_ratio, mu=-0.4, sigma=0.4)
    counts = np.zeros(H - 1)
    for _ in range(60):
        r = np.exp(-0.4 + 0.4 * rng.standard_normal(400))
        runout, _ = fake.depletion(true, r * e)
        ok = (runout >= 0) & (runout < H - 1)
        counts += np.bincount(runout[ok] + 1, minlength=H)[1:]
    assert fake.ks(probs, counts) < 0.03


# ---------- Test B and Check C ----------


@pytest.mark.parametrize(
    ("hours", "label"),
    [
        (range(H), "all_day"),
        (range(0, 4), "morning"),
        (range(10, H), "evening"),
        (range(5, 8), "midday"),
        ([2, 3, 9, 10], "multiple_gaps"),
    ],
)
def test_classify_pattern(hours: Any, label: str) -> None:
    mask = np.zeros(H, dtype=bool)
    mask[list(hours)] = True
    assert fake.classify_pattern(mask) == label


def test_morning_gap_keeps_later_sales_visible() -> None:
    cube = _toy_cube(n_s=2, n_d=20)
    cube.stockout[:, :, :] = False
    cube.stockout[0, 2, 0:4] = True  # a real morning stockout on a donor day
    cases = fake.build_test_b(cube, days=[15, 16], donor_days=[2])
    assert len(cases.series) > 0
    for i in range(len(cases.series)):
        m = cases.unavailable[i]
        assert m[:4].all() and not m[4:].any()
        assert np.array_equal(cases.observed[i][4:], cases.true[i][4:])  # later sales shown
        assert cases.observed[i][:4].sum() == 0.0


def test_check_c_hides_hours_ending_three_hours_before_stockout() -> None:
    cube = _toy_cube(n_s=1, n_d=20)
    cube.stockout[:, :, :] = False
    cube.stockout[0, 15, 6:] = True  # first stockout at index 6 (hour 11)
    cases = fake.build_check_c(cube, days=[15])
    assert cases.scored[0].nonzero()[0].tolist() == [0, 1, 2]  # hours 5-7 end by 08:00
    assert not cases.scored[0][3:].any()


# ---------- methods and rules ----------


def _cases_from(cube: Cube, days: list[int]) -> Cases:
    return fake.build_test_b(cube, days=days, donor_days=list(range(0, 10)))


def test_estimate_rules_hold() -> None:
    cube = _toy_cube(n_s=4, n_d=40, seed=5)
    cube.stockout[:, 25:, :] = False
    days = [30, 31, 32]
    cases = _cases_from(cube, days)
    hist = history_means(cube, set(days))
    for est in (methods.method_1(cases), methods.method_2(cube, hist, cases)):
        avail = ~cases.unavailable
        assert np.array_equal(est.hourly[avail], cases.observed[avail])  # unchanged
        assert (est.hourly >= cases.observed - 1e-12).all()  # never below observed
        assert (est.lo <= est.point + 1e-12).all() and (est.point <= est.hi + 1e-12).all()
        assert (est.lo >= cases.observed.sum(axis=1) - 1e-12).all()


def test_method_2_ignores_hidden_truth_and_future_days() -> None:
    cube = _toy_cube(n_s=4, n_d=40, seed=6)
    cube.stockout[:, 25:, :] = False
    days = [30]
    cases = _cases_from(cube, days)
    hist = history_means(cube, set(days))
    a = methods.method_2(cube, hist, cases)
    cases.true[:] = 999.0  # the hidden truth must not reach the method
    cube.sales[:, 31:, :] *= 1000.0  # neither may later days
    hist2 = history_means(cube, set(days))
    b = methods.method_2(cube, hist2, cases)
    assert np.allclose(a.hourly, b.hourly) and np.allclose(a.lo, b.lo) and np.allclose(a.hi, b.hi)


# ---------- metrics ----------


def test_metrics_hand_case() -> None:
    cube = _toy_cube(n_s=2, n_d=5)
    true = np.zeros((2, H))
    true[:, 10] = [2.0, 4.0]
    scored = np.zeros((2, H), dtype=bool)
    scored[:, 10] = True
    cases = Cases("t", np.array([0, 1]), np.array([3, 3]), true, np.zeros((2, H)), scored,
                  scored.copy())  # fmt: skip
    hourly = np.zeros((2, H))
    hourly[:, 10] = [3.0, 3.0]  # errors +1 and -1
    est = methods.Estimates("x", hourly, hourly.sum(1), np.array([2.5, 3.5]), np.array([3.5, 5.0]))
    sc = metrics.case_scores(cases, est)
    s = metrics.summarise(cube, cases, sc)
    assert s["wape"]["value"] == pytest.approx(2 / 6)
    assert s["bias"]["value"] == pytest.approx(0.0)
    assert s["coverage80"]["value"] == pytest.approx(0.5)  # 2 outside [2.5, 3.5]; 4 inside


# ---------- guards and end-to-end on fixtures ----------


def test_test_window_is_guarded() -> None:
    dates = [datetime(2024, 6, 15).date()]
    with pytest.raises(WindowGuardError):
        window_days("test", dates)
    assert window_days("test", dates, final=True) == [0]


def _fixture(project: Settings) -> None:
    train, evl = make_split_pair(n_stores=3, n_products=2, train_days=90, eval_days=7)
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)


def _close(a: Any, b: Any, path: str = "") -> None:
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            if k not in TIMING_KEYS:
                _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for x, y in zip(a, b, strict=True):
            _close(x, y, path)
    elif isinstance(a, float):
        assert (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9, (path, a, b)
    else:
        assert a == b, (path, a, b)


def test_evaluate_recovery_end_to_end_and_repeatable(project: Settings) -> None:
    _fixture(project)
    a = run_evaluation(project, now=lambda: FIXED)
    assert a["window"] == "tune"
    assert a["results"]["A"]["counts"]["candidate_days"] >= 0
    assert {"1", "2", "3", "3f", "4"} <= set(a["results"]["B"]["methods"])
    assert a["selection_first_rule"]["selected"] in {"1", "2", "3", "4"}
    assert a["selection"]["selected"] in {"3", "4b", None}
    assert a["selection"]["sim_c_version"] == "SC30"
    assert set(a["sim_c"]) == {"SC", "SC30", "SC45"}
    assert "passed" in a["weight_checks"]
    if a["weight_checks"]["passed"]:
        assert {"4b", "4bu"} <= set(a["results"]["A"]["methods"])
    else:
        assert a["selection"]["path"] == "stop_weight_checks_failed"
    assert "missed_estimate" not in a["results"]["A"]
    assert "Check C" in render(a)
    b = run_evaluation(project, now=lambda: FIXED)
    _close(a, b)


def test_evaluate_trains_4b_when_weight_checks_pass(
    project: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tiny fixture fails the balance check (STOP path above); force a pass to run the
    weighted and unweighted 4b training, scoring and selection end to end."""
    from freshcast.recovery import hazard

    real = hazard.checks

    def passing(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = real(*args, **kwargs)
        out["passed"] = True
        return out

    monkeypatch.setattr(hazard, "checks", passing)
    _fixture(project)
    a = run_evaluation(project, now=lambda: FIXED)
    assert {"4b", "4bu"} <= set(a["results"]["A"]["methods"])
    assert {"4b", "4bu"} <= set(a["results"]["C"]["methods"])
    assert set(a["lightgbm"]) == {"4", "4b", "4bu"}
    assert a["selection"]["path"] != "stop_weight_checks_failed"
    assert "4b-3" in a["results"]["A"]["pairs"]
    assert "4b" in a["sim_c"]["SC30"]["c_gap"]
    assert "Method 4b training weights" in render(a)


def test_evaluate_refuses_test_window_and_unbuilt_methods(project: Settings) -> None:
    _fixture(project)
    with pytest.raises(WindowGuardError):
        run_evaluation(project, window="test")
    with pytest.raises(WindowGuardError):
        run_evaluation(project, final=True)
    with pytest.raises(ValueError, match="unknown methods"):
        run_evaluation(project, wanted=("5",))
