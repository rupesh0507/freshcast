"""Method 4b (ADR 0003): all-days training cases, weights, hazard features, checks, simulated C
and the new selection rule."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest

from freshcast.recovery import engine, fake, hazard, lgbm, select
from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases, RFit
from freshcast.recovery.history import history_means
from freshcast.recovery.windows import N_HOURS

H = N_HOURS


def _cube(n_s: int = 4, n_d: int = 20, seed: int = 0) -> Cube:
    rng = np.random.default_rng(seed)
    return Cube(
        series_ids=np.arange(n_s, dtype=np.int64) * 1000,
        store=np.arange(n_s, dtype=np.int64) % 2,
        category=np.arange(n_s, dtype=np.int64) % 2,
        demand_type=["smooth"] * n_s,
        dates=[date(2024, 3, 28) + timedelta(days=i) for i in range(n_d)],
        day_type=(np.arange(n_d) % 7 >= 5).astype(np.int8),
        sales=rng.gamma(2.0, 0.1, size=(n_s, n_d, H)),
        stockout=np.zeros((n_s, n_d, H), dtype=bool),
        nos=np.zeros((n_s, n_d), dtype=bool),
        discount=np.zeros((n_s, n_d), dtype=np.int8),
        activity=np.zeros((n_s, n_d), dtype=np.int8),
    )


def _case(unavailable: list[bool], scored: list[bool] | None = None) -> Cases:
    u = np.asarray(unavailable, dtype=bool)[None, :]
    sc = u.copy() if scored is None else np.asarray(scored, dtype=bool)[None, :]
    z = np.zeros((1, H))
    return Cases("t", np.array([0]), np.array([0]), z, z, u, sc)


# ---------- all-days training cases ----------


def test_all_days_a_never_targets_flagged_hours_and_shows_only_the_fake_gap() -> None:
    cube = _cube(n_s=1, n_d=3)
    cube.sales[:] = 1.0
    cube.stockout[0, 1, 14:] = True  # real stockout from index 14 on day 1
    cube.stockout[0, 2, 3:] = True  # real stockout from index 3 on day 2
    expected = np.full((1, 3), float(H))
    z = np.zeros((1, 3))
    fit = RFit(mu=np.log(10.5 / H), sigma=0.1, ks_expected=0.0, n_days=0)  # stock 10.5
    full, _ = fake.build_test_a(cube, expected, z, fit, [0, 1, 2])
    every, _ = fake.build_test_a(cube, expected, z, fit, [0, 1, 2], all_days=True)
    assert full.day.tolist() == [0]  # only the fully in-stock day
    assert every.day.tolist() == [0, 1]  # day 2 sold out for real before the fake run-out
    assert every.counts["real_stockout_before_fake_runout"] == 1
    day1 = every.unavailable[1]
    assert day1.tolist() == [i > 10 for i in range(H)]  # the fake gap only, never real flags
    assert every.scored[1].tolist() == [10 < i < 14 for i in range(H)]
    assert not (every.scored & cube.stockout[every.series, every.day]).any()


def test_all_days_b_needs_every_visible_hour_really_in_stock() -> None:
    cube = _cube(n_s=2, n_d=3)
    cube.category[:] = 0
    cube.day_type[:] = 0
    cube.stockout[1, 0, :4] = True  # donor: morning gap (indices 0-3) on day 0
    cube.stockout[0, 1, 10:] = True  # day 1: real stockout from 10, a visible hour -> dropped
    cube.stockout[0, 2, 2:] = True  # day 2: real stockout from 2, visible hours 4+ flagged
    cases = fake.build_test_b(cube, [1, 2], [0], all_days=True)
    assert cases.counts["visible_hour_really_flagged"] == 2  # series 0 days 1 and 2
    assert not (cases.scored & cube.stockout[cases.series, cases.day]).any()
    assert (cases.unavailable == cube.stockout[1, 0][None, :]).all()  # only the donor mask


def test_4b_features_do_not_reveal_a_later_sellout() -> None:
    def rows_for(sold_out: bool) -> Any:
        cube = _cube(n_s=3, n_d=20, seed=3)
        cube.sales[:, 15, :] = 0.5
        if sold_out:
            cube.stockout[:, 15, 14:] = True
            cube.sales[:, 15, 14:] = 0.0
        hist = history_means(cube, set(range(20)))
        expected = np.full((3, 20), 0.5 * H)
        fit = RFit(mu=np.log(5.25 / (0.5 * H)), sigma=0.05, ks_expected=0.0, n_days=0)
        cases, _ = fake.build_test_a(cube, expected, np.zeros((3, 20)), fit, [15], all_days=True)
        out = engine.run_pass(cube, hist, {}, {"t": cases}, (300.0,), 300.0)
        return cases, out.train_rows["t"]

    c_in, r_in = rows_for(False)
    c_out, r_out = rows_for(True)
    assert np.array_equal(c_in.unavailable, c_out.unavailable)
    assert c_out.scored.sum() < c_in.scored.sum()  # fewer targets, never flagged hours
    keep = c_out.scored[r_in.case, r_in.hour]  # the in-stock target rows both share
    np.testing.assert_array_equal(r_in.X[keep], r_out.X)


# ---------- weights ----------


def test_weight_counts_from_first_hidden_to_max_of_target_and_last_visible() -> None:
    q = 0.9  # constant hazard 0.1 per hour
    cl = np.cumsum(np.full((1, 1, H), np.log(q)), axis=2).astype(np.float32)
    evening = _case([i >= 10 for i in range(H)])
    w = hazard.target_weights(evening, cl)
    assert w[0, 12] == pytest.approx(1 / q**3, rel=1e-5)  # hours 10, 11, 12
    assert np.isnan(w[0, 5])
    morning = _case([i < 4 for i in range(H)])
    wm = hazard.target_weights(morning, cl)
    assert wm[0, 0] == pytest.approx(1 / q**H, rel=1e-5)  # covers the later visible hours too
    assert wm[0, 3] == pytest.approx(wm[0, 0])
    gaps = _case([2 <= i < 5 or 12 <= i < 15 for i in range(H)])
    wg = hazard.target_weights(gaps, cl)
    assert wg[0, 3] == pytest.approx(1 / q ** (17 - 2 + 1), rel=1e-5)  # last visible = 17
    partial = _case(
        [i >= 10 for i in range(H)], [10 <= i < 13 for i in range(H)]
    )  # later hidden hours really flagged: incomplete case
    wp = hazard.target_weights(partial, cl)
    assert np.isnan(hazard.complete_case_weight(partial, wp)[0])
    assert hazard.complete_case_weight(evening, w)[0] == pytest.approx(1 / q**8, rel=1e-5)


def test_hazard_features_use_sales_before_the_hour_only() -> None:
    cube = _cube(n_s=3, n_d=6, seed=5)
    hist = history_means(cube, set(range(6)))
    tau = fake.first_stockout(cube)
    past = np.zeros((3, H))
    n = np.full(3, 2.0)
    x1 = hazard._day_features(cube, hist, tau, 4, past, n)
    cube.sales[:, 4, 9:] *= 100  # hour index 9 and later
    x2 = hazard._day_features(cube, hist, tau, 4, past, n)
    np.testing.assert_array_equal(x1[:, :10], x2[:, :10])  # hours <= 9 unchanged
    assert not np.array_equal(x1[:, 10:], x2[:, 10:])


def test_first_stockout_marks_nos_and_hour_five() -> None:
    cube = _cube(n_s=2, n_d=2)
    cube.stockout[0, 0, 0] = True
    cube.nos[1, 1] = True
    tau = fake.first_stockout(cube)
    assert tau.tolist() == [[0, H], [H, -1]]


def test_checks_stop_when_weighting_worsens_the_mix() -> None:
    cube = _cube(n_s=40, n_d=20, seed=8)
    hist = history_means(cube, set(range(20)))
    rng = np.random.default_rng(1)
    for s in range(40):
        if s % 2:
            cube.stockout[s, 14:, 8 + rng.integers(0, 6) :] = True  # category 1 sells out
    tau = fake.first_stockout(cube)
    days = list(range(14, 20))
    empty = np.full((1, H), np.nan)
    flat = np.zeros((40, 20, H), dtype=np.float32)  # weight 1 everywhere = unweighted
    ok = hazard.checks(cube, hist, tau, flat, days, 10.0, empty, empty)
    assert ok["passed"] and not ok["covariates_worse_after_weighting"]
    bad = flat.copy()
    bad[cube.category == 0] = -np.arange(1, H + 1, dtype=np.float32) * 0.3  # up-weights cat 0
    worse = hazard.checks(cube, hist, tau, bad, days, 1e9, empty, empty)
    assert not worse["passed"] and "category_tvd" in worse["covariates_worse_after_weighting"]
    assert len(worse["calibration_by_decile"]) == 10


def test_weighted_quantile() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert lgbm.weighted_quantile(x, np.ones(4), (0.5,))[0] == pytest.approx(2.5)
    heavy = lgbm.weighted_quantile(x, np.array([1.0, 1.0, 1.0, 97.0]), (0.5,))[0]
    assert heavy > 3.9


# ---------- simulated C ----------


def test_simulated_c_hides_hours_ending_three_hours_before_the_fake_stockout() -> None:
    u = np.zeros((2, H), dtype=bool)
    u[0, 10:] = True  # first hidden hour 10 -> hide indices 0..6
    u[1, 3:] = True  # first hidden hour 3 < 4: excluded, as in Check C
    obs = np.where(u, 0.0, 1.0)
    a = Cases("A", np.array([0, 1]), np.array([5, 5]), np.ones((2, H)), obs, u, u.copy())
    sc = fake.simulated_check_c(a)
    assert len(sc.series) == 1
    assert sc.scored[0].tolist() == [i <= 6 for i in range(H)]
    assert sc.unavailable[0].tolist() == [i <= 6 or i >= 10 for i in range(H)]
    assert sc.observed[0, :7].sum() == 0 and sc.observed[0, 7:10].tolist() == [1.0] * 3


# ---------- new selection rule ----------


def _summary(spec: dict[str, tuple[float, float, float, float]]) -> dict[str, Any]:
    """method -> (wape_A, bias_A, diff_vs_2 CI upper A, same for B)."""
    out = {}
    for m, (wa, ba, ua, ub) in spec.items():
        out[m] = {
            "A": {"wape": {"value": wa}, "bias": {"value": ba}, "coverage80": {"value": 0.8}},
            "B": {"wape": {"value": wa}, "bias": {"value": 0.0}, "coverage80": {"value": 0.8}},
            "diff_vs_2": {
                "A": {"value": ua - 0.01, "ci95_lo": ua - 0.02, "ci95_hi": ua},
                "B": {"value": ub - 0.01, "ci95_lo": ub - 0.02, "ci95_hi": ub},
            },
        }
    return out


def _pair(v: float, hi: float) -> dict[str, Any]:
    return {"4b-3": {"value": v, "ci95_lo": v - 0.01, "ci95_hi": hi}}


def test_v2_both_pass_keeps_3_unless_4b_clearly_better() -> None:
    s = _summary({"3": (0.49, -0.02, -0.01, -0.01), "4b": (0.47, 0.01, -0.02, -0.02)})
    gap = {"3": 0.02, "4b": -0.03}
    out = select.select_v2(s, _pair(-0.02, -0.01), gap)
    assert out["path"] == "both_pass" and out["selected"] == "3"  # only 4% better
    s["4b"]["A"]["wape"]["value"] = 0.46  # 6.1% better, CI < 0
    assert select.select_v2(s, _pair(-0.03, -0.02), gap)["selected"] == "4b"
    assert select.select_v2(s, _pair(-0.03, 0.001), gap)["selected"] == "3"  # CI includes 0


def test_v2_one_passes_smaller_gap_and_stop() -> None:
    s = _summary({"3": (0.49, -0.02, -0.01, -0.01), "4b": (0.47, 0.01, -0.02, -0.02)})
    out = select.select_v2(s, _pair(-0.02, -0.01), {"3": 0.08, "4b": -0.03})
    assert out["path"] == "one_passes" and out["selected"] == "4b"
    out = select.select_v2(s, _pair(-0.02, -0.01), {"3": 0.08, "4b": -0.06})
    assert out["path"] == "smaller_c_gap" and out["selected"] == "4b"
    assert not out["checks"]["3"]["c_gap_within_5_points"]
    s["4b"]["A"]["bias"]["value"] = 0.07  # 4b fails b)
    out = select.select_v2(s, _pair(-0.02, -0.01), {"3": 0.08, "4b": -0.01})
    assert out["path"] == "smaller_c_gap" and out["selected"] == "3"
    s["3"]["diff_vs_2"]["B"]["ci95_hi"] = 0.001  # 3 fails a)
    out = select.select_v2(s, _pair(-0.02, -0.01), {"3": 0.0, "4b": 0.0})
    assert out["path"] == "stop_none_pass_a_and_b" and out["selected"] is None
