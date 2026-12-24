from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest

from freshcast.recovery import engine, fake, method3, methods, noise, select
from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.history import history_means
from freshcast.recovery.method3 import Pre3
from freshcast.recovery.state import HistoryState
from freshcast.recovery.windows import N_HOURS

H = N_HOURS


def _cube(n_s: int = 4, n_d: int = 30, seed: int = 0) -> Cube:
    rng = np.random.default_rng(seed)
    return Cube(
        series_ids=np.arange(n_s, dtype=np.int64) * 1000,
        store=np.arange(n_s, dtype=np.int64) % 2,
        category=np.arange(n_s, dtype=np.int64) % 2,
        demand_type=["smooth"] * n_s,
        dates=[date(2024, 3, 28) + timedelta(days=i) for i in range(n_d)],
        day_type=(np.arange(n_d) % 7 >= 5).astype(np.int8),
        sales=rng.gamma(1.0, 0.1, size=(n_s, n_d, H)),
        stockout=rng.random((n_s, n_d, H)) < 0.1,
        nos=np.zeros((n_s, n_d), dtype=bool),
        discount=np.zeros((n_s, n_d), dtype=np.int8),
        activity=np.zeros((n_s, n_d), dtype=np.int8),
    )


def _one_case(observed: Any, unavailable: Any) -> Cases:
    o = np.asarray(observed, dtype=float)[None, :]
    u = np.asarray(unavailable, dtype=bool)[None, :]
    return Cases("t", np.array([0]), np.array([0]), o.copy(), o, u, u.copy(), np.zeros(1))


# ---------- method 3 ----------


def test_method3_day_factor_closed_form() -> None:
    u = np.array([False] * 9 + [True] * 9)
    obs = np.where(u, 0.0, 0.2)  # visible sales Y = 1.8
    pre = Pre3(level=np.array([1.8]), profile=np.full((1, H), 1 / H, dtype=np.float32))
    est = method3.estimate(_one_case(obs, u), pre, kappa=0.2, c=0.1)
    mu_v = 1.8 * 9 / H  # 0.9 expected visible
    f = (0.2 + 1.8) / (0.2 + mu_v)
    assert est.hourly[0, 9] == pytest.approx(f * 1.8 / H)
    assert est.hourly[0, :9].tolist() == obs[:9].tolist()  # available hours unchanged


def test_method3_factor_is_one_without_visible_hours() -> None:
    u = np.ones(H, dtype=bool)
    pre = Pre3(level=np.array([3.6]), profile=np.full((1, H), 1 / H, dtype=np.float32))
    est = method3.estimate(_one_case(np.zeros(H), u), pre, kappa=0.5, c=0.1)
    assert est.hourly[0].sum() == pytest.approx(3.6)  # f = 1: history level only
    assert est.lo[0] <= est.point[0] <= est.hi[0]


def test_method3_rules_and_interval() -> None:
    rng = np.random.default_rng(2)
    u = rng.random((50, H)) < 0.4
    obs = np.where(u, 0.0, rng.gamma(1, 0.1, (50, H)))
    cases = Cases(
        "t",
        np.zeros(50, np.int64),
        np.zeros(50, np.int64),
        obs.copy(),
        obs,
        u,
        u.copy(),
        np.zeros(50),
    )
    pre = Pre3(level=rng.uniform(0.5, 3, 50), profile=np.full((50, H), 1 / H, dtype=np.float32))
    est = method3.estimate(cases, pre, kappa=0.3, c=0.1)
    assert (est.hourly >= obs - 1e-12).all()
    assert np.array_equal(est.hourly[~u], obs[~u])
    assert (est.lo <= est.point + 1e-12).all() and (est.point <= est.hi + 1e-12).all()
    assert (est.lo >= obs.sum(axis=1) - 1e-12).all()


# ---------- history state ----------


def test_visible_share_level_uses_partly_stocked_out_days() -> None:
    cube = _cube(n_s=1, n_d=11)
    cube.day_type[:] = 0
    cube.sales[:] = 1.0
    cube.stockout[:] = False
    cube.stockout[0, :, 9:] = True  # every day half stocked out: no fully in-stock day
    st = HistoryState(cube)
    for d in range(10):
        st.advance(d)
    vis = st.day_stats(10, k=1e-9, version="visible_share")
    # profile is uniform over visible hours (shrink to own), 9 visible hours/day of 1.0 each
    assert vis.level[0] == pytest.approx(9 / vis.profile[0, :9].sum(), rel=1e-6)
    full = st.day_stats(10, k=1.0, version="full_days")
    assert full.level[0] == 0.0  # the full-days history has nothing to learn from


def test_state_is_as_of() -> None:
    cube = _cube()
    a = HistoryState(cube)
    for d in range(15):
        a.advance(d)
    base = a.day_stats(15, 300.0)
    cube.sales[:, 15:, :] *= 1000  # day 15 and later must not matter
    b = HistoryState(cube)
    for d in range(15):
        b.advance(d)
    other = b.day_stats(15, 300.0)
    assert np.allclose(base.level, other.level) and np.allclose(base.profile, other.profile)
    with pytest.raises(ValueError):
        b.day_stats(14, 300.0)


# ---------- method 4 features: no hidden hours, no later days ----------


def test_lgbm_features_ignore_hidden_hours_and_later_days() -> None:
    cube = _cube(n_s=6, n_d=30, seed=4)
    cube.stockout[:, 20:, :] = False
    days = [25]  # one case day: its hidden hours must not reach its own features
    cases = fake.build_test_b(cube, days, donor_days=list(range(5, 15)))
    hist = history_means(cube, set(range(30)))
    out1 = engine.run_pass(cube, hist, {"B": cases}, None, (300.0,), 300.0)

    cube2 = _cube(n_s=6, n_d=30, seed=4)
    cube2.stockout[:, 20:, :] = False
    for i in range(len(cases.series)):  # hidden hours of the case day itself
        s, d = cases.series[i], cases.day[i]
        cube2.sales[s, d][cases.unavailable[i]] *= 1000
    cube2.sales[:, 26:, :] *= 1000  # every later day
    cases.true[:] = 999.0
    hist2 = history_means(cube2, set(range(30)))
    out2 = engine.run_pass(cube2, hist2, {"B": cases}, None, (300.0,), 300.0)
    np.testing.assert_array_equal(out1.rows["B"].X, out2.rows["B"].X)
    p1, p2 = out1.pre3["B"]["visible_share"][300.0], out2.pre3["B"]["visible_share"][300.0]
    np.testing.assert_allclose(p1.level, p2.level)


# ---------- missed-demand estimate ----------


def test_missed_estimate_uses_last_available_hour_only() -> None:
    u = np.array([False] * 10 + [True] * 8)
    obs = np.where(u, 0.0, 0.1)
    obs[9] = 0.05  # partial sale in the run-out hour
    cases = _one_case(obs, u)
    expected = np.full((1, H), 0.2)
    est = methods.Estimates(
        "x",
        obs[None, :],
        obs[None, :].sum(1),
        obs[None, :].sum(1),
        obs[None, :].sum(1),
        expected=expected,
    )
    assert methods.missed_estimate(cases, est)[0] == pytest.approx(0.15)
    morning = _one_case(np.zeros(H), np.array([True] * 4 + [False] * 14))
    assert methods.missed_estimate(morning, est)[0] == 0.0  # no hour before the gap


# ---------- noise floor and sensitivity helpers ----------


def test_noise_floor_shrinks_with_smaller_items() -> None:
    t = np.full(500, 2.0)
    f = noise.noise_floor(t, (0.01, 0.1, 1.0), draws=20)
    assert f["0.01"] < f["0.1"] < f["1.0"]
    assert noise.noise_floor(t, (0.1,), draws=20) == noise.noise_floor(t, (0.1,), draws=20)


def test_trailing_expected_and_runout_shift() -> None:
    cube = _cube(n_s=50, n_d=40, seed=9)
    e = fake.trailing_expected(cube, 7)
    assert np.isnan(e[:, 0]).all()
    assert e[0, 10] == pytest.approx(cube.sales[0, 3:10, :].sum() / 7)
    cube.stockout[:] = False
    base = fake.RFit(mu=0.5, sigma=0.4, ks_expected=0.0, n_days=0)
    days = list(range(10, 40))
    for target in (0.3, 0.45):
        fit = fake.shift_for_runout_share(cube, e, days, base, target)
        z = fake.draw_z(cube.series_ids, 40)
        _, sell = fake.build_test_a(cube, e, z, fit, days)
        assert abs(sell["sold_out"].mean() - target) < 0.08


# ---------- selection rule ----------


def _summary(spec: dict[str, tuple[float, float, float, float, float, float]]) -> dict[str, Any]:
    """spec: method -> (wape_A, bias_A, cov_A, wape_B, bias_B, cov_B)."""
    out = {}
    for m, (wa, ba, ca, wb, bb, cb) in spec.items():
        diff = {
            t: {
                "value": w - spec["2"][i],
                "ci95_lo": w - spec["2"][i] - 0.01,
                "ci95_hi": w - spec["2"][i] + 0.01,
            }
            for t, w, i in (("A", wa, 0), ("B", wb, 3))
        }
        out[m] = {
            "A": {"wape": {"value": wa}, "bias": {"value": ba}, "coverage80": {"value": ca}},
            "B": {"wape": {"value": wb}, "bias": {"value": bb}, "coverage80": {"value": cb}},
            "diff_vs_2": diff,
        }
    return out


def _pairs(summary: dict[str, Any]) -> dict[str, Any]:
    w = {m: s["A"]["wape"]["value"] for m, s in summary.items()}
    return {
        f"{a}-{b}": {
            "value": w[a] - w[b],
            "ci95_lo": w[a] - w[b] - 0.01,
            "ci95_hi": w[a] - w[b] + 0.01,
        }
        for a in w
        for b in w
        if a != b
    }


def test_selection_prefers_simplest_method_meeting_all_targets() -> None:
    s = _summary(
        {
            "1": (1, -1, 0.2, 1, -1, 0.3),
            "2": (0.5, -0.07, 0.78, 0.5, 0.1, 0.82),
            "3": (0.45, 0.02, 0.8, 0.45, 0.03, 0.8),
            "4": (0.44, 0.01, 0.8, 0.44, 0.0, 0.8),
        }
    )
    out = select.select(s, _pairs(s))
    assert out["path"] == "all_targets_met"
    assert out["selected"] == "3"  # 4 is only 2% better than 3: not clearly better


def test_selection_fallbacks() -> None:
    s = _summary(
        {
            "1": (1, -1, 0.2, 1, -1, 0.3),
            "2": (0.5, -0.07, 0.7, 0.5, 0.1, 0.9),
            "3": (0.48, 0.04, 0.7, 0.49, 0.08, 0.9),
            "4": (0.40, -0.09, 0.7, 0.4, 0.1, 0.9),
        }
    )
    out = select.select(s, _pairs(s))
    assert out["path"] == "fallback_bias_within_5pct" and out["selected"] == "3"
    s2 = _summary(
        {
            "1": (1, -1, 0.2, 1, -1, 0.3),
            "2": (0.5, -0.07, 0.7, 0.5, 0.1, 0.9),
            "3": (0.49, -0.08, 0.7, 0.49, 0.08, 0.9),
            "4": (0.40, -0.09, 0.7, 0.4, 0.1, 0.9),
        }
    )
    out2 = select.select(s2, _pairs(s2))
    assert out2["path"] == "fallback_lowest_wape" and out2["selected"] == "4"
    assert out2["targets"]["4"]["missed"]  # missed targets are recorded
