from __future__ import annotations

from collections import Counter
from datetime import date

import numpy as np

from freshcast.analysis.db import AnalysisDB
from freshcast.analysis.q5_null import q5_ratios, run_null, simulate_days
from freshcast.analysis.q5_pre_stockout import verdict
from freshcast.config import Settings
from tests.factory import Row, make_split_pair
from tests.marts_helpers import build, failed, validate_rows

PROFILE = np.ones(17)


def test_simulation_is_repeatable() -> None:
    a = simulate_days(5.0, PROFILE, 50, 20, 1.5, "start_empty", seed=3)
    b = simulate_days(5.0, PROFILE, 50, 20, 1.5, "start_empty", seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_more_stock_means_fewer_stockouts() -> None:
    rates = [
        float(simulate_days(5.0, PROFILE, 300, 30, hi, "start_empty", seed=1)[1].mean())
        for hi in (0.8, 1.5, 3.0, 6.0)
    ]
    assert rates == sorted(rates, reverse=True)
    assert rates[0] > rates[-1]


def test_selection_alone_inflates_pre_stockout_ratio_at_low_scale() -> None:
    sales, flags = simulate_days(2.0, PROFILE, 2000, 60, 2.0, "start_empty", seed=5)
    r3, n3, _, ng = q5_ratios(sales, flags)
    assert n3 > 1000 and ng > 100
    assert r3 > 1.5  # no demand link exists, yet the raw ratio is well above 1


def test_start_empty_flags_never_carry_sales() -> None:
    out = run_null(PROFILE, 0.2, n_series=200, n_days=30, scales=(5,))
    by_mode = {r["flag_mode"]: r for r in out}
    assert by_mode["start_empty"]["share_flagged_hours_with_sale"] == 0.0
    assert by_mode["runs_out_in_hour"]["share_flagged_hours_with_sale"] > 0.0
    for r in out:
        assert abs(r["daytime_stockout_rate"] - 0.2) < 0.05


def test_verdict_rule() -> None:
    nulls = [0.9, 1.2, 1.8]
    assert verdict(1.9, 2.1, nulls) == "beyond_selection"
    assert verdict(0.5, 0.8, nulls) == "below_selection"
    assert verdict(1.5, 1.7, nulls) == "not_separable_from_selection"


def _flags(row: Row, hours: set[int]) -> None:
    status = [1 if h in hours else 0 for h in range(24)]
    row["hours_sale"] = [0.0 if status[h] else 0.2 for h in range(24)]
    row["hours_stock_status"] = status
    row["sale_amount"] = round(sum(row["hours_sale"]), 6)
    row["stock_hour6_22_cnt"] = sum(status[6:22])


def test_gap_assigns_each_episode_one_status(project: Settings) -> None:
    train, evl = make_split_pair(n_stores=2, n_products=2, train_days=15, eval_days=2)
    first = date.fromisoformat(train[0]["dt"])
    plan = {
        (0, 0): {4: {15, 16}},  # used (first daytime stockout, starts 15:00)
        (0, 1): {4: {10, 15}},  # 10 -> starts_outside_window; 15 -> earlier_stockout
        (1, 0): {0: {0}},  # left_censored
    }
    for r in train + evl:
        key = (r["store_id"], r["product_id"])
        idx = (date.fromisoformat(r["dt"]) - first).days
        if key == (1, 1):
            _flags(r, {18})  # every day -> no control day
        else:
            _flags(r, plan.get(key, {}).get(idx, set()) if r in train else set())
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)
    db = AnalysisDB(project.marts_db, "256MB", 1)
    try:
        counts: Counter[str] = Counter()
        for row in db.rows("q5_gap", min_start=14, early=[6, 7, 8, 9]):
            counts[row["status"]] += int(row["n_episodes"])
    finally:
        db.close()
    assert counts == {
        "used": 1,
        "starts_outside_window": 1,
        "earlier_stockout": 1,
        "left_censored": 1,
        "no_control_day": 15,
    }
