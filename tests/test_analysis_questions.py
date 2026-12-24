from __future__ import annotations

from collections import Counter
from datetime import date

from freshcast.analysis.db import AnalysisDB
from freshcast.analysis.q2_holiday import package_vs_official
from freshcast.analysis.q7_sufficiency import tier
from freshcast.config import Settings
from tests.factory import Row, make_split_pair
from tests.marts_helpers import build, failed, validate_rows


def test_tier_boundaries() -> None:
    assert tier([10] * 18, 10, 18) == "sufficient"
    assert tier([10] * 9 + [9] * 9, 10, 18) == "partial"  # exactly half
    assert tier([10] * 8 + [0] * 10, 10, 18) == "insufficient"
    assert tier([20] * 17 + [19], 20, 18) == "partial"


def test_package_vs_official_in_train_window() -> None:
    d = package_vs_official(date(2024, 3, 28), date(2024, 6, 25))
    assert d["official_days_off_missing_from_package"] == ["2024-04-06", "2024-05-04", "2024-05-05"]
    assert d["package_days_not_official"] == []
    assert d["official_makeup_workdays_not_representable_in_package"] == [
        "2024-04-07", "2024-04-28", "2024-05-11"]  # fmt: skip


def _flags(row: Row, hours: set[int]) -> None:
    status = [1 if h in hours else 0 for h in range(24)]
    row["hours_sale"] = [0.0 if status[h] else 0.2 for h in range(24)]
    row["hours_stock_status"] = status
    row["sale_amount"] = round(sum(row["hours_sale"]), 6)
    row["stock_hour6_22_cnt"] = sum(status[6:22])


def test_q5_assigns_each_episode_one_drop_reason(project: Settings) -> None:
    train, evl = make_split_pair(n_stores=2, n_products=3, train_days=21, eval_days=2)
    first = train[0]["dt"]
    plan = {  # (store, product) -> {train day index: flagged hours}
        (0, 0): {5: {12, 13}},  # used
        (0, 1): {5: {7, 8}},  # window_before_6 (start 7 < 6 + 3)
        (0, 2): {5: {3, 4}},  # starts_outside_day
        (1, 0): {5: {10, 12}},  # 10 -> used; 12 -> pre_hours_not_instock (10 flagged)
        (1, 1): {0: {0}},  # left_censored (first train hour)
    }
    for r in train + evl:
        idx = (date.fromisoformat(r["dt"]) - date.fromisoformat(first)).days
        key = (r["store_id"], r["product_id"])
        if key == (1, 2):
            _flags(r, {15})  # flagged every day -> never a control day
        else:
            _flags(r, plan.get(key, {}).get(idx, set()) if r in train else set())
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)
    db = AnalysisDB(project.marts_db, "256MB", 1)
    try:
        counts: Counter[str] = Counter()
        for row in db.rows("q5_pre_stockout", k=3):
            counts[row["status"]] += int(row["n_episodes"])
    finally:
        db.close()
    assert counts == {
        "used": 2,
        "window_before_6": 1,
        "starts_outside_day": 1,
        "pre_hours_not_instock": 1,
        "left_censored": 1,
        "no_control_day": 21,
    }
