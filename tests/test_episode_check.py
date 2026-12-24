from __future__ import annotations

import random
from datetime import date

from freshcast.analysis.episode_check import check_episodes, episodes_for_series
from freshcast.config import Settings
from tests.factory import make_split_pair
from tests.marts_helpers import build, failed, validate_rows


def _flags(row: dict, hours: set[int]) -> None:  # type: ignore[type-arg]
    status = [1 if h in hours else 0 for h in range(24)]
    row["hours_sale"] = [0.0 if status[h] else s for h, s in enumerate(row["hours_sale"])]
    row["hours_stock_status"] = status
    row["sale_amount"] = round(sum(row["hours_sale"]), 6)
    row["stock_hour6_22_cnt"] = sum(status[6:22])


def test_python_loop_matches_sql_on_random_fixture(project: Settings) -> None:
    """Permanent small version of the full-data check: every series, random flag patterns."""
    rng = random.Random(11)
    train, evl = make_split_pair(n_stores=3, n_products=4, train_days=10, eval_days=3)
    for r in train + evl:
        _flags(r, {h for h in range(24) if rng.random() < 0.35})
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)
    report = check_episodes(project, n_random=12, n_longest=3, seed=1)
    assert report.series_checked == 12
    assert report.python_episodes > 50
    assert report.ok, report.mismatches


def test_python_loop_basic_cases() -> None:
    d0 = date(2024, 1, 1)
    days = [(d0, [0] * 22 + [1, 1]), (date(2024, 1, 2), [1] * 3 + [0] * 21)]
    (e,) = episodes_for_series(7, "train", days, d0, date(2024, 1, 2))
    assert (e.start_hour, e.end_hour, e.n_hours, e.crosses_midnight) == (22, 2, 5, True)
    assert (e.left_censored, e.right_censored, e.n_daytime_hours) == (False, False, 0)
    # a missing day breaks a run even when the hours look adjacent
    gap = [(d0, [0] * 23 + [1]), (date(2024, 1, 3), [1] + [0] * 23)]
    assert len(episodes_for_series(7, "train", gap, d0, date(2024, 1, 3))) == 2
