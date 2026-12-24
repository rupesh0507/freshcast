from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from freshcast.config import Settings
from tests.factory import Row, make_split_pair
from tests.marts_helpers import build, failed, query, validate_rows

D0 = date(2024, 3, 28)  # first train day; train = D0..D0+5, eval = D0+6..D0+7


def day(i: int) -> str:
    return (D0 + timedelta(days=i)).isoformat()


# (store, product) -> {day index -> flagged hours}. Every other day of these series is fully
# in stock. Day indices 0..5 are train, 6..7 are eval.
CASES: dict[tuple[int, int], dict[int, set[int]]] = {
    (0, 0): {},  # A: no stockout
    (0, 1): {1: {10}},  # B: single hour
    (0, 2): {2: set(range(24))},  # C: one full day
    (1, 0): {3: {8, 9, 12, 15, 16, 17}},  # D: three episodes in one day
    (1, 1): {1: {22, 23}, 2: {0, 1, 2, 3, 4, 5}},  # E: crosses midnight
    (1, 2): {0: {0, 1}, 5: {23}, 6: {0}},  # F: split edges, train/eval not merged
}


def _set_flags(row: Row, hours: set[int]) -> None:
    status = [1 if h in hours else 0 for h in range(24)]
    sales = [0.0 if status[h] else s for h, s in enumerate(row["hours_sale"])]
    row["hours_stock_status"] = status
    row["hours_sale"] = sales
    row["sale_amount"] = round(sum(sales), 6)
    row["stock_hour6_22_cnt"] = sum(status[6:22])


@pytest.fixture
def episodes(project: Settings) -> list[dict[str, Any]]:
    train, evl = make_split_pair()
    for r in train + evl:
        idx = (date.fromisoformat(r["dt"]) - D0).days
        _set_flags(r, CASES[(r["store_id"], r["product_id"])].get(idx, set()))
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)
    cols = [
        "series_id", "split", "start_dt", "start_hour", "end_dt", "end_hour", "n_hours",
        "n_daytime_hours", "n_days_spanned", "crosses_midnight", "left_censored", "right_censored",
    ]  # fmt: skip
    got = query(project, f"SELECT {', '.join(cols)} FROM fct_stockout_episode ORDER BY episode_id")
    return [dict(zip(cols, (v.isoformat() if isinstance(v, date) else v for v in r), strict=True))
            for r in got]  # fmt: skip


def _of(episodes: list[dict[str, Any]], store: int, product: int) -> list[dict[str, Any]]:
    return [e for e in episodes if e["series_id"] == store * 1000 + product]


def test_no_stockout_gives_no_episode(episodes: list[dict[str, Any]]) -> None:
    assert _of(episodes, 0, 0) == []


def test_single_hour(episodes: list[dict[str, Any]]) -> None:
    (e,) = _of(episodes, 0, 1)
    assert (e["start_dt"], e["start_hour"], e["end_dt"], e["end_hour"]) == (day(1), 10, day(1), 10)
    assert (e["n_hours"], e["n_daytime_hours"], e["crosses_midnight"]) == (1, 1, False)


def test_full_day(episodes: list[dict[str, Any]]) -> None:
    (e,) = _of(episodes, 0, 2)
    assert (e["start_hour"], e["end_hour"], e["n_hours"], e["n_daytime_hours"]) == (0, 23, 24, 16)
    assert (e["n_days_spanned"], e["crosses_midnight"]) == (1, False)


def test_several_in_one_day(episodes: list[dict[str, Any]]) -> None:
    got = [(e["start_hour"], e["end_hour"], e["n_hours"]) for e in _of(episodes, 1, 0)]
    assert got == [(8, 9, 2), (12, 12, 1), (15, 17, 3)]


def test_crossing_midnight_is_one_episode(episodes: list[dict[str, Any]]) -> None:
    (e,) = _of(episodes, 1, 1)
    assert (e["start_dt"], e["start_hour"], e["end_dt"], e["end_hour"]) == (day(1), 22, day(2), 5)
    assert (e["n_hours"], e["n_daytime_hours"]) == (8, 0)
    assert (e["crosses_midnight"], e["n_days_spanned"]) == (True, 2)


def test_split_edges_censored_and_never_merged(episodes: list[dict[str, Any]]) -> None:
    eps = _of(episodes, 1, 2)
    summary = [(e["split"], e["start_dt"], e["start_hour"], e["n_hours"],
                e["left_censored"], e["right_censored"]) for e in eps]  # fmt: skip
    assert summary == [
        ("eval", day(6), 0, 1, True, False),  # starts at eval's first hour
        ("train", day(0), 0, 2, True, False),  # starts at train's first hour
        ("train", day(5), 23, 1, False, True),  # ends at train's last hour, NOT merged with eval
    ]


def test_total_episode_count(episodes: list[dict[str, Any]]) -> None:
    assert len(episodes) == 9
