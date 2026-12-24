from __future__ import annotations

from freshcast.config import Settings
from tests.factory import make_split_pair
from tests.marts_helpers import build, failed, query, validate_rows


def test_staging_builds_and_tags_discounts(project: Settings) -> None:
    train, evl = make_split_pair()
    train[0]["discount"] = 0.0
    train[1]["discount"] = 1.05
    train[2]["discount"] = 0.8
    train[3]["discount"] = 0.15
    validate_rows(project, train, evl)

    run = build(project, "staging", expected_daily_rows=len(train) + len(evl))
    assert run.success, failed(run)

    got = dict(
        query(project, "SELECT discount_status, count(*) FROM stg_daily GROUP BY ALL ORDER BY 1")
    )
    assert got["zero"] == 1
    assert got["above_one"] == 1
    assert got["below_0_2"] == 1
    assert got["ok"] == len(train) + len(evl) - 3
    raw = query(
        project, "SELECT discount, discount_clean FROM stg_daily WHERE discount_status <> 'ok'"
    )
    assert sorted(raw) == [(0.0, None), (0.15, None), (1.05, None)]  # raw kept, clean nulled
    splits = dict(query(project, "SELECT split, count(*) FROM stg_daily GROUP BY ALL"))
    assert splits == {"train": len(train), "eval": len(evl)}
    sid = query(project, "SELECT DISTINCT series_id = store_id * 1000 + product_id FROM stg_daily")
    assert sid == [(True,)]


def test_row_count_test_fails_on_wrong_expectation(project: Settings) -> None:
    validate_rows(project, *make_split_pair())
    run = build(project, "staging", expected_daily_rows=999)
    assert not run.success
    assert any("row_count_equals" in u for u in failed(run))
