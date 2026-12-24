from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import duckdb

from freshcast.validation.checks import splits
from freshcast.validation.models import CheckConfig, Status
from tests.factory import Row, make_rows, make_split_pair

SplitViews = Callable[[list[Row], list[Row]], duckdb.DuckDBPyConnection]


def test_profile_reports_shape(split_views: SplitViews) -> None:
    con = split_views(*make_split_pair())
    res = splits.check_profile(con, "train", "train")
    assert res.status is Status.PASS
    assert res.metrics["n_rows"] == 36
    assert res.metrics["n_series"] == 6
    assert res.metrics["min_date"] == "2024-03-28"


def test_overlap_pass(split_views: SplitViews, cfg: CheckConfig) -> None:
    res = splits.check_split_date_overlap(split_views(*make_split_pair()), "train", "eval", cfg)
    assert res.status is Status.PASS
    assert res.metrics["train_max_date"] == "2024-04-02"
    assert res.metrics["eval_min_date"] == "2024-04-03"


def test_overlap_fail(split_views: SplitViews, cfg: CheckConfig) -> None:
    train, _ = make_split_pair()
    evl = make_rows(start=date(2024, 4, 2), n_days=2)  # starts on train's last day
    res = splits.check_split_date_overlap(split_views(train, evl), "train", "eval", cfg)
    assert res.status is Status.FAIL
    assert res.metrics["shared_dates"] == 1
    assert res.metrics["shared_keys"] == 6


def test_contiguity_pass(split_views: SplitViews) -> None:
    res = splits.check_split_contiguity(split_views(*make_split_pair()), "train", "eval")
    assert res.status is Status.PASS
    assert res.metrics["days_between"] == 1


def test_contiguity_warn_on_gap(split_views: SplitViews) -> None:
    train, _ = make_split_pair()
    evl = make_rows(start=date(2024, 3, 28) + timedelta(days=8), n_days=2)
    res = splits.check_split_contiguity(split_views(train, evl), "train", "eval")
    assert res.status is Status.WARN
    assert res.metrics["days_between"] == 3


def test_series_match_pass(split_views: SplitViews, cfg: CheckConfig) -> None:
    res = splits.check_split_series_match(split_views(*make_split_pair()), "train", "eval", cfg)
    assert res.status is Status.PASS


def test_series_match_warn(split_views: SplitViews, cfg: CheckConfig) -> None:
    train, evl = make_split_pair()
    evl = [r for r in evl if not (r["store_id"] == 0 and r["product_id"] == 0)]
    res = splits.check_split_series_match(split_views(train, evl), "train", "eval", cfg)
    assert res.status is Status.WARN
    assert (res.metrics["only_in_train"], res.metrics["only_in_eval"]) == (1, 0)
    assert res.examples == [{"side": "train_only", "store_id": 0, "product_id": 0}]
