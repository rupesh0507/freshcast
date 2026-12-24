from __future__ import annotations

from freshcast.validation.checks import integrity
from freshcast.validation.models import CheckConfig, Status
from tests.conftest import ViewFactory
from tests.factory import Row


def test_duplicate_keys_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    assert integrity.check_duplicate_keys(view(rows), "t", "train", cfg).status is Status.PASS


def test_duplicate_keys_fail(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows.append(dict(rows[0]))
    rows.append(dict(rows[0]))
    res = integrity.check_duplicate_keys(view(rows), "t", "train", cfg)
    assert res.status is Status.FAIL
    assert res.metrics == {"duplicate_keys": 1, "extra_rows": 2}
    assert res.examples[0]["n"] == 3


def test_date_gaps_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    res = integrity.check_date_gaps(view(rows), "t", "train", cfg)
    assert res.status is Status.PASS
    assert res.metrics["n_series"] == 6


def test_date_gaps_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    del rows[2]  # third day of the first series
    res = integrity.check_date_gaps(view(rows), "t", "train", cfg)
    assert res.status is Status.WARN
    assert res.metrics["series_with_gaps"] == 1
    assert res.metrics["missing_days_total"] == 1


def test_negative_sales_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    assert integrity.check_negative_sales(view(rows), "t", "train", cfg).status is Status.PASS


def test_negative_sales_fail(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["sale_amount"] = -0.1
    rows[1]["hours_sale"] = [-0.1, *rows[1]["hours_sale"][1:]]
    rows[2]["sale_amount"] = float("nan")
    res = integrity.check_negative_sales(view(rows), "t", "train", cfg)
    assert res.status is Status.FAIL
    assert res.metrics["negative_daily_rows"] == 1
    assert res.metrics["negative_hourly_rows"] == 1
    assert res.metrics["non_finite_rows"] == 1


def test_hourly_vs_daily_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    res = integrity.check_hourly_vs_daily(view(rows), "t", "train", cfg)
    assert res.status is Status.PASS
    assert res.metrics["mismatch_rate"] == 0


def test_hourly_vs_daily_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["sale_amount"] += 1.0
    rows[1]["sale_amount"] += 0.0005  # inside tolerance
    res = integrity.check_hourly_vs_daily(view(rows), "t", "train", cfg)
    assert res.status is Status.WARN
    assert res.metrics["mismatched_rows"] == 1
    assert res.metrics["hourly_sum_smaller"] == 1
    assert abs(res.examples[0]["abs_diff"] - 1.0) < 1e-9
