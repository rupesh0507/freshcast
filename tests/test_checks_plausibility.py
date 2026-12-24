from __future__ import annotations

from freshcast.validation.checks import plausibility
from freshcast.validation.models import CheckConfig, Status
from tests.conftest import ViewFactory
from tests.factory import Row


def test_discount_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    assert plausibility.check_discount_range(view(rows), "t", "train", cfg).status is Status.PASS


def test_discount_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["discount"] = 0.0
    rows[1]["discount"] = 1.2
    res = plausibility.check_discount_range(view(rows), "t", "train", cfg)
    assert res.status is Status.WARN
    assert (res.metrics["le_zero"], res.metrics["gt_one"]) == (1, 1)


def test_weather_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    assert plausibility.check_weather(view(rows), "t", "train", cfg).status is Status.PASS


def test_weather_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["avg_humidity"] = 120.0
    rows[1]["precpt"] = -1.0
    res = plausibility.check_weather(view(rows), "t", "train", cfg)
    assert res.status is Status.WARN
    assert res.metrics["humidity_outside_0_100"] == 1
    assert res.metrics["precpt_negative"] == 1


def test_store_single_city_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    res = plausibility.check_store_single_city(view(rows), "t", "train", cfg)
    assert res.status is Status.PASS


def test_store_single_city_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["city_id"] = 99
    res = plausibility.check_store_single_city(view(rows), "t", "train", cfg)
    assert res.status is Status.WARN
    assert res.examples[0]["cities"] == [0, 99]


def test_product_single_category_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    res = plausibility.check_product_single_category(view(rows), "t", "train", cfg)
    assert res.status is Status.PASS


def test_product_single_category_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["third_category_id"] = 999
    res = plausibility.check_product_single_category(view(rows), "t", "train", cfg)
    assert res.status is Status.WARN
    assert res.metrics["products_with_multiple_paths"] == 1
