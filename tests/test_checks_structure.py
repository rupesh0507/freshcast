from __future__ import annotations

import pyarrow as pa

from freshcast.validation.checks import structure
from freshcast.validation.models import CheckConfig, Status
from tests.conftest import ViewFactory
from tests.factory import RAW_SCHEMA, Row


def _card_exact_schema() -> pa.Schema:
    idx = RAW_SCHEMA.get_field_index("hours_stock_status")
    return RAW_SCHEMA.set(idx, pa.field("hours_stock_status", pa.list_(pa.int32())))


# --- schema (hard) ---
def test_schema_pass(view: ViewFactory, rows: list[Row]) -> None:
    assert structure.check_schema(view(rows), "t", "train").status is Status.PASS


def test_schema_fail_missing_and_wrong_family(view: ViewFactory, rows: list[Row]) -> None:
    fields = [f for f in RAW_SCHEMA if f.name != "precpt"]
    fields = [pa.field("discount", pa.string()) if f.name == "discount" else f for f in fields]
    for r in rows:
        r.pop("precpt")
        r["discount"] = str(r["discount"])
    res = structure.check_schema(view(rows, pa.schema(fields)), "t", "train")
    assert res.status is Status.FAIL
    assert res.metrics["missing"] == ["precpt"]
    assert res.metrics["type_family_mismatch"][0]["column"] == "discount"


def test_schema_fail_column_order(view: ViewFactory, rows: list[Row]) -> None:
    fields = list(RAW_SCHEMA)
    fields[0], fields[1] = fields[1], fields[0]
    res = structure.check_schema(view(rows, pa.schema(fields)), "t", "train")
    assert res.status is Status.FAIL
    assert res.metrics["column_order_matches"] is False


# --- schema width (warning) ---
def test_schema_width_pass_when_types_exactly_match_card(
    view: ViewFactory, rows: list[Row]
) -> None:
    res = structure.check_schema_width(view(rows, _card_exact_schema()), "t", "train")
    assert res.status is Status.PASS


def test_schema_width_warns_on_real_int64_stock_list(view: ViewFactory, rows: list[Row]) -> None:
    res = structure.check_schema_width(view(rows), "t", "train")
    assert res.status is Status.WARN
    assert res.metrics["width_differences"] == [
        {"column": "hours_stock_status", "card": "INTEGER[]", "observed": "BIGINT[]"}
    ]


# --- dates (hard) ---
def test_dates_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    assert structure.check_dates_parseable(view(rows), "t", "train", cfg).status is Status.PASS


def test_dates_fail(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["dt"] = "2024/03/28"
    rows[1]["dt"] = "2024-13-01"
    res = structure.check_dates_parseable(view(rows), "t", "train", cfg)
    assert res.status is Status.FAIL
    assert res.metrics["unparseable"] == 2


# --- nulls ---
def test_nulls_required_pass(view: ViewFactory, rows: list[Row]) -> None:
    assert structure.check_nulls_required(view(rows), "t", "train").status is Status.PASS


def test_nulls_required_fail(view: ViewFactory, rows: list[Row]) -> None:
    rows[3]["store_id"] = None
    rows[4]["hours_sale"] = None
    res = structure.check_nulls_required(view(rows), "t", "train")
    assert res.status is Status.FAIL
    assert res.metrics["null_counts"]["store_id"] == 1
    assert res.metrics["null_counts"]["hours_sale"] == 1


def test_nulls_optional_pass(view: ViewFactory, rows: list[Row]) -> None:
    assert structure.check_nulls_optional(view(rows), "t", "train").status is Status.PASS


def test_nulls_optional_warn(view: ViewFactory, rows: list[Row]) -> None:
    rows[0]["precpt"] = None
    res = structure.check_nulls_optional(view(rows), "t", "train")
    assert res.status is Status.WARN
    assert res.metrics["null_counts"]["precpt"] == 1


# --- hourly arrays (hard) ---
def test_hourly_arrays_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    res = structure.check_hourly_arrays(view(rows), "t", "train", cfg)
    assert res.status is Status.PASS
    assert res.metrics["hours_sale_min_len"] == res.metrics["hours_sale_max_len"] == 24


def test_hourly_arrays_fail(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["hours_sale"] = rows[0]["hours_sale"][:23]
    rows[1]["hours_stock_status"] = [*rows[1]["hours_stock_status"][:23], None]
    res = structure.check_hourly_arrays(view(rows), "t", "train", cfg)
    assert res.status is Status.FAIL
    assert res.metrics["hours_sale_wrong_length"] == 1
    assert res.metrics["hours_stock_status_null_elements"] == 1
    assert len(res.examples) == 2
