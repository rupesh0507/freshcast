"""Plausibility warnings: discount range, impossible weather, hierarchy consistency."""

from __future__ import annotations

import duckdb

from freshcast.validation.models import CheckConfig, CheckResult, Severity, make_result
from freshcast.validation.sql import one, rows

# Weather units are NOT stated on the dataset card. These bounds are physically impossible
# in any common unit system (precipitation/wind cannot be negative, relative humidity is a %
# in [0, 100]); temperature bounds assume Celsius and are deliberately wide.
WEATHER_RULES: dict[str, str] = {
    "precpt_negative": "precpt < 0",
    "humidity_outside_0_100": "avg_humidity < 0 OR avg_humidity > 100",
    "wind_negative": "avg_wind_level < 0",
    "temperature_outside_-60_60C": "avg_temperature < -60 OR avg_temperature > 60",
    "weather_non_finite": (
        "NOT isfinite(precpt) OR NOT isfinite(avg_temperature) "
        "OR NOT isfinite(avg_humidity) OR NOT isfinite(avg_wind_level)"
    ),
}


def check_discount_range(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: discount is a price multiplier in (0, 1]; 1.0 = no discount."""
    bad = "discount <= 0 OR discount > 1 OR NOT isfinite(discount)"
    m = one(
        con,
        f"""SELECT count(*) AS n_rows,
                   count(*) FILTER ({bad}) AS out_of_range_rows,
                   count(*) FILTER (discount <= 0) AS le_zero,
                   count(*) FILTER (discount > 1) AS gt_one,
                   min(discount) AS min_discount, max(discount) AS max_discount,
                   count(*) FILTER (discount < 1) AS discounted_rows
            FROM {rel}""",
    )
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, discount FROM {rel} WHERE {bad}
            ORDER BY discount, store_id, product_id, dt LIMIT {cfg.max_examples}""",
    )
    return make_result(
        "discount_range",
        split,
        Severity.WARNING,
        m["out_of_range_rows"] > 0,
        f"{m['out_of_range_rows']:,} row(s) with discount outside (0, 1]",
        m,
        ex,
    )


def check_weather(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: physically impossible weather values."""
    counts = ", ".join(
        f'count(*) FILTER ({cond}) AS "{name}"' for name, cond in WEATHER_RULES.items()
    )
    m = one(
        con,
        f"""SELECT {counts},
                   min(precpt) AS min_precpt, max(precpt) AS max_precpt,
                   min(avg_temperature) AS min_temperature, max(avg_temperature) AS max_temperature,
                   min(avg_humidity) AS min_humidity, max(avg_humidity) AS max_humidity,
                   min(avg_wind_level) AS min_wind, max(avg_wind_level) AS max_wind
            FROM {rel}""",
    )
    any_bad = " OR ".join(f"({c})" for c in WEATHER_RULES.values())
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, precpt, avg_temperature, avg_humidity, avg_wind_level
            FROM {rel} WHERE {any_bad} LIMIT {cfg.max_examples}""",
    )
    bad = sum(m[name] for name in WEATHER_RULES)
    return make_result(
        "weather_plausibility",
        split,
        Severity.WARNING,
        bad > 0,
        "no impossible weather values" if bad == 0 else "impossible weather values found",
        m,
        ex,
    )


def check_store_single_city(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: each store belongs to exactly one city."""
    multi = f"""SELECT store_id, count(DISTINCT city_id) AS n_cities,
                       list(DISTINCT city_id ORDER BY city_id) AS cities
                FROM {rel} GROUP BY store_id HAVING count(DISTINCT city_id) > 1"""
    m = one(
        con,
        f"""SELECT (SELECT count(DISTINCT store_id) FROM {rel}) AS n_stores,
                   (SELECT count(*) FROM ({multi})) AS stores_in_multiple_cities""",
    )
    ex = rows(con, f"{multi} ORDER BY n_cities DESC, store_id LIMIT {cfg.max_examples}")
    return make_result(
        "store_single_city",
        split,
        Severity.WARNING,
        m["stores_in_multiple_cities"] > 0,
        f"{m['stores_in_multiple_cities']:,} store(s) linked to more than one city",
        m,
        ex,
    )


def check_product_single_category(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: each product maps to exactly one first/second/third category path."""
    path = "first_category_id, second_category_id, third_category_id"
    multi = f"""SELECT product_id, count(DISTINCT ({path})) AS n_paths
                FROM {rel} GROUP BY product_id HAVING count(DISTINCT ({path})) > 1"""
    m = one(
        con,
        f"""SELECT (SELECT count(DISTINCT product_id) FROM {rel}) AS n_products,
                   (SELECT count(*) FROM ({multi})) AS products_with_multiple_paths""",
    )
    ex = rows(con, f"{multi} ORDER BY n_paths DESC, product_id LIMIT {cfg.max_examples}")
    return make_result(
        "product_single_category_path",
        split,
        Severity.WARNING,
        m["products_with_multiple_paths"] > 0,
        f"{m['products_with_multiple_paths']:,} product(s) linked to more than one category path",
        m,
        ex,
    )
