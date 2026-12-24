"""Cross-split checks (train vs eval) and a descriptive per-split profile."""

from __future__ import annotations

import duckdb

from freshcast.validation.models import CheckConfig, CheckResult, Severity, make_result
from freshcast.validation.sql import DATE_EXPR, one, rows

BOTH = "train+eval"


def check_profile(con: duckdb.DuckDBPyConnection, rel: str, split: str) -> CheckResult:
    """INFO: size and coverage of a split."""
    m = one(
        con,
        f"""SELECT count(*) AS n_rows,
                   count(DISTINCT (store_id, product_id)) AS n_series,
                   count(DISTINCT store_id) AS n_stores,
                   count(DISTINCT product_id) AS n_products,
                   count(DISTINCT city_id) AS n_cities,
                   min({DATE_EXPR}) AS min_date, max({DATE_EXPR}) AS max_date,
                   count(DISTINCT {DATE_EXPR}) AS n_dates,
                   avg(sale_amount) AS mean_sale_amount,
                   avg((sale_amount = 0)::INT) AS zero_sales_rate,
                   avg((stock_hour6_22_cnt > 0)::INT) AS rows_with_any_daytime_oos
            FROM {rel}""",
    )
    return make_result("profile", split, Severity.INFO, False, "descriptive statistics", m)


def _date_ranges(con: duckdb.DuckDBPyConnection, train: str, evl: str) -> dict[str, object]:
    return one(
        con,
        f"""SELECT (SELECT min({DATE_EXPR}) FROM {train}) AS train_min_date,
                   (SELECT max({DATE_EXPR}) FROM {train}) AS train_max_date,
                   (SELECT min({DATE_EXPR}) FROM {evl}) AS eval_min_date,
                   (SELECT max({DATE_EXPR}) FROM {evl}) AS eval_max_date""",
    )


def check_split_date_overlap(
    con: duckdb.DuckDBPyConnection, train: str, evl: str, cfg: CheckConfig
) -> CheckResult:
    """HARD: no calendar date and no store-product-date key appears in both splits."""
    shared_dates = f"""SELECT {DATE_EXPR} AS d FROM {train} WHERE {DATE_EXPR} IS NOT NULL
                       INTERSECT SELECT {DATE_EXPR} FROM {evl} WHERE {DATE_EXPR} IS NOT NULL"""
    shared_keys = f"""SELECT store_id, product_id, dt FROM {train}
                      INTERSECT SELECT store_id, product_id, dt FROM {evl}"""
    m = dict(_date_ranges(con, train, evl))
    m.update(
        one(
            con,
            f"""SELECT (SELECT count(*) FROM ({shared_dates})) AS shared_dates,
                       (SELECT count(*) FROM ({shared_keys})) AS shared_keys""",
        )
    )
    ex = rows(con, f"{shared_keys} ORDER BY ALL LIMIT {cfg.max_examples}")
    bad = m["shared_dates"] > 0 or m["shared_keys"] > 0  # type: ignore[operator]
    return make_result(
        "split_date_overlap",
        BOTH,
        Severity.HARD,
        bool(bad),
        "train and eval share no dates"
        if not bad
        else f"{m['shared_dates']} shared date(s), {m['shared_keys']} shared key(s): LEAKAGE",
        m,
        ex,
    )


def check_split_contiguity(con: duckdb.DuckDBPyConnection, train: str, evl: str) -> CheckResult:
    """WARNING: eval starts exactly one day after train ends."""
    m = one(
        con,
        f"""WITH r AS (
                SELECT (SELECT max({DATE_EXPR}) FROM {train}) AS train_max,
                       (SELECT min({DATE_EXPR}) FROM {evl}) AS eval_min)
            SELECT train_max AS train_max_date, eval_min AS eval_min_date,
                   date_diff('day', train_max, eval_min) AS days_between
            FROM r""",
    )
    ok = m["days_between"] == 1
    m["eval_starts_day_after_train"] = ok
    return make_result(
        "split_contiguity",
        BOTH,
        Severity.WARNING,
        not ok,
        "eval starts the day after train ends"
        if ok
        else f"eval starts {m['days_between']} day(s) after train ends",
        m,
    )


def check_split_series_match(
    con: duckdb.DuckDBPyConnection, train: str, evl: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: both splits contain exactly the same store-product series."""
    only_train = f"""SELECT DISTINCT store_id, product_id FROM {train}
                     EXCEPT SELECT DISTINCT store_id, product_id FROM {evl}"""
    only_eval = f"""SELECT DISTINCT store_id, product_id FROM {evl}
                    EXCEPT SELECT DISTINCT store_id, product_id FROM {train}"""
    m = one(
        con,
        f"""SELECT (SELECT count(DISTINCT (store_id, product_id)) FROM {train}) AS train_series,
                   (SELECT count(DISTINCT (store_id, product_id)) FROM {evl}) AS eval_series,
                   (SELECT count(*) FROM ({only_train})) AS only_in_train,
                   (SELECT count(*) FROM ({only_eval})) AS only_in_eval""",
    )
    ex = rows(
        con,
        f"""SELECT 'train_only' AS side, * FROM ({only_train})
            UNION ALL SELECT 'eval_only', * FROM ({only_eval})
            ORDER BY ALL LIMIT {cfg.max_examples}""",
    )
    bad = m["only_in_train"] + m["only_in_eval"]
    return make_result(
        "split_series_match",
        BOTH,
        Severity.WARNING,
        bad > 0,
        "both splits contain the same series" if bad == 0 else f"{bad:,} series not in both splits",
        m,
        ex,
    )
