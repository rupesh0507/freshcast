"""Row-integrity checks: duplicate keys, date gaps, negative sales, hourly vs daily totals."""

from __future__ import annotations

import duckdb

from freshcast.validation.models import CheckConfig, CheckResult, Severity, make_result
from freshcast.validation.sql import DATE_EXPR, one, rows, safe_rate


def check_duplicate_keys(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """HARD: (store_id, product_id, dt) is unique."""
    dup_sql = f"""
        SELECT store_id, product_id, dt, count(*) AS n
        FROM {rel} GROUP BY ALL HAVING count(*) > 1
    """
    m = one(
        con,
        f"""SELECT count(*) AS duplicate_keys, coalesce(sum(n - 1), 0) AS extra_rows
            FROM ({dup_sql})""",
    )
    ex = rows(con, f"{dup_sql} ORDER BY n DESC, store_id, product_id, dt LIMIT {cfg.max_examples}")
    return make_result(
        "duplicate_keys",
        split,
        Severity.HARD,
        m["duplicate_keys"] > 0,
        f"{m['duplicate_keys']:,} duplicated store-product-date key(s)",
        m,
        ex,
    )


def check_date_gaps(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: each store-product series has one row per day between its first and last date."""
    per_series = f"""
        SELECT store_id, product_id,
               min({DATE_EXPR}) AS first_dt, max({DATE_EXPR}) AS last_dt,
               count(DISTINCT {DATE_EXPR}) AS n_days,
               date_diff('day', min({DATE_EXPR}), max({DATE_EXPR})) + 1 AS span_days
        FROM {rel} GROUP BY store_id, product_id
    """
    m = one(
        con,
        f"""
        SELECT count(*) AS n_series,
               count(*) FILTER (n_days < span_days) AS series_with_gaps,
               coalesce(sum(span_days - n_days), 0) AS missing_days_total,
               min(n_days) AS min_days_per_series,
               max(n_days) AS max_days_per_series,
               count(DISTINCT n_days) AS distinct_series_lengths
        FROM ({per_series})
        """,
    )
    ex = rows(
        con,
        f"""SELECT *, span_days - n_days AS missing_days FROM ({per_series})
            WHERE n_days < span_days ORDER BY missing_days DESC, store_id, product_id
            LIMIT {cfg.max_examples}""",
    )
    return make_result(
        "date_gaps",
        split,
        Severity.WARNING,
        m["series_with_gaps"] > 0,
        f"{m['series_with_gaps']:,} series with missing days",
        m,
        ex,
    )


def check_negative_sales(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """HARD: no negative or non-finite daily or hourly sales."""
    neg_daily = "sale_amount < 0"
    neg_hourly = "list_min(hours_sale) < 0"
    nonfinite = (
        "(NOT isfinite(sale_amount) OR len(list_filter(hours_sale, lambda x: NOT isfinite(x))) > 0)"
    )
    m = one(
        con,
        f"""
        SELECT count(*) FILTER ({neg_daily}) AS negative_daily_rows,
               count(*) FILTER ({neg_hourly}) AS negative_hourly_rows,
               count(*) FILTER ({nonfinite}) AS non_finite_rows,
               min(sale_amount) AS min_sale_amount,
               min(list_min(hours_sale)) AS min_hourly_sale
        FROM {rel}
        """,
    )
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, sale_amount, list_min(hours_sale) AS min_hour
            FROM {rel} WHERE {neg_daily} OR {neg_hourly} OR {nonfinite}
            LIMIT {cfg.max_examples}""",
    )
    bad = m["negative_daily_rows"] + m["negative_hourly_rows"] + m["non_finite_rows"]
    return make_result(
        "negative_sales",
        split,
        Severity.HARD,
        bad > 0,
        "no negative or non-finite sales" if bad == 0 else "negative or non-finite sales found",
        m,
        ex,
    )


def check_hourly_vs_daily(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """WARNING: sum(hours_sale) equals sale_amount within an absolute tolerance."""
    tol = cfg.hourly_sum_abs_tol
    diff = "abs(list_sum(hours_sale) - sale_amount)"
    m = one(
        con,
        f"""
        SELECT count(*) AS n_rows,
               count(*) FILTER ({diff} > {tol}) AS mismatched_rows,
               max({diff}) AS max_abs_diff,
               avg({diff}) AS mean_abs_diff,
               quantile_cont({diff}, 0.99) AS p99_abs_diff,
               count(*) FILTER ({diff} > {tol} AND list_sum(hours_sale) > sale_amount)
                   AS hourly_sum_greater,
               count(*) FILTER ({diff} > {tol} AND list_sum(hours_sale) < sale_amount)
                   AS hourly_sum_smaller
        FROM {rel}
        """,
    )
    m["abs_tolerance"] = tol
    m["mismatch_rate"] = safe_rate(m["mismatched_rows"], m["n_rows"])
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, sale_amount,
                   list_sum(hours_sale) AS hourly_sum, {diff} AS abs_diff
            FROM {rel} WHERE {diff} > {tol}
            ORDER BY abs_diff DESC, store_id, product_id, dt LIMIT {cfg.max_examples}""",
    )
    return make_result(
        "hourly_vs_daily_total",
        split,
        Severity.WARNING,
        m["mismatched_rows"] > 0,
        f"{m['mismatched_rows']:,} row(s) where hourly sum differs from daily total by > {tol}",
        m,
        ex,
    )
