"""Structural checks: schema, date parsing, nulls, 24-value hourly arrays."""

from __future__ import annotations

import duckdb

from freshcast.validation.models import CheckConfig, CheckResult, Severity, make_result
from freshcast.validation.schema import (
    CARD_SCHEMA,
    HOURS_PER_DAY,
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    type_family,
)
from freshcast.validation.sql import DATE_EXPR, one, rows

DATE_REGEX = r"^\d{4}-\d{2}-\d{2}$"


def observed_schema(con: duckdb.DuckDBPyConnection, rel: str) -> list[tuple[str, str]]:
    return [(r["column_name"], r["column_type"]) for r in rows(con, f"DESCRIBE {rel}")]


def check_schema(con: duckdb.DuckDBPyConnection, rel: str, split: str) -> CheckResult:
    """HARD: every card column present, in order, with the same type family; no extras."""
    observed = observed_schema(con, rel)
    obs = dict(observed)
    expected = dict(CARD_SCHEMA)
    missing = [c for c in expected if c not in obs]
    extra = [c for c in obs if c not in expected]
    family_mismatch = [
        {"column": c, "card": t, "observed": obs[c]}
        for c, t in CARD_SCHEMA
        if c in obs and type_family(obs[c]) != type_family(t)
    ]
    order_ok = [c for c, _ in observed if c in expected] == [c for c in expected if c in obs]
    violated = bool(missing or extra or family_mismatch or not order_ok)
    return make_result(
        "schema",
        split,
        Severity.HARD,
        violated,
        "columns, order and type families match the dataset card"
        if not violated
        else "schema differs from the dataset card",
        {
            "missing": missing,
            "extra": extra,
            "type_family_mismatch": family_mismatch,
            "column_order_matches": order_ok,
            "observed": [{"column": c, "type": t} for c, t in observed],
        },
    )


def check_schema_width(con: duckdb.DuckDBPyConnection, rel: str, split: str) -> CheckResult:
    """WARNING: same type family as the card but a different width (e.g. int64 vs int32)."""
    obs = dict(observed_schema(con, rel))
    drift = [
        {"column": c, "card": t, "observed": obs[c]}
        for c, t in CARD_SCHEMA
        if c in obs and obs[c] != t and type_family(obs[c]) == type_family(t)
    ]
    return make_result(
        "schema_type_width",
        split,
        Severity.WARNING,
        bool(drift),
        "all column types exactly match the card"
        if not drift
        else f"{len(drift)} column(s) differ from the card in width only",
        {"width_differences": drift},
    )


def check_dates_parseable(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """HARD: every dt is a valid ISO date (YYYY-MM-DD)."""
    bad = f"dt IS NOT NULL AND (NOT regexp_full_match(dt, '{DATE_REGEX}') OR {DATE_EXPR} IS NULL)"
    m = one(con, f"SELECT count(*) AS n_rows, count(*) FILTER ({bad}) AS unparseable FROM {rel}")
    ex = rows(
        con,
        f"SELECT store_id, product_id, dt FROM {rel} WHERE {bad} LIMIT {cfg.max_examples}",
    )
    return make_result(
        "dates_parseable",
        split,
        Severity.HARD,
        m["unparseable"] > 0,
        f"{m['unparseable']:,} unparseable dt value(s)",
        m,
        ex,
    )


def _null_counts(con: duckdb.DuckDBPyConnection, rel: str, cols: tuple[str, ...]) -> dict[str, int]:
    exprs = ", ".join(f"count(*) FILTER ({c} IS NULL) AS {c}" for c in cols)
    counts = one(con, f"SELECT {exprs} FROM {rel}")
    return {c: int(counts[c]) for c in cols}


def check_nulls_required(con: duckdb.DuckDBPyConnection, rel: str, split: str) -> CheckResult:
    """HARD: no nulls in key, sales and stock columns."""
    counts = _null_counts(con, rel, REQUIRED_COLUMNS)
    bad = {c: n for c, n in counts.items() if n}
    return make_result(
        "nulls_required",
        split,
        Severity.HARD,
        bool(bad),
        "no nulls in required columns" if not bad else f"nulls in required columns: {bad}",
        {"null_counts": counts},
    )


def check_nulls_optional(con: duckdb.DuckDBPyConnection, rel: str, split: str) -> CheckResult:
    """WARNING: nulls in covariates (discount, flags, weather)."""
    counts = _null_counts(con, rel, OPTIONAL_COLUMNS)
    bad = {c: n for c, n in counts.items() if n}
    return make_result(
        "nulls_optional",
        split,
        Severity.WARNING,
        bool(bad),
        "no nulls in covariate columns" if not bad else f"nulls in covariates: {bad}",
        {"null_counts": counts},
    )


def check_hourly_arrays(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """HARD: hours_sale and hours_stock_status each hold exactly 24 non-null values."""
    n = HOURS_PER_DAY
    sale_len = f"(hours_sale IS NOT NULL AND len(hours_sale) <> {n})"
    stock_len = f"(hours_stock_status IS NOT NULL AND len(hours_stock_status) <> {n})"
    sale_nullel = "(len(list_filter(hours_sale, lambda x: x IS NULL)) > 0)"
    stock_nullel = "(len(list_filter(hours_stock_status, lambda x: x IS NULL)) > 0)"
    m = one(
        con,
        f"""
        SELECT count(*) FILTER ({sale_len}) AS hours_sale_wrong_length,
               count(*) FILTER ({stock_len}) AS hours_stock_status_wrong_length,
               count(*) FILTER ({sale_nullel}) AS hours_sale_null_elements,
               count(*) FILTER ({stock_nullel}) AS hours_stock_status_null_elements,
               min(len(hours_sale)) AS hours_sale_min_len,
               max(len(hours_sale)) AS hours_sale_max_len,
               min(len(hours_stock_status)) AS hours_stock_status_min_len,
               max(len(hours_stock_status)) AS hours_stock_status_max_len
        FROM {rel}
        """,
    )
    cond = f"{sale_len} OR {stock_len} OR {sale_nullel} OR {stock_nullel}"
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, len(hours_sale) AS len_sale,
                   len(hours_stock_status) AS len_stock
            FROM {rel} WHERE {cond} LIMIT {cfg.max_examples}""",
    )
    bad = sum(
        m[k]
        for k in (
            "hours_sale_wrong_length",
            "hours_stock_status_wrong_length",
            "hours_sale_null_elements",
            "hours_stock_status_null_elements",
        )
    )
    return make_result(
        "hourly_arrays_24",
        split,
        Severity.HARD,
        bad > 0,
        "all hourly arrays have 24 non-null values" if bad == 0 else "malformed hourly arrays",
        m,
        ex,
    )
