"""Stock-status checks: valid flag values, and evidence for what the flag means.

The dataset card says only "The hourly out-of-stock status" and does not say which value
means out of stock. We decide it from two independent pieces of evidence, with thresholds
fixed in advance (below), and call it resolved only if both agree:

A. Count consistency: for v in {0, 1} and daytime window in {6-21, 6-22}, the share of rows
   where (number of hours with flag == v inside the window) == stock_hour6_22_cnt.
B. Sales signal: mean hourly sale in daytime hours (6..21) with flag == 1 vs flag == 0.
   An out-of-stock hour should sell clearly less.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb

from freshcast.validation.models import CheckConfig, CheckResult, Severity, make_result
from freshcast.validation.sql import one, rows, safe_rate

# Pre-registered decision thresholds (do not tune to the data).
A_MIN_MATCH_RATE = 0.95  # best hypothesis must match at least this share of rows
A_MAX_RIVAL_RATE = 0.50  # best hypothesis for the *other* flag value must stay below this
B_MAX_SALES_RATIO = 0.50  # mean sales in OOS-flagged hours <= this x mean in in-stock hours

# hour h is list element h + 1 (DuckDB lists are 1-based); slices are inclusive.
WINDOWS: dict[str, tuple[int, int]] = {"6-21": (7, 22), "6-22": (7, 23)}
MAX_DAYTIME_HOURS = 17  # hours 6..22 inclusive
DAYTIME_RANGE = "range(7, 23)"  # list indices for hours 6..21


@dataclass(frozen=True)
class StockSemantics:
    oos_value: int | None  # flag value meaning out of stock, None if unresolved
    window: str | None
    evidence_a: int | None
    evidence_b: int | None


def check_stock_flag_values(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> CheckResult:
    """HARD: hourly flags are 0/1, and stock_hour6_22_cnt is within [0, 17]."""
    bad_flag = "len(list_filter(hours_stock_status, lambda x: x NOT IN (0, 1))) > 0"
    bad_cnt = f"stock_hour6_22_cnt < 0 OR stock_hour6_22_cnt > {MAX_DAYTIME_HOURS}"
    m = one(
        con,
        f"""
        SELECT count(*) FILTER ({bad_flag}) AS rows_with_invalid_flags,
               count(*) FILTER ({bad_cnt}) AS rows_with_invalid_count,
               min(list_min(hours_stock_status)) AS min_flag,
               max(list_max(hours_stock_status)) AS max_flag,
               min(stock_hour6_22_cnt) AS min_count,
               max(stock_hour6_22_cnt) AS max_count
        FROM {rel}
        """,
    )
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, stock_hour6_22_cnt, hours_stock_status
            FROM {rel} WHERE {bad_flag} OR {bad_cnt} LIMIT {cfg.max_examples}""",
    )
    bad = m["rows_with_invalid_flags"] + m["rows_with_invalid_count"]
    return make_result(
        "stock_flag_values",
        split,
        Severity.HARD,
        bad > 0,
        "flags are 0/1 and daytime counts are within [0, 17]" if bad == 0 else "invalid values",
        m,
        ex,
    )


def _count_in_window(value: int, window: str) -> str:
    lo, hi = WINDOWS[window]
    return f"len(list_filter(list_slice(hours_stock_status, {lo}, {hi}), lambda x: x = {value}))"


def _sales_where_flag(value: int, idx_range: str) -> str:
    return (
        f"list_sum(list_transform({idx_range}, lambda i: "
        f"CASE WHEN hours_stock_status[i] = {value} THEN hours_sale[i] ELSE 0 END))"
    )


def _hours_where_flag(value: int, idx_range: str) -> str:
    return f"len(list_filter({idx_range}, lambda i: hours_stock_status[i] = {value}))"


def _evidence_metrics(con: duckdb.DuckDBPyConnection, rel: str) -> dict[str, Any]:
    exprs = [
        f"count(*) FILTER ({_count_in_window(v, w)} = stock_hour6_22_cnt) AS match_v{v}_w{w[-2:]}"
        for v in (0, 1)
        for w in WINDOWS
    ]
    for v in (0, 1):
        for label, rng in (("day", DAYTIME_RANGE), ("all", "range(1, 25)")):
            exprs.append(f"sum({_sales_where_flag(v, rng)}) AS sales_v{v}_{label}")
            exprs.append(f"sum({_hours_where_flag(v, rng)}) AS hours_v{v}_{label}")
    return one(con, f"SELECT count(*) AS n_rows, {', '.join(exprs)} FROM {rel}")


def decide(raw: dict[str, Any]) -> tuple[StockSemantics, dict[str, Any]]:
    """Apply the pre-registered rules to aggregated evidence."""
    n = raw["n_rows"]
    match_rates = {
        f"flag{v}_window{w}": safe_rate(raw[f"match_v{v}_w{w[-2:]}"], n)
        for v in (0, 1)
        for w in WINDOWS
    }
    best_per_value = {
        v: max((match_rates[f"flag{v}_window{w}"] or 0.0, w) for w in WINDOWS) for v in (0, 1)
    }
    evidence_a: int | None = None
    window_a: str | None = None
    for v in (0, 1):
        rate, window = best_per_value[v]
        if rate >= A_MIN_MATCH_RATE and best_per_value[1 - v][0] <= A_MAX_RIVAL_RATE:
            evidence_a, window_a = v, window

    mean_sales = {
        f"flag{v}_{label}": safe_rate(
            raw[f"sales_v{v}_{label}"] or 0.0, raw[f"hours_v{v}_{label}"] or 0
        )
        for v in (0, 1)
        for label in ("day", "all")
    }
    m0, m1 = mean_sales["flag0_day"], mean_sales["flag1_day"]
    evidence_b: int | None = None
    if m0 is not None and m1 is not None:
        if m1 <= B_MAX_SALES_RATIO * m0:
            evidence_b = 1
        elif m0 <= B_MAX_SALES_RATIO * m1:
            evidence_b = 0

    resolved = evidence_a is not None and evidence_a == evidence_b
    sem = StockSemantics(
        oos_value=evidence_a if resolved else None,
        window=window_a if resolved else None,
        evidence_a=evidence_a,
        evidence_b=evidence_b,
    )
    total_hours = (raw["hours_v0_all"] or 0) + (raw["hours_v1_all"] or 0)
    metrics: dict[str, Any] = {
        "n_rows": n,
        "evidence_a_match_rates": match_rates,
        "evidence_a_flag_value": evidence_a,
        "evidence_a_window": window_a,
        "evidence_b_mean_hourly_sales": mean_sales,
        "evidence_b_hours": {
            f"flag{v}_{label}": raw[f"hours_v{v}_{label}"]
            for v in (0, 1)
            for label in ("day", "all")
        },
        "evidence_b_ratio_flag1_over_flag0_day": safe_rate(m1, m0)
        if m1 is not None and m0
        else None,
        "evidence_b_flag_value": evidence_b,
        "share_of_hours_flag1": safe_rate(raw["hours_v1_all"] or 0, total_hours),
        "resolved": resolved,
        "out_of_stock_value": sem.oos_value,
        "daytime_window": sem.window,
        "thresholds": {
            "A_MIN_MATCH_RATE": A_MIN_MATCH_RATE,
            "A_MAX_RIVAL_RATE": A_MAX_RIVAL_RATE,
            "B_MAX_SALES_RATIO": B_MAX_SALES_RATIO,
        },
    }
    return sem, metrics


def check_stock_semantics(
    con: duckdb.DuckDBPyConnection, rel: str, split: str
) -> tuple[CheckResult, StockSemantics]:
    """WARNING if the meaning of the stock flag cannot be resolved by both evidence lines."""
    sem, metrics = decide(_evidence_metrics(con, rel))
    if sem.oos_value is not None:
        msg = f"resolved: {sem.oos_value} = out of stock, daytime window hours {sem.window}"
    else:
        msg = f"UNRESOLVED (evidence A -> {sem.evidence_a}, evidence B -> {sem.evidence_b})"
    result = make_result(
        "stock_status_semantics", split, Severity.WARNING, sem.oos_value is None, msg, metrics
    )
    return result, sem


def check_stock_count_consistency(
    con: duckdb.DuckDBPyConnection,
    rel: str,
    split: str,
    cfg: CheckConfig,
    sem: StockSemantics,
) -> CheckResult:
    """WARNING: under the resolved meaning, hourly flags reproduce stock_hour6_22_cnt."""
    if sem.oos_value is None or sem.window is None:
        return make_result(
            "stock_count_consistency",
            split,
            Severity.WARNING,
            True,
            "skipped: stock flag meaning unresolved, consistency cannot be judged",
        )
    expr = _count_in_window(sem.oos_value, sem.window)
    m = one(
        con,
        f"""SELECT count(*) AS n_rows,
                   count(*) FILTER ({expr} <> stock_hour6_22_cnt) AS mismatched_rows,
                   count(*) FILTER ({expr} > stock_hour6_22_cnt) AS flags_exceed_count,
                   count(*) FILTER ({expr} < stock_hour6_22_cnt) AS flags_below_count
            FROM {rel}""",
    )
    m["mismatch_rate"] = safe_rate(m["mismatched_rows"], m["n_rows"])
    m["rule"] = f"count(flag == {sem.oos_value} in hours {sem.window}) == stock_hour6_22_cnt"
    ex = rows(
        con,
        f"""SELECT store_id, product_id, dt, stock_hour6_22_cnt, {expr} AS flags_in_window,
                   hours_stock_status
            FROM {rel} WHERE {expr} <> stock_hour6_22_cnt LIMIT {cfg.max_examples}""",
    )
    return make_result(
        "stock_count_consistency",
        split,
        Severity.WARNING,
        m["mismatched_rows"] > 0,
        f"{m['mismatched_rows']:,} row(s) where hourly flags disagree with stock_hour6_22_cnt",
        m,
        ex,
    )
