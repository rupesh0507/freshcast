"""Small typed helpers around DuckDB queries."""

from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import duckdb


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [{c: _json_safe(v) for c, v in zip(cols, r, strict=True)} for r in cur.fetchall()]


def one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = rows(con, sql)
    if len(result) != 1:
        raise ValueError(f"expected exactly one row, got {len(result)}")
    return result[0]


def scalar(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    return next(iter(one(con, sql).values()))


def safe_rate(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


DATE_EXPR = "TRY_STRPTIME(dt, '%Y-%m-%d')::DATE"
