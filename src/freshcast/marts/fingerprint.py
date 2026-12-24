"""Order-independent fingerprints of mart tables, for comparing rebuilds.

Counts, key hashes and integer sums must match exactly. Float sums are compared with a
relative tolerance, because parallel float addition may differ in the last digits.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
from pydantic import BaseModel


@dataclass(frozen=True)
class TableSpec:
    keys: tuple[str, ...]
    int_sums: tuple[str, ...] = ()
    float_sums: tuple[str, ...] = ()


SPECS: dict[str, TableSpec] = {
    "stg_daily": TableSpec(("series_id", "dt"), ("stock_hour6_22_cnt",), ("sale_amount",)),
    "fct_series_hour": TableSpec(
        ("series_id", "dt", "hour"), ("is_stockout::INT", "is_censored::INT"), ("sale",)
    ),
    "dim_date": TableSpec(("dt",), ("holiday_flag_max",)),
    "dim_store": TableSpec(("store_id", "city_id")),
    "dim_product": TableSpec(("product_id", "management_group_id", "third_category_id")),
    "dim_series": TableSpec(("series_id",), ("n_train_days", "n_eval_days")),
    "fct_stockout_episode": TableSpec(
        ("series_id", "split", "start_t", "end_t"),
        ("n_hours", "n_daytime_hours"),
        ("sale_in_episode",),
    ),
    "mart_series_profile": TableSpec(
        ("series_id", "demand_type"),
        ("n_full_instock_days", "in_stock_hours"),
        ("avg_daily_sale", "stockout_rate_daytime", "adi", "cv2"),
    ),
}


class Fingerprint(BaseModel):
    rows: int
    key_hash: str  # sum of row-key hashes as a decimal string (order independent)
    int_sums: dict[str, int]
    float_sums: dict[str, float | None]


def fingerprint(con: duckdb.DuckDBPyConnection, table: str, spec: TableSpec) -> Fingerprint:
    exprs = ["count(*)", f"sum(hash({', '.join(spec.keys)}))::HUGEINT"]
    exprs += [f"sum({c})::HUGEINT" for c in spec.int_sums]
    exprs += [f"sum({c})::DOUBLE" for c in spec.float_sums]
    row = con.execute(f"SELECT {', '.join(exprs)} FROM {table}").fetchone()
    assert row is not None
    n_int = len(spec.int_sums)
    return Fingerprint(
        rows=int(row[0]),
        key_hash=str(row[1] or 0),
        int_sums={c: int(v or 0) for c, v in zip(spec.int_sums, row[2 : 2 + n_int], strict=True)},
        float_sums=dict(zip(spec.float_sums, row[2 + n_int :], strict=True)),
    )


def compare(
    a: dict[str, Fingerprint], b: dict[str, Fingerprint], rel_tol: float = 1e-9
) -> list[str]:
    """Differences between two sets of fingerprints (empty list = equivalent)."""
    problems: list[str] = []
    for table in sorted(set(a) | set(b)):
        if table not in a or table not in b:
            problems.append(f"{table}: present in only one build")
            continue
        fa, fb = a[table], b[table]
        if (fa.rows, fa.key_hash, fa.int_sums) != (fb.rows, fb.key_hash, fb.int_sums):
            problems.append(f"{table}: rows/keys/int sums differ")
        for col in sorted(set(fa.float_sums) | set(fb.float_sums)):
            va, vb = fa.float_sums.get(col), fb.float_sums.get(col)
            if va is None or vb is None:
                if va is not vb:
                    problems.append(f"{table}.{col}: one side NULL")
                continue
            if abs(va - vb) > rel_tol * max(1.0, abs(va), abs(vb)):
                problems.append(f"{table}.{col}: {va!r} vs {vb!r}")
    return problems
