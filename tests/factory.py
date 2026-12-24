"""Tiny synthetic FreshRetailNet-shaped data for tests (mirrors the real Arrow schema)."""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

# Exact Arrow schema observed in the real files at the pinned revision.
RAW_SCHEMA = pa.schema(
    [
        ("city_id", pa.int64()),
        ("store_id", pa.int64()),
        ("management_group_id", pa.int64()),
        ("first_category_id", pa.int64()),
        ("second_category_id", pa.int64()),
        ("third_category_id", pa.int64()),
        ("product_id", pa.int64()),
        ("dt", pa.string()),
        ("sale_amount", pa.float64()),
        ("hours_sale", pa.list_(pa.float64())),
        ("stock_hour6_22_cnt", pa.int32()),
        ("hours_stock_status", pa.list_(pa.int64())),
        ("discount", pa.float64()),
        ("holiday_flag", pa.int32()),
        ("activity_flag", pa.int32()),
        ("precpt", pa.float64()),
        ("avg_temperature", pa.float64()),
        ("avg_humidity", pa.float64()),
        ("avg_wind_level", pa.float64()),
    ]
)

Row = dict[str, Any]


def make_rows(
    n_stores: int = 2,
    n_products: int = 3,
    start: date = date(2024, 3, 28),
    n_days: int = 6,
    seed: int = 0,
) -> list[Row]:
    """Internally consistent rows: 1 = out of stock, daytime window = hours 6..21,
    out-of-stock hours sell nothing, and hourly sales sum to the daily total."""
    rng = random.Random(seed)
    rows: list[Row] = []
    for store in range(n_stores):
        for product in range(n_products):
            for d in range(n_days):
                status = [0] * 24
                oos_from = rng.choice([24, 24, 20, 18])  # stockout tail on some days
                for h in range(oos_from, 24):
                    status[h] = 1
                sales = [
                    0.0 if status[h] else round(rng.choice([0, 0, 1, 2]) / 10, 1) for h in range(24)
                ]
                rows.append(
                    {
                        "city_id": store % 2,
                        "store_id": store,
                        "management_group_id": 0,
                        "first_category_id": product % 2,
                        "second_category_id": 10 + product % 2,
                        "third_category_id": 100 + product,
                        "product_id": product,
                        "dt": (start + timedelta(days=d)).isoformat(),
                        "sale_amount": round(sum(sales), 6),
                        "hours_sale": sales,
                        "stock_hour6_22_cnt": sum(status[6:22]),
                        "hours_stock_status": status,
                        "discount": rng.choice([1.0, 1.0, 0.9]),
                        "holiday_flag": 0,
                        "activity_flag": rng.choice([0, 1]),
                        "precpt": round(rng.random() * 5, 3),
                        "avg_temperature": round(10 + rng.random() * 10, 2),
                        "avg_humidity": round(50 + rng.random() * 40, 2),
                        "avg_wind_level": round(rng.random() * 4, 2),
                    }
                )
    return rows


def write_rows(rows: list[Row], path: Path, schema: pa.Schema = RAW_SCHEMA) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, row_group_size=7)
    return path


def make_split_pair(
    n_stores: int = 2, n_products: int = 3, train_days: int = 6, eval_days: int = 2
) -> tuple[list[Row], list[Row]]:
    """Train then eval for the same series, eval starting the day after train ends."""
    start = date(2024, 3, 28)
    train = make_rows(n_stores, n_products, start, train_days, seed=1)
    evl = make_rows(n_stores, n_products, start + timedelta(days=train_days), eval_days, seed=2)
    return train, evl
