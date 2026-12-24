"""Raw -> validated layer: the same rows with explicit types. Nothing is dropped or fixed."""

from __future__ import annotations

from pathlib import Path

import duckdb

from freshcast.storage.duckdb import sql_path
from freshcast.storage.files import tmp_sibling
from freshcast.validation.sql import DATE_EXPR, scalar

# Target types follow the dataset card; dt becomes a real DATE.
TYPED_SELECT = f"""
    SELECT
        city_id::BIGINT              AS city_id,
        store_id::BIGINT             AS store_id,
        management_group_id::BIGINT  AS management_group_id,
        first_category_id::BIGINT    AS first_category_id,
        second_category_id::BIGINT   AS second_category_id,
        third_category_id::BIGINT    AS third_category_id,
        product_id::BIGINT           AS product_id,
        {DATE_EXPR}                  AS dt,
        sale_amount::DOUBLE          AS sale_amount,
        hours_sale::DOUBLE[]         AS hours_sale,
        stock_hour6_22_cnt::INTEGER  AS stock_hour6_22_cnt,
        hours_stock_status::INTEGER[] AS hours_stock_status,
        discount::DOUBLE             AS discount,
        holiday_flag::INTEGER        AS holiday_flag,
        activity_flag::INTEGER       AS activity_flag,
        precpt::DOUBLE               AS precpt,
        avg_temperature::DOUBLE      AS avg_temperature,
        avg_humidity::DOUBLE         AS avg_humidity,
        avg_wind_level::DOUBLE       AS avg_wind_level
"""


class RowCountMismatchError(RuntimeError):
    """The validated file does not contain exactly the raw rows."""


def write_typed(con: duckdb.DuckDBPyConnection, rel: str, out: Path) -> int:
    """Write ``rel`` as typed Parquet sorted by series and date; overwrite atomically."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_sibling(out)
    tmp.unlink(missing_ok=True)
    con.execute(
        f"""COPY ({TYPED_SELECT} FROM {rel} ORDER BY store_id, product_id, dt)
            TO {sql_path(tmp)} (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 122880)"""
    )
    source_rows = int(scalar(con, f"SELECT count(*) FROM {rel}"))
    written_rows = int(scalar(con, f"SELECT count(*) FROM read_parquet({sql_path(tmp)})"))
    if written_rows != source_rows:
        tmp.unlink(missing_ok=True)
        raise RowCountMismatchError(
            f"{out.name}: wrote {written_rows} rows, source has {source_rows}"
        )
    tmp.replace(out)
    return written_rows
