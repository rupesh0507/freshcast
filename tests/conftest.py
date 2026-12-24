from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest

from freshcast.config import Settings, get_settings
from freshcast.storage.duckdb import connect, sql_path
from freshcast.validation.models import CheckConfig
from tests.factory import RAW_SCHEMA, Row, make_rows, make_split_pair, write_rows

ViewFactory = Callable[..., duckdb.DuckDBPyConnection]


@pytest.fixture
def cfg() -> CheckConfig:
    return CheckConfig(hourly_sum_abs_tol=1e-3, max_examples=5)


@pytest.fixture
def rows() -> list[Row]:
    return make_rows()


@pytest.fixture
def view(tmp_path: Path) -> ViewFactory:
    """Write rows to Parquet and expose them as DuckDB view ``t``."""

    def _make(rows: list[Row], schema: pa.Schema = RAW_SCHEMA) -> duckdb.DuckDBPyConnection:
        path = write_rows(rows, tmp_path / f"t_{id(rows)}.parquet", schema)
        con = connect("256MB", 1)
        con.execute(f"CREATE OR REPLACE VIEW t AS SELECT * FROM read_parquet({sql_path(path)})")
        return con

    return _make


@pytest.fixture
def split_views(tmp_path: Path) -> Callable[[list[Row], list[Row]], duckdb.DuckDBPyConnection]:
    def _make(train: list[Row], evl: list[Row]) -> duckdb.DuckDBPyConnection:
        con = connect("256MB", 1)
        for name, data in (("train", train), ("eval", evl)):
            path = write_rows(data, tmp_path / f"{name}.parquet")
            con.execute(
                f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sql_path(path)})"
            )
        return con

    return _make


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Settings pointing at a temp project with tiny raw train/eval files in place."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRESHCAST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FRESHCAST_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("FRESHCAST_DUCKDB_MEMORY_LIMIT", "256MB")
    monkeypatch.setenv("FRESHCAST_DUCKDB_THREADS", "1")
    get_settings.cache_clear()
    settings = get_settings()
    train, evl = make_split_pair()
    write_rows(train, settings.raw_file("train"))
    write_rows(evl, settings.raw_file("eval"))
    yield settings
    get_settings.cache_clear()
