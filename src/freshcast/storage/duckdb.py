"""DuckDB connections with explicit memory and thread limits."""

from __future__ import annotations

from pathlib import Path

import duckdb


def connect(
    memory_limit: str = "4GB", threads: int = 4, temp_dir: Path | None = None
) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB that spills to disk instead of exceeding ``memory_limit``."""
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
    return con


def sql_path(path: Path) -> str:
    """Quote a filesystem path as a DuckDB string literal (forward slashes, escaped quotes)."""
    return "'" + path.as_posix().replace("'", "''") + "'"
