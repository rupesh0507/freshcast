from __future__ import annotations

from pathlib import Path

from freshcast.storage.duckdb import connect, sql_path


def test_connect_applies_limits(tmp_path: Path) -> None:
    con = connect(memory_limit="256MB", threads=2, temp_dir=tmp_path / "spill")
    threads = con.execute("SELECT current_setting('threads')").fetchone()
    assert threads is not None and int(threads[0]) == 2
    assert (tmp_path / "spill").is_dir()


def test_sql_path_escapes_quotes() -> None:
    assert sql_path(Path("a'b") / "c.parquet") == "'a''b/c.parquet'"
