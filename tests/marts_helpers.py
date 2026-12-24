"""Helpers for tests that build the dbt project on tiny synthetic data."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import duckdb

from freshcast.config import Settings
from freshcast.marts.dbt_runner import DbtRun, run_dbt
from freshcast.validation.runner import run_validation
from tests.factory import Row, write_rows

FIXED = datetime(2026, 1, 1, tzinfo=UTC)


def validate_rows(settings: Settings, train: list[Row], evl: list[Row]) -> None:
    write_rows(train, settings.raw_file("train"))
    write_rows(evl, settings.raw_file("eval"))
    report = run_validation(settings, now=lambda: FIXED)
    assert report.counts["fail"] == 0, [r.name for r in report.results if r.status == "fail"]


def build(settings: Settings, select: str | None = None, **dbt_vars: Any) -> DbtRun:
    # cautious: a partial build only runs tests whose parents were ALL selected.
    cmd = ["build"] + (["--select", select, "--indirect-selection", "cautious"] if select else [])
    return run_dbt(settings, cmd, dbt_vars)


def query(settings: Settings, sql: str) -> list[tuple[Any, ...]]:
    con = duckdb.connect(settings.marts_db.as_posix())
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def failed(run: DbtRun) -> list[str]:
    return [n.unique_id for n in run.results if n.status not in ("success", "pass")]


def assert_rows_close(
    a: list[tuple[Any, ...]], b: list[tuple[Any, ...]], tol: float = 1e-9
) -> None:
    """Exact for counts, keys and labels; within `tol` for floats (parallel sums may differ
    in the last digits between runs)."""
    assert len(a) == len(b), (len(a), len(b))
    for ra, rb in zip(a, b, strict=True):
        assert len(ra) == len(rb)
        for va, vb in zip(ra, rb, strict=True):
            if isinstance(va, float) and isinstance(vb, float):
                assert abs(va - vb) <= tol, (ra, rb)
            else:
                assert va == vb, (ra, rb)
