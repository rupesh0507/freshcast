"""Run dbt in-process against the FreshCast project with paths and limits from Settings."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from freshcast.config import Settings

TRACKING_ENV = {"DBT_SEND_ANONYMOUS_USAGE_STATS": "False", "DO_NOT_TRACK": "1"}


@dataclass(frozen=True)
class NodeResult:
    unique_id: str
    resource_type: str  # "model", "test", "seed", ...
    status: str  # "success", "pass", "fail", "error", "warn", "skipped"
    failures: int | None
    execution_time: float
    message: str | None


@dataclass(frozen=True)
class DbtRun:
    success: bool
    results: list[NodeResult]
    exception: str | None


def dbt_env(settings: Settings, db_path: Path | None = None) -> dict[str, str]:
    """Environment consumed by dbt/profiles.yml (absolute paths, so cwd does not matter)."""
    temp_dir = (settings.marts_dir / "tmp").resolve()
    return {
        **TRACKING_ENV,
        "FRESHCAST_DBT_DB_PATH": (db_path or settings.marts_db).resolve().as_posix(),
        "FRESHCAST_DBT_TEMP_DIR": temp_dir.as_posix(),
        "FRESHCAST_DUCKDB_MEMORY_LIMIT": settings.duckdb_memory_limit,
        "FRESHCAST_DUCKDB_THREADS": str(settings.duckdb_threads),
    }


def dbt_args(
    settings: Settings, command: list[str], dbt_vars: dict[str, Any] | None = None
) -> list[str]:
    project = settings.dbt_project_dir.resolve()
    merged = {"validated_dir": settings.validated_dir.resolve().as_posix(), **(dbt_vars or {})}
    return [
        *command,
        "--project-dir",
        project.as_posix(),
        "--profiles-dir",
        project.as_posix(),
        "--target-path",
        (settings.marts_dir / "dbt_target").resolve().as_posix(),
        "--log-path",
        (settings.marts_dir / "dbt_logs").resolve().as_posix(),
        "--vars",
        json.dumps(merged),
        "--no-use-colors",
    ]


def _release_duckdb() -> None:
    """Close the DuckDB instance dbt-duckdb caches per process.

    Otherwise any later connection to the same file with other settings (our own queries,
    a second dbt run with different limits) fails with "different configuration".
    """
    from dbt.adapters.duckdb.connections import DuckDBConnectionManager as Mgr

    with Mgr._LOCK:
        if Mgr._ENV is not None:
            Mgr._ENV.close()  # type: ignore[no-untyped-call]  # dbt-duckdb is untyped
            Mgr._ENV = None


def run_dbt(
    settings: Settings,
    command: list[str],
    dbt_vars: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> DbtRun:
    """Invoke dbt with tracking off and all output kept under data/marts/<revision>/."""
    from dbt.cli.main import dbtRunner

    settings.marts_dir.mkdir(parents=True, exist_ok=True)
    (settings.marts_dir / "tmp").mkdir(parents=True, exist_ok=True)
    env = dbt_env(settings, db_path)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        res = dbtRunner().invoke(dbt_args(settings, command, dbt_vars))
    finally:
        _release_duckdb()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    nodes: list[NodeResult] = []
    for r in getattr(res.result, "results", None) or []:
        node = r.node
        nodes.append(
            NodeResult(
                unique_id=node.unique_id,
                resource_type=str(node.resource_type),
                status=str(r.status),
                failures=r.failures,
                execution_time=round(float(r.execution_time or 0.0), 3),
                message=r.message,
            )
        )
    return DbtRun(
        success=bool(res.success),
        results=nodes,
        exception=None if res.exception is None else str(res.exception),
    )
