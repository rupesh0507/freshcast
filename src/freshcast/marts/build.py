"""`freshcast build-marts`: disk check, dbt build, peak memory, sizes, counts, fingerprints."""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import psutil
import pyarrow.parquet as pq
from pydantic import BaseModel

from freshcast.config import SPLITS, Settings
from freshcast.logconfig import get_logger
from freshcast.marts.dbt_runner import NodeResult, run_dbt
from freshcast.marts.fingerprint import SPECS, Fingerprint, fingerprint
from freshcast.storage.files import atomic_write_text
from freshcast.validation.runner import CodeVersion, code_version

log = get_logger(__name__)

EPISODE_BUCKETS = ((1, 1), (2, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 10**9))


class InsufficientDiskError(RuntimeError):
    pass


class BuildReport(BaseModel):
    run_at_utc: datetime
    success: bool
    duration_seconds: float
    peak_rss_mb: float
    db_path: str
    db_size_mb: float
    free_disk_gb_before: float
    dataset_revision: str
    code: CodeVersion
    versions: dict[str, str]
    duckdb_memory_limit: str
    duckdb_threads: int
    expected_daily_rows: int
    row_counts: dict[str, int]
    fingerprints: dict[str, Fingerprint]
    episode_summary: dict[str, Any]
    dbt_counts: dict[str, int]
    dbt_failures: list[NodeResult]
    dbt_exception: str | None


def free_disk_gb(path: Path) -> float:
    probe = path.resolve()
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9


def check_disk(settings: Settings) -> float:
    free = free_disk_gb(settings.data_dir)
    if free < settings.min_free_disk_gb:
        raise InsufficientDiskError(
            f"Only {free:.1f} GB free on the drive holding {settings.data_dir}; "
            f"build-marts needs at least {settings.min_free_disk_gb:.1f} GB "
            "(set FRESHCAST_MIN_FREE_DISK_GB to change). Free space and retry."
        )
    return free


def expected_daily_rows(settings: Settings) -> int:
    total = 0
    for split in SPLITS:
        path = settings.validated_dir / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"validated layer missing (run `freshcast validate`): {path}")
        total += int(pq.ParquetFile(path).metadata.num_rows)
    return total


@contextmanager
def peak_rss(interval: float = 0.2) -> Iterator[Callable[[], float]]:
    """Sample this process's resident memory in a background thread; yields a getter (MB)."""
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            stop.wait(interval)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield lambda: peak[0] / 2**20
    finally:
        stop.set()
        thread.join()


def episode_summary(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in SPLITS:
        row = con.execute(
            """SELECT count(*), sum(n_hours), avg(n_hours),
                      quantile_cont(n_hours, [0.5, 0.9, 0.99]), max(n_hours),
                      avg(crosses_midnight::INT), sum(left_censored::INT),
                      sum(right_censored::INT), avg((n_daytime_hours = 0)::INT)
               FROM fct_stockout_episode WHERE split = ?""",
            [split],
        ).fetchone()
        assert row is not None
        buckets = {}
        for lo, hi in EPISODE_BUCKETS:
            n = con.execute(
                "SELECT count(*) FROM fct_stockout_episode"
                " WHERE split = ? AND n_hours BETWEEN ? AND ?",
                [split, lo, hi],
            ).fetchone()
            buckets[f"{lo}-{hi}" if hi < 10**9 else f">={lo}"] = int(n[0]) if n else 0
        out[split] = {
            "episodes": int(row[0]),
            "stockout_hours": int(row[1] or 0),
            "mean_hours": row[2],
            "p50_p90_p99_hours": row[3],
            "max_hours": row[4],
            "share_crossing_midnight": row[5],
            "left_censored": int(row[6] or 0),
            "right_censored": int(row[7] or 0),
            "share_night_only": row[8],
            "length_buckets_hours": buckets,
        }
    return out


def _remove_db(path: Path) -> None:
    path.unlink(missing_ok=True)
    path.with_name(path.name + ".wal").unlink(missing_ok=True)


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {p: version(p) for p in ("dbt-core", "dbt-duckdb", "duckdb")}


def build_marts(
    settings: Settings, now: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> BuildReport:
    """Run `dbt build` on the validated layer and measure it. Raises if disk is too low."""
    free = check_disk(settings)
    expected = expected_daily_rows(settings)
    run_at = now()
    log.info("build_marts.start", expected_daily_rows=expected, free_disk_gb=round(free, 1))
    started = time.perf_counter()
    # Build into a fresh file, then rename: no stale tables, honest file size, and readers
    # never see a half-built database.
    building = settings.marts_dir / "freshcast.building.duckdb"
    _remove_db(building)
    with peak_rss() as get_peak:
        run = run_dbt(settings, ["build"], {"expected_daily_rows": expected}, db_path=building)
        duration = time.perf_counter() - started
        peak = get_peak()

    row_counts: dict[str, int] = {}
    prints: dict[str, Fingerprint] = {}
    episodes: dict[str, Any] = {}
    db = building
    if db.exists():
        con = duckdb.connect(db.as_posix(), read_only=True)
        try:
            existing = {
                r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()
            }
            existing |= {
                r[0] for r in con.execute("SELECT view_name FROM duckdb_views()").fetchall()
            }
            for table, spec in SPECS.items():
                if table in existing:
                    prints[table] = fingerprint(con, table, spec)
                    row_counts[table] = prints[table].rows
            if "fct_stockout_episode" in existing:
                episodes = episode_summary(con)
        finally:
            con.close()

    final = settings.marts_db
    if run.success:
        _remove_db(final)
        building.replace(final)
        db = final
    else:
        # A failed build must not leave an older database looking current.
        failed_db = settings.marts_dir / "freshcast.failed.duckdb"
        _remove_db(failed_db)
        if building.exists():
            building.replace(failed_db)
        _remove_db(final)
        db = failed_db
        log.error("build_marts.failed", kept_for_inspection=failed_db.as_posix())

    counts: dict[str, int] = {}
    for n in run.results:
        counts[n.status] = counts.get(n.status, 0) + 1
    failures = [n for n in run.results if n.status not in ("success", "pass")]
    wal = db.with_name(db.name + ".wal")
    size = (db.stat().st_size if db.exists() else 0) + (wal.stat().st_size if wal.exists() else 0)
    return BuildReport(
        run_at_utc=run_at,
        success=run.success,
        duration_seconds=round(duration, 1),
        peak_rss_mb=round(peak, 0),
        db_path=db.as_posix(),
        db_size_mb=round(size / 2**20, 1),
        free_disk_gb_before=round(free, 1),
        dataset_revision=settings.hf_revision,
        code=code_version(),
        versions=_versions(),
        duckdb_memory_limit=settings.duckdb_memory_limit,
        duckdb_threads=settings.duckdb_threads,
        expected_daily_rows=expected,
        row_counts=row_counts,
        fingerprints=prints,
        episode_summary=episodes,
        dbt_counts=counts,
        dbt_failures=failures,
        dbt_exception=run.exception,
    )


def write_build_report(report: BuildReport, reports_dir: Path) -> list[Path]:
    stamp = report.run_at_utc.strftime("%Y%m%dT%H%M%SZ")
    payload = report.model_dump_json(indent=2) + "\n"
    paths = [reports_dir / f"build_marts_{stamp}.json", reports_dir / "build_marts_latest.json"]
    for p in paths:
        atomic_write_text(p, payload)
    return paths
