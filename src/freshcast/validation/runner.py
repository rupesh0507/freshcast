"""Run every validation check, decide pass/fail, write reports and (if clean) the typed layer."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel

from freshcast.config import SPLITS, Settings
from freshcast.logconfig import get_logger
from freshcast.storage.duckdb import connect, sql_path
from freshcast.storage.files import sha256_file
from freshcast.validation.checks import integrity, plausibility, splits, stock, structure
from freshcast.validation.models import CheckConfig, CheckResult, Status
from freshcast.validation.typed_layer import write_typed

log = get_logger(__name__)


class CodeVersion(BaseModel):
    commit: str
    dirty: bool | None


class ValidationReport(BaseModel):
    run_at_utc: datetime
    duration_seconds: float
    dataset_repo: str
    dataset_revision: str
    code: CodeVersion
    inputs: dict[str, dict[str, Any]]
    config: dict[str, Any]
    overall_status: Status
    counts: dict[str, int]
    results: list[CheckResult]
    validated_outputs: dict[str, dict[str, Any]]

    def by_name(self, name: str, split: str) -> CheckResult:
        for r in self.results:
            if r.name == name and r.split == split:
                return r
        raise KeyError((name, split))


def code_version(cwd: Path | None = None) -> CodeVersion:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    try:
        return CodeVersion(
            commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain"))
        )
    except (OSError, subprocess.SubprocessError):
        return CodeVersion(commit="unknown", dirty=None)


def run_split_checks(
    con: duckdb.DuckDBPyConnection, rel: str, split: str, cfg: CheckConfig
) -> list[CheckResult]:
    out = [
        splits.check_profile(con, rel, split),
        structure.check_schema(con, rel, split),
        structure.check_schema_width(con, rel, split),
        structure.check_dates_parseable(con, rel, split, cfg),
        structure.check_nulls_required(con, rel, split),
        structure.check_nulls_optional(con, rel, split),
        structure.check_hourly_arrays(con, rel, split, cfg),
        integrity.check_duplicate_keys(con, rel, split, cfg),
        integrity.check_date_gaps(con, rel, split, cfg),
        integrity.check_negative_sales(con, rel, split, cfg),
        integrity.check_hourly_vs_daily(con, rel, split, cfg),
        stock.check_stock_flag_values(con, rel, split, cfg),
    ]
    semantics, sem = stock.check_stock_semantics(con, rel, split)
    out += [
        semantics,
        stock.check_stock_count_consistency(con, rel, split, cfg, sem),
        plausibility.check_discount_range(con, rel, split, cfg),
        plausibility.check_weather(con, rel, split, cfg),
        plausibility.check_store_single_city(con, rel, split, cfg),
        plausibility.check_product_single_category(con, rel, split, cfg),
    ]
    return out


def run_cross_checks(
    con: duckdb.DuckDBPyConnection, train: str, evl: str, cfg: CheckConfig
) -> list[CheckResult]:
    return [
        splits.check_split_date_overlap(con, train, evl, cfg),
        splits.check_split_contiguity(con, train, evl),
        splits.check_split_series_match(con, train, evl, cfg),
    ]


def overall_status(results: list[CheckResult]) -> Status:
    statuses = {r.status for r in results}
    if Status.FAIL in statuses:
        return Status.FAIL
    return Status.WARN if Status.WARN in statuses else Status.PASS


def run_validation(
    settings: Settings,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> ValidationReport:
    """Validate raw train/eval. Writes the typed layer only when there is no hard failure."""
    started = time.perf_counter()
    run_at = now()
    cfg = CheckConfig(settings.hourly_sum_abs_tol, settings.max_examples)
    raw = {s: settings.raw_file(s) for s in SPLITS}
    missing = [str(p) for p in raw.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"raw files missing (run `freshcast download`): {missing}")

    con = connect(settings.duckdb_memory_limit, settings.duckdb_threads, settings.duckdb_temp_dir)
    for split, path in raw.items():
        con.execute(f"CREATE VIEW {split} AS SELECT * FROM read_parquet({sql_path(path)})")

    results: list[CheckResult] = []
    for split in SPLITS:
        log.info("validate.split", split=split)
        results += run_split_checks(con, split, split, cfg)
    results += run_cross_checks(con, "train", "eval", cfg)
    status = overall_status(results)

    outputs: dict[str, dict[str, Any]] = {}
    if status is not Status.FAIL:
        for split in SPLITS:
            out = settings.validated_dir / f"{split}.parquet"
            n = write_typed(con, split, out)
            outputs[split] = {"path": out.as_posix(), "rows": n}
            log.info("validate.typed_written", split=split, rows=n)
    else:
        # Stale outputs from an earlier clean run must not outlive a failing validation.
        stale = [settings.validated_dir / f"{s}.parquet" for s in SPLITS]
        removed = [p.as_posix() for p in stale if p.exists()]
        for p in stale:
            p.unlink(missing_ok=True)
        if removed:
            outputs["removed_stale"] = {"paths": removed}
        log.error("validate.hard_failure", note="validated layer NOT written", removed=removed)
    con.close()

    counts = {s.value: sum(r.status is s for r in results) for s in Status}
    return ValidationReport(
        run_at_utc=run_at,
        duration_seconds=round(time.perf_counter() - started, 2),
        dataset_repo=settings.hf_repo_id,
        dataset_revision=settings.hf_revision,
        code=code_version(),
        inputs={
            s: {"path": p.as_posix(), "sha256": sha256_file(p), "bytes": p.stat().st_size}
            for s, p in raw.items()
        },
        config={
            "hourly_sum_abs_tol": settings.hourly_sum_abs_tol,
            "max_examples": settings.max_examples,
            "duckdb_memory_limit": settings.duckdb_memory_limit,
            "duckdb_threads": settings.duckdb_threads,
        },
        overall_status=status,
        counts=counts,
        results=results,
        validated_outputs=outputs,
    )
