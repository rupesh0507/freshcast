from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest
from typer.testing import CliRunner

from freshcast.cli import app
from freshcast.config import Settings
from freshcast.validation.models import Severity, Status, make_result
from freshcast.validation.report import render_markdown, write_reports
from freshcast.validation.runner import code_version, overall_status, run_validation
from tests.factory import make_split_pair, write_rows

FIXED = datetime(2026, 1, 1, tzinfo=UTC)


def test_clean_run_writes_typed_layer(project: Settings) -> None:
    report = run_validation(project, now=lambda: FIXED)
    assert report.counts["fail"] == 0
    # Fixture mirrors the real file: int64 stock list -> width warning only.
    assert report.by_name("schema_type_width", "train").status is Status.WARN
    assert report.overall_status is Status.WARN
    out = project.validated_dir / "train.parquet"
    assert report.validated_outputs["train"]["rows"] == 36
    types = {
        r[0]: r[1] for r in duckdb.sql(f"DESCRIBE SELECT * FROM '{out.as_posix()}'").fetchall()
    }
    assert types["dt"] == "DATE"
    assert types["hours_stock_status"] == "INTEGER[]"


def test_rerun_overwrites_without_duplicating(project: Settings) -> None:
    run_validation(project, now=lambda: FIXED)
    run_validation(project, now=lambda: FIXED)
    out = (project.validated_dir / "eval.parquet").as_posix()
    assert duckdb.sql(f"SELECT count(*) FROM '{out}'").fetchall() == [(12,)]
    assert sorted(p.name for p in project.validated_dir.iterdir()) == [
        "eval.parquet",
        "train.parquet",
    ]


def test_hard_failure_blocks_and_removes_stale_layer(project: Settings) -> None:
    run_validation(project, now=lambda: FIXED)
    assert (project.validated_dir / "train.parquet").exists()
    train, _ = make_split_pair()
    train.append(dict(train[0]))  # duplicate key -> hard failure
    write_rows(train, project.raw_file("train"))
    report = run_validation(project, now=lambda: FIXED)
    assert report.overall_status is Status.FAIL
    assert report.by_name("duplicate_keys", "train").status is Status.FAIL
    assert not (project.validated_dir / "train.parquet").exists()
    assert "removed_stale" in report.validated_outputs
    assert "Not written" in render_markdown(report)


def test_missing_raw_files_raise(project: Settings) -> None:
    project.raw_file("eval").unlink()
    with pytest.raises(FileNotFoundError, match="freshcast download"):
        run_validation(project)


def test_reports_json_md_and_latest_are_idempotent(project: Settings) -> None:
    report = run_validation(project, now=lambda: FIXED)
    first = write_reports(report, project.reports_dir)
    second = write_reports(report, project.reports_dir)
    assert first == second
    names = sorted(p.name for p in project.reports_dir.iterdir())
    assert names == [
        "validation_20260101T000000Z.json",
        "validation_20260101T000000Z.md",
        "validation_latest.json",
        "validation_latest.md",
    ]
    data = json.loads((project.reports_dir / "validation_latest.json").read_text(encoding="utf-8"))
    assert data["dataset_revision"] == project.hf_revision
    assert "commit" in data["code"]
    md = (project.reports_dir / "validation_latest.md").read_text(encoding="utf-8")
    assert project.hf_revision in md
    assert "stock_status_semantics" in md


def test_overall_status_precedence() -> None:
    p = make_result("a", "train", Severity.HARD, False, "")
    w = make_result("b", "train", Severity.WARNING, True, "")
    f = make_result("c", "train", Severity.HARD, True, "")
    i = make_result("d", "train", Severity.INFO, True, "")
    assert i.status is Status.PASS
    assert overall_status([p, i]) is Status.PASS
    assert overall_status([p, w]) is Status.WARN
    assert overall_status([p, w, f]) is Status.FAIL


def test_code_version_outside_git(tmp_path: Path) -> None:
    v = code_version(cwd=tmp_path)
    assert v.commit == "unknown" or len(v.commit) == 40


def test_cli_validate_exit_codes(project: Settings) -> None:
    runner = CliRunner()
    ok = runner.invoke(app, ["validate"])
    assert ok.exit_code == 0, ok.output
    assert "overall: WARN" in ok.output
    train, _ = make_split_pair()
    train[0]["sale_amount"] = -1.0
    write_rows(train, project.raw_file("train"))
    bad = runner.invoke(app, ["validate"])
    assert bad.exit_code == 1
    assert "negative_sales" in bad.output
