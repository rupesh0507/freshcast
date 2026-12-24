from __future__ import annotations

import math
from typing import Any

import pytest
from typer.testing import CliRunner

from freshcast.analysis.run import QUESTIONS, run_analysis, write_analysis
from freshcast.cli import app
from freshcast.config import Settings
from tests.factory import make_split_pair
from tests.marts_helpers import FIXED, build, failed, validate_rows


def _build(project: Settings, poison_eval: bool = False) -> None:
    train, evl = make_split_pair(n_stores=4, n_products=4, train_days=21, eval_days=3)
    if poison_eval:
        for r in evl:
            r["hours_sale"] = [v * 1000 + 5 for v in r["hours_sale"]]
            r["sale_amount"] = sum(r["hours_sale"])
            r["hours_stock_status"] = [1 - f for f in r["hours_stock_status"]]
            r["stock_hour6_22_cnt"] = sum(r["hours_stock_status"][6:22])
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)


def _assert_close(a: Any, b: Any, path: str = "") -> None:
    """Exact for counts, keys and labels; within 1e-9 for floats."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9, (path, a, b)
    else:
        assert a == b, (path, a, b)


def test_analysis_runs_and_renders(project: Settings) -> None:
    _build(project)
    payload = run_analysis(project, now=lambda: FIXED)
    assert set(payload["questions"]) == set(QUESTIONS)
    paths = write_analysis(payload, project.reports_dir)
    md = paths[0].read_text(encoding="utf-8")
    assert "Q1." in md and "train only" in md
    assert (project.reports_dir / "figures" / "q1_hours.png").exists()


def test_poisoned_eval_changes_nothing(project: Settings) -> None:
    """LEAKAGE RULE: every analysis output must be identical when eval is corrupted."""
    _build(project)
    clean = run_analysis(project, now=lambda: FIXED)["questions"]
    _build(project, poison_eval=True)
    poisoned = run_analysis(project, now=lambda: FIXED)["questions"]
    _assert_close(clean, poisoned)


def test_rerun_gives_same_results(project: Settings) -> None:
    _build(project)
    a = run_analysis(project, now=lambda: FIXED)["questions"]
    b = run_analysis(project, now=lambda: FIXED)["questions"]
    _assert_close(a, b)


def test_analyse_requires_marts_and_known_questions(project: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="build-marts"):
        run_analysis(project)
    _build(project)
    with pytest.raises(ValueError, match="unknown questions"):
        run_analysis(project, only=["q99"])
    out = CliRunner().invoke(app, ["analyse", "--only", "q1"])
    assert out.exit_code == 0, out.output
