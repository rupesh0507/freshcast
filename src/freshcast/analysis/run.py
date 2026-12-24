"""`freshcast analyse`: run the stockout questions on TRAIN data and write the report."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from freshcast.analysis import q1_hours
from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.logconfig import get_logger
from freshcast.storage.files import atomic_write_text
from freshcast.validation.runner import code_version

log = get_logger(__name__)

Runner = Callable[[AnalysisDB, Path], dict[str, Any]]
Renderer = Callable[[dict[str, Any]], str]

QUESTIONS: dict[str, tuple[Runner, Renderer]] = {
    "q1": (q1_hours.run, q1_hours.render),
}


def run_analysis(
    settings: Settings,
    only: list[str] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    if not settings.marts_db.exists():
        raise FileNotFoundError(
            f"marts database missing (run `freshcast build-marts`): {settings.marts_db}"
        )
    selected = only or list(QUESTIONS)
    unknown = [q for q in selected if q not in QUESTIONS]
    if unknown:
        raise ValueError(f"unknown questions {unknown}; choose from {list(QUESTIONS)}")
    fig_dir = settings.reports_dir / "figures"
    db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
    results: dict[str, Any] = {}
    try:
        for q in selected:
            log.info("analyse.question", question=q)
            results[q] = QUESTIONS[q][0](db, fig_dir)
    finally:
        db.close()
    return {
        "run_at_utc": now().isoformat(),
        "dataset_revision": settings.hf_revision,
        "code": code_version().model_dump(),
        "data": "TRAIN split only (2024-03-28 to 2024-06-25)",
        "questions": results,
    }


def render_report(payload: dict[str, Any]) -> str:
    code = payload["code"]
    head = [
        "# FreshCast stockout analysis (train only)",
        "",
        f"- Run at (UTC): {payload['run_at_utc']}",
        f"- Dataset revision: `{payload['dataset_revision']}`",
        f"- Code commit: `{code['commit']}`"
        + (" (uncommitted changes)" if code.get("dirty") else ""),
        f"- Data: {payload['data']}. Eval is never read.",
        "- Sales are normalised (not units or money). Sales in stockout hours are a lower bound "
        'on demand. Nothing here is "lost sales"; that needs Module 3.',
        "- Effects lead with 95% confidence intervals from cluster bootstraps (resampling "
        "stores, series or cities, never rows). These are associations, not causes.",
        "",
    ]
    body = [QUESTIONS[q][1](r) for q, r in payload["questions"].items()]
    return "\n".join(head + body)


def write_analysis(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    md = reports_dir / "stockout_analysis.md"
    js = reports_dir / "stockout_analysis.json"
    atomic_write_text(js, json.dumps(payload, indent=2, default=_default) + "\n")
    atomic_write_text(md, render_report(payload))
    return [md, js]


def _default(o: Any) -> Any:
    if hasattr(o, "isoformat"):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))
