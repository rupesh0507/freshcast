"""Render a ValidationReport as JSON and readable Markdown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from freshcast.storage.files import atomic_write_text
from freshcast.validation.models import CheckResult, Status
from freshcast.validation.runner import ValidationReport

_ICON = {Status.PASS: "PASS", Status.WARN: "WARN", Status.FAIL: "FAIL"}


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, dict | list):
        return "`" + json.dumps(value, separators=(",", ":")) + "`"
    return str(value)


def _metrics_table(metrics: dict[str, Any]) -> list[str]:
    lines = ["| metric | value |", "|---|---|"]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in metrics.items() if k != "observed"]
    return lines


def _check_section(r: CheckResult) -> list[str]:
    lines = [f"### {_ICON[r.status]} `{r.name}` ({r.split}, {r.severity.value})", "", r.message, ""]
    lines += _metrics_table(r.metrics)
    if r.examples:
        lines += ["", "Examples (first rows only):", "", "```json"]
        lines += [json.dumps(e, separators=(",", ":")) for e in r.examples]
        lines += ["```"]
    return [*lines, ""]


def render_markdown(report: ValidationReport) -> str:
    code = report.code.commit + (" (uncommitted changes)" if report.code.dirty else "")
    lines = [
        "# FreshCast validation report",
        "",
        f"- **Overall status:** {_ICON[report.overall_status]}",
        f"- **Run at (UTC):** {report.run_at_utc.isoformat()}",
        f"- **Duration:** {report.duration_seconds} s",
        f"- **Dataset:** {report.dataset_repo} @ `{report.dataset_revision}`",
        f"- **Code commit:** `{code}`",
        f"- **Checks:** {report.counts.get('pass', 0)} pass, "
        f"{report.counts.get('warn', 0)} warn, {report.counts.get('fail', 0)} fail",
        "",
        "Hard failures block the validated layer. Warnings are reported only. "
        "No rows are ever dropped or modified.",
        "",
        "## Inputs",
        "",
        "| split | sha256 | bytes |",
        "|---|---|---|",
    ]
    lines += [f"| {s} | `{i['sha256']}` | {i['bytes']:,} |" for s, i in report.inputs.items()]
    lines += [
        "",
        "## Summary",
        "",
        "| status | check | split | severity | message |",
        "|---|---|---|---|---|",
    ]
    order = {Status.FAIL: 0, Status.WARN: 1, Status.PASS: 2}
    for r in sorted(report.results, key=lambda r: order[r.status]):
        lines.append(
            f"| {_ICON[r.status]} | `{r.name}` | {r.split} | {r.severity.value} | {r.message} |"
        )
    lines += ["", "## Validated layer", ""]
    written = {k: v for k, v in report.validated_outputs.items() if k != "removed_stale"}
    if written:
        lines += [f"- `{o['path']}`: {o['rows']:,} rows" for o in written.values()]
    else:
        lines.append("- **Not written** because at least one hard check failed.")
    if "removed_stale" in report.validated_outputs:
        stale = report.validated_outputs["removed_stale"]["paths"]
        lines.append(f"- Removed stale outputs from an earlier run: {stale}")
    lines += ["", "## Details", ""]
    for r in report.results:
        lines += _check_section(r)
    return "\n".join(lines).rstrip() + "\n"


def write_reports(report: ValidationReport, reports_dir: Path) -> list[Path]:
    """Write timestamped and *_latest JSON + Markdown. Same run timestamp => same files."""
    stamp = report.run_at_utc.strftime("%Y%m%dT%H%M%SZ")
    payload = report.model_dump_json(indent=2) + "\n"
    markdown = render_markdown(report)
    written: list[Path] = []
    for stem in (f"validation_{stamp}", "validation_latest"):
        for suffix, text in ((".json", payload), (".md", markdown)):
            path = reports_dir / f"{stem}{suffix}"
            atomic_write_text(path, text)
            written.append(path)
    return written
