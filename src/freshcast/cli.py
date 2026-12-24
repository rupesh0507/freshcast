"""FreshCast command-line interface: download, validate, sample."""

from __future__ import annotations

import typer

from freshcast.config import get_settings
from freshcast.logconfig import configure_logging

app = typer.Typer(add_completion=False, no_args_is_help=True, help="FreshCast Module 1 data tools.")


@app.callback()
def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)


@app.command()
def download() -> None:
    """Download the pinned dataset revision into data/raw and write manifest.json."""
    from freshcast.ingestion.download import download_dataset

    result = download_dataset(get_settings())
    m = result.manifest
    typer.echo(f"revision : {m.revision}")
    typer.echo(f"manifest : {result.manifest_path}")
    typer.echo(f"fetched  : {result.fetched or 'none (all files verified)'}")
    for f in m.files:
        if f.split is None:
            continue
        status = "OK" if f.rows_match else "MISMATCH"
        typer.echo(f"{f.split:<5} rows={f.num_rows:,} expected={f.expected_rows:,} [{status}]")


@app.command()
def validate() -> None:
    """Validate raw data; write JSON + Markdown reports and, if no hard failure, typed Parquet."""
    from freshcast.validation.models import Status
    from freshcast.validation.report import write_reports
    from freshcast.validation.runner import run_validation

    settings = get_settings()
    report = run_validation(settings)
    paths = write_reports(report, settings.reports_dir)
    for r in report.results:
        if r.status is not Status.PASS:
            typer.echo(f"[{r.status.value.upper()}] {r.split:<10} {r.name}: {r.message}")
    typer.echo(f"overall: {report.overall_status.value.upper()}  counts: {report.counts}")
    for p in paths:
        typer.echo(f"report : {p}")
    if report.overall_status is Status.FAIL:
        raise typer.Exit(code=1)


@app.command()
def info() -> None:
    """Print the effective configuration (secrets redacted)."""
    settings = get_settings()
    typer.echo(settings.model_dump_json(indent=2, exclude={"hf_token"}))


if __name__ == "__main__":  # pragma: no cover
    app()
