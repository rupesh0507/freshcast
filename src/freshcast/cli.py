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
def sample(
    n_series: int | None = typer.Option(None, help="Number of series (default from settings)."),
    seed: int | None = typer.Option(None, help="Random seed (default from settings)."),
) -> None:
    """Write a fixed-seed sample of complete series (train and eval in separate files)."""
    from freshcast.sampling.sample import build_sample, comparison_rows

    settings = get_settings()
    n = n_series if n_series is not None else settings.sample_n_series
    s = seed if seed is not None else settings.sample_seed
    result = build_sample(settings, n, s)
    m = result.manifest
    typer.echo(f"series   : {m.n_series} of {m.eligible_series} complete (seed={m.seed})")
    typer.echo(f"keys hash: {m.keys_sha256}")
    for split, path in m.files.items():
        typer.echo(f"{split:<5}    : {path} ({m.sample[split].rows:,} rows)")
    typer.echo(f"{'split':<6}{'metric':<24}{'sample':>12}{'full':>12}")
    for row in comparison_rows(m):
        typer.echo(
            f"{row['split']:<6}{row['metric']:<24}{row['sample']:>12.4f}{row['full']:>12.4f}"
        )
    typer.echo(f"manifest : {result.manifest_path}")


@app.command("build-marts")
def build_marts_cmd() -> None:
    """Build the dbt SQL layer (DuckDB file) from the validated layer and run all dbt tests."""
    from freshcast.marts.build import InsufficientDiskError, build_marts, write_build_report

    settings = get_settings()
    try:
        report = build_marts(settings)
    except InsufficientDiskError as exc:
        typer.echo(f"STOPPED: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    paths = write_build_report(report, settings.reports_dir)
    typer.echo(f"dbt      : {'SUCCESS' if report.success else 'FAILED'} {report.dbt_counts}")
    typer.echo(f"time     : {report.duration_seconds} s   peak RSS: {report.peak_rss_mb:,.0f} MB")
    typer.echo(f"database : {report.db_path} ({report.db_size_mb:,.1f} MB)")
    for table, n in report.row_counts.items():
        typer.echo(f"  {table:<22}{n:>14,}")
    for f in report.dbt_failures:
        typer.echo(f"[{f.status.upper()}] {f.unique_id}: {f.message}")
    for p in paths:
        typer.echo(f"report   : {p}")
    if not report.success:
        raise typer.Exit(code=1)


@app.command()
def analyse(
    only: str | None = typer.Option(None, help="Comma-separated questions, e.g. q1,q4."),
) -> None:
    """Answer the stockout questions on TRAIN data; write reports/stockout_analysis.md."""
    from freshcast.analysis.run import run_analysis, write_analysis

    settings = get_settings()
    selected = [q.strip() for q in only.split(",")] if only else None
    payload = run_analysis(settings, selected)
    for p in write_analysis(payload, settings.reports_dir):
        typer.echo(f"report : {p}")


@app.command("evaluate-recovery")
def evaluate_recovery_cmd(
    window: str = typer.Option("tune", help="Window to evaluate (Test needs --final)."),
    methods: str = typer.Option("1,2,3,4,4b", help="Comma-separated methods."),
    series_sample: int | None = typer.Option(None, help="Deterministic sample of N series."),
    final: bool = typer.Option(False, help="Final, one-time Test run."),
) -> None:
    """Score demand-recovery methods on fake stockouts (TRAIN split only).

    `--window test --final` is the one-time Test run (methods 1-4, ADR 0003); it is refused
    if its report already exists."""
    settings = get_settings()
    wanted = tuple(m.strip() for m in methods.split(","))
    if final:
        from freshcast.recovery.final import record_path, run_final
        from freshcast.recovery.report import write_final

        if window != "test":
            raise typer.BadParameter("--final is only for --window test")
        payload = run_final(settings, wanted, series_sample)
        paths = write_final(payload, settings.reports_dir, record_path(settings))
    else:
        from freshcast.recovery.evaluate import run_evaluation
        from freshcast.recovery.report import write

        paths = write(run_evaluation(settings, window, wanted, series_sample), settings.reports_dir)
    for p in paths:
        typer.echo(f"report : {p}")


@app.command("recover")
def recover_cmd(
    series_sample: int | None = typer.Option(None, help="Deterministic sample of N series."),
) -> None:
    """Recover hidden demand on real TRAIN stockouts with method 3 (after the final Test run)."""
    from freshcast.recovery.recover import run_recover
    from freshcast.recovery.report import write_recovery

    settings = get_settings()
    for p in write_recovery(run_recover(settings, series_sample), settings.reports_dir):
        typer.echo(f"report : {p}")


@app.command("check-episodes")
def check_episodes_cmd(
    n_random: int = typer.Option(200, help="Randomly chosen series (fixed seed)."),
    n_longest: int = typer.Option(20, help="Series with the longest episodes."),
    seed: int = typer.Option(20261224, help="Seed for the random choice."),
) -> None:
    """Rebuild episodes in plain Python from the RAW files and compare with the SQL table."""
    from freshcast.analysis.episode_check import check_episodes
    from freshcast.storage.files import atomic_write_text

    settings = get_settings()
    report = check_episodes(settings, n_random, n_longest, seed)
    path = settings.reports_dir / "episode_check.json"
    atomic_write_text(path, report.model_dump_json(indent=2) + "\n")
    typer.echo(f"series checked : {report.series_checked} ({n_random} random, seed {seed}, "
               f"+ {n_longest} longest)")  # fmt: skip
    typer.echo(f"episodes       : python={report.python_episodes:,} sql={report.sql_episodes:,} "
               f"matched={report.matched:,}")  # fmt: skip
    typer.echo(f"result         : {'MATCH' if report.ok else 'MISMATCH'}  -> {path}")
    for m in report.mismatches[:10]:
        typer.echo(f"  {m}")
    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def info() -> None:
    """Print the effective configuration (secrets redacted)."""
    settings = get_settings()
    typer.echo(settings.model_dump_json(indent=2, exclude={"hf_token"}))


if __name__ == "__main__":  # pragma: no cover
    app()


@app.command("build-panel")
def build_panel_cmd(
    series_sample: int | None = typer.Option(None, help="Deterministic sample of N series."),
) -> None:
    """Module 4 M4.1: daily panel (targets a, b, c) and the June trend check (TRAIN only)."""
    from freshcast.forecast.run import run_panel, write

    settings = get_settings()
    for p in write(run_panel(settings, series_sample), settings.reports_dir):
        typer.echo(f"report : {p}")


@app.command("backtest-baselines")
def backtest_baselines_cmd(
    series_sample: int | None = typer.Option(None, help="Deterministic sample of N series."),
) -> None:
    """Module 4 M4.2: baselines on targets a, b, c, scored per fold on in-stock hours (TRAIN)."""
    from freshcast.forecast.baselines import run_baselines, write

    settings = get_settings()
    for p in write(run_baselines(settings, series_sample), settings.reports_dir):
        typer.echo(f"report : {p}")


@app.command("backtest-lgbm")
def backtest_lgbm_cmd(
    series_sample: int | None = typer.Option(None, help="Deterministic sample of N series."),
) -> None:
    """Module 4 M4.3: LightGBM on targets a, b, c vs the best baseline ma7_c (TRAIN only)."""
    from freshcast.forecast.gbm_run import run_lgbm, write

    settings = get_settings()
    for p in write(run_lgbm(settings, series_sample), settings.reports_dir):
        typer.echo(f"report : {p}")
