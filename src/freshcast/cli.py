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
def info() -> None:
    """Print the effective configuration (secrets redacted)."""
    settings = get_settings()
    typer.echo(settings.model_dump_json(indent=2, exclude={"hf_token"}))


if __name__ == "__main__":  # pragma: no cover
    app()
