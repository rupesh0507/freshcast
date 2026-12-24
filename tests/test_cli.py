from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from freshcast.cli import app
from freshcast.config import Settings
from freshcast.ingestion import download as download_mod
from tests.factory import make_split_pair, write_rows
from tests.test_download import FakeHub


def test_cli_download_uses_hub_and_reports_rows(
    project: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = tmp_path / "remote"
    train, evl = make_split_pair()
    write_rows(train, remote / "data" / "train.parquet")
    write_rows(evl, remote / "data" / "eval.parquet")
    (remote / "README.md").write_text("card", encoding="utf-8")
    monkeypatch.setattr(download_mod, "HuggingFaceHubClient", lambda *_: FakeHub(remote))

    result = CliRunner().invoke(app, ["download"])
    assert result.exit_code == 0, result.output
    assert "train rows=36 expected=4,500,000 [MISMATCH]" in result.output
    again = CliRunner().invoke(app, ["download"])
    assert "none (all files verified)" in again.output


def test_cli_info_redacts_token(project: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    result = CliRunner().invoke(app, ["info"])
    assert result.exit_code == 0
    assert project.hf_revision in result.output
    assert "hf_token" not in result.output
