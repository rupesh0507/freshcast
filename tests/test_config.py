from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from freshcast.config import Settings


def test_defaults_pin_a_full_commit_sha() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert len(s.hf_revision) == 40
    assert s.raw_dir == Path("data") / "raw" / s.hf_revision


def test_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRESHCAST_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FRESHCAST_SAMPLE_SEED", "7")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.data_dir == tmp_path
    assert s.sample_seed == 7
    assert s.raw_file("train") == tmp_path / "raw" / s.hf_revision / "data" / "train.parquet"


def test_rejects_unpinned_revision() -> None:
    with pytest.raises(ValidationError):
        Settings(hf_revision="main", _env_file=None)  # type: ignore[call-arg]
