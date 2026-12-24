from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from freshcast.config import Settings
from freshcast.ingestion.download import DATASET_FILES, DownloadIntegrityError, download_dataset
from freshcast.ingestion.manifest import read_manifest
from freshcast.storage.files import sha256_file
from tests.factory import make_split_pair, write_rows


class FakeHub:
    """Serves files from a local 'remote' folder and counts downloads."""

    def __init__(self, remote: Path, corrupt_hash: bool = False) -> None:
        self.remote = remote
        self.calls: list[str] = []
        self.corrupt_hash = corrupt_hash

    def download(self, repo_id: str, filename: str, revision: str, local_dir: Path) -> Path:
        self.calls.append(filename)
        dest = local_dir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.remote / filename, dest)
        return dest

    def remote_sha256(self, repo_id: str, filenames: list[str], revision: str) -> dict[str, str]:
        out = {f: sha256_file(self.remote / f) for f in filenames if f.endswith(".parquet")}
        if self.corrupt_hash:
            out = dict.fromkeys(out, "0" * 64)
        return out


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    root = tmp_path / "remote"
    train, evl = make_split_pair()
    write_rows(train, root / "data" / "train.parquet")
    write_rows(evl, root / "data" / "eval.parquet")
    (root / "README.md").write_text("card", encoding="utf-8")
    return root


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", _env_file=None)  # type: ignore[call-arg]


def _clock(ts: str) -> datetime:
    return datetime.fromisoformat(ts).replace(tzinfo=UTC)


def test_download_writes_manifest_with_hashes_and_rows(remote: Path, settings: Settings) -> None:
    hub = FakeHub(remote)
    result = download_dataset(settings, client=hub, now=lambda: _clock("2026-01-01T00:00:00"))

    assert sorted(result.fetched) == sorted(DATASET_FILES)
    m = result.manifest
    assert m.revision == settings.hf_revision
    train = m.entry("train")
    assert train.num_rows == 36  # 2 stores x 3 products x 6 days
    assert train.sha256 == sha256_file(remote / "data" / "train.parquet")
    assert train.sha256_matches_remote is True
    assert train.rows_match is False  # tiny fixture != published 4.5M rows
    assert read_manifest(settings.raw_dir) == m


def test_rerun_does_not_refetch_or_duplicate(remote: Path, settings: Settings) -> None:
    hub = FakeHub(remote)
    first = download_dataset(settings, client=hub, now=lambda: _clock("2026-01-01T00:00:00"))
    second = download_dataset(settings, client=hub, now=lambda: _clock("2026-01-02T00:00:00"))

    assert second.fetched == []
    assert sorted(second.reused) == sorted(DATASET_FILES)
    assert len(hub.calls) == len(DATASET_FILES)  # only the first run downloaded
    assert second.manifest.downloaded_at_utc == first.manifest.downloaded_at_utc
    assert second.manifest.verified_at_utc > first.manifest.verified_at_utc
    assert len(second.manifest.files) == len(DATASET_FILES)
    parquet_files = list(settings.raw_dir.rglob("*.parquet"))
    assert len(parquet_files) == 2


def test_tampered_local_file_is_refetched(remote: Path, settings: Settings) -> None:
    hub = FakeHub(remote)
    download_dataset(settings, client=hub)
    settings.raw_file("eval").write_bytes(b"corrupted")
    result = download_dataset(settings, client=hub)
    assert result.fetched == ["data/eval.parquet"]


def test_hash_mismatch_with_hub_is_an_error(remote: Path, settings: Settings) -> None:
    with pytest.raises(DownloadIntegrityError):
        download_dataset(settings, client=FakeHub(remote, corrupt_hash=True))
