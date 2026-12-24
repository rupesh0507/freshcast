"""Download manifest: what was fetched, from which pinned revision, with hashes and row counts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
from pydantic import BaseModel

from freshcast.storage.files import atomic_write_text

MANIFEST_NAME = "manifest.json"

# Published split sizes from the dataset card (dataset_info.splits.num_examples).
EXPECTED_ROWS: dict[str, int] = {"train": 4_500_000, "eval": 350_000}


class FileEntry(BaseModel):
    path: str  # posix path relative to the raw revision folder
    size_bytes: int
    sha256: str
    remote_sha256: str | None = None
    sha256_matches_remote: bool | None = None
    split: str | None = None
    num_rows: int | None = None
    expected_rows: int | None = None
    num_row_groups: int | None = None

    @property
    def rows_match(self) -> bool | None:
        if self.num_rows is None or self.expected_rows is None:
            return None
        return self.num_rows == self.expected_rows


class Manifest(BaseModel):
    repo_id: str
    revision: str
    license: str = "CC BY 4.0"
    downloaded_at_utc: datetime
    verified_at_utc: datetime
    files: list[FileEntry]

    def entry(self, split: str) -> FileEntry:
        for f in self.files:
            if f.split == split:
                return f
        raise KeyError(split)


def parquet_stats(path: Path) -> tuple[int, int]:
    """(num_rows, num_row_groups) from the Parquet footer only; no data pages are read."""
    meta = pq.ParquetFile(path).metadata
    return int(meta.num_rows), int(meta.num_row_groups)


def write_manifest(manifest: Manifest, raw_dir: Path) -> Path:
    path = raw_dir / MANIFEST_NAME
    atomic_write_text(path, manifest.model_dump_json(indent=2) + "\n")
    return path


def read_manifest(raw_dir: Path) -> Manifest | None:
    path = raw_dir / MANIFEST_NAME
    if not path.exists():
        return None
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
