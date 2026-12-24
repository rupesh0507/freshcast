"""Repeatable, revision-pinned download of FreshRetailNet-50K into the raw layer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from freshcast.config import SPLITS, Settings
from freshcast.ingestion.manifest import (
    EXPECTED_ROWS,
    FileEntry,
    Manifest,
    parquet_stats,
    read_manifest,
    write_manifest,
)
from freshcast.logconfig import get_logger
from freshcast.storage.files import sha256_file

log = get_logger(__name__)

CARD_FILE = "README.md"


def split_filename(split: str) -> str:
    return f"data/{split}.parquet"


DATASET_FILES: tuple[str, ...] = (*(split_filename(s) for s in SPLITS), CARD_FILE)


class HubClient(Protocol):
    """The two Hub operations we need; injectable so tests never touch the network."""

    def download(self, repo_id: str, filename: str, revision: str, local_dir: Path) -> Path: ...

    def remote_sha256(
        self, repo_id: str, filenames: list[str], revision: str
    ) -> dict[str, str]: ...


class HuggingFaceHubClient:
    def __init__(self, token: str | None = None) -> None:
        self._token = token

    def download(self, repo_id: str, filename: str, revision: str, local_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
                local_dir=local_dir,
                token=self._token,
            )
        )

    def remote_sha256(self, repo_id: str, filenames: list[str], revision: str) -> dict[str, str]:
        from huggingface_hub import HfApi
        from huggingface_hub.hf_api import RepoFile

        infos = HfApi(token=self._token).get_paths_info(
            repo_id, filenames, repo_type="dataset", revision=revision
        )
        out: dict[str, str] = {}
        for info in infos:
            if isinstance(info, RepoFile) and info.lfs is not None:
                out[info.path] = info.lfs.sha256
        return out


class DownloadIntegrityError(RuntimeError):
    """A downloaded file does not match the hash published by the Hub."""


@dataclass(frozen=True)
class DownloadResult:
    manifest: Manifest
    manifest_path: Path
    fetched: list[str]  # files actually (re)downloaded this run
    reused: list[str]  # files already present with a matching hash


def _file_is_verified(local: Path, rel: str, previous: Manifest | None) -> bool:
    if previous is None or not local.exists():
        return False
    for entry in previous.files:
        if entry.path == rel:
            return entry.size_bytes == local.stat().st_size and entry.sha256 == sha256_file(local)
    return False


def download_dataset(
    settings: Settings,
    client: HubClient | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> DownloadResult:
    """Download the pinned revision into ``data/raw/<revision>/`` and write ``manifest.json``.

    Idempotent: files whose hash matches the existing manifest are not fetched again, and
    files are always written to the same path (overwrite, never append).
    """
    hub = client or HuggingFaceHubClient(
        settings.hf_token.get_secret_value() if settings.hf_token else None
    )
    raw_dir = settings.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    previous = read_manifest(raw_dir)
    log.info("download.start", repo=settings.hf_repo_id, revision=settings.hf_revision)

    remote = hub.remote_sha256(settings.hf_repo_id, list(DATASET_FILES), settings.hf_revision)
    fetched: list[str] = []
    reused: list[str] = []
    entries: list[FileEntry] = []

    for rel in DATASET_FILES:
        local = raw_dir / Path(rel)
        if _file_is_verified(local, rel, previous):
            reused.append(rel)
            log.info("download.reuse", file=rel)
        else:
            hub.download(settings.hf_repo_id, rel, settings.hf_revision, raw_dir)
            fetched.append(rel)
            log.info("download.fetched", file=rel, bytes=local.stat().st_size)

        digest = sha256_file(local)
        remote_digest = remote.get(rel)
        if remote_digest is not None and remote_digest != digest:
            raise DownloadIntegrityError(f"{rel}: sha256 {digest} != hub {remote_digest}")

        entry = FileEntry(
            path=rel,
            size_bytes=local.stat().st_size,
            sha256=digest,
            remote_sha256=remote_digest,
            sha256_matches_remote=None if remote_digest is None else True,
        )
        split = next((s for s in SPLITS if split_filename(s) == rel), None)
        if split is not None:
            rows, groups = parquet_stats(local)
            entry.split = split
            entry.num_rows = rows
            entry.num_row_groups = groups
            entry.expected_rows = EXPECTED_ROWS[split]
            log.info("download.rows", split=split, rows=rows, expected=EXPECTED_ROWS[split])
        entries.append(entry)

    ts = now()
    manifest = Manifest(
        repo_id=settings.hf_repo_id,
        revision=settings.hf_revision,
        downloaded_at_utc=ts if fetched or previous is None else previous.downloaded_at_utc,
        verified_at_utc=ts,
        files=entries,
    )
    path = write_manifest(manifest, raw_dir)
    log.info("download.done", manifest=str(path), fetched=len(fetched), reused=len(reused))
    return DownloadResult(manifest=manifest, manifest_path=path, fetched=fetched, reused=reused)
