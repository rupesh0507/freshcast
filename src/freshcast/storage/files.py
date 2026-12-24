"""Small filesystem helpers: hashing and atomic writes (so reruns never leave partial files)."""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Stream a file through SHA-256 in 8 MiB chunks (constant memory)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to ``path`` via a temp file + rename; overwrites, never appends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def tmp_sibling(path: Path) -> Path:
    """Temp path next to ``path`` for writers that need to produce a file then rename it."""
    return path.with_name(path.name + ".tmp")
