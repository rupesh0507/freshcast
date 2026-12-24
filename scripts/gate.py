"""Commit gate: every check must pass before a commit is made. Stops at the first failure.

Usage:
    uv run python scripts/gate.py                      # run all checks only
    uv run python scripts/gate.py --commit "message"   # run checks, then git add -A + commit

Each step's exit code is checked directly (never through a pipe), so a failing test can
never be hidden. CLAUDE.md requires every commit to go through this script.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

TRAILER = "Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>"
FORBIDDEN = re.compile(r"\.(parquet|duckdb|csv)$|^data/|^reports/|(^|/)\.env$")

STEPS: list[tuple[str, list[str]]] = [
    ("ruff check", ["uv", "run", "ruff", "check", "src", "tests", "scripts"]),
    ("ruff format", ["uv", "run", "ruff", "format", "--check", "src", "tests", "scripts"]),
    ("mypy (strict)", ["uv", "run", "mypy"]),
    ("pytest + coverage", ["uv", "run", "pytest", "-q", "--cov=freshcast", "--cov-report="]),
    (
        "coverage gate: validation >= 85%",
        [
            "uv",
            "run",
            "coverage",
            "report",
            "--include=src/freshcast/validation/*",
            "--fail-under=85",
        ],
    ),
]


def run(name: str, cmd: list[str]) -> None:
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    code = subprocess.run(cmd, check=False).returncode
    if code != 0:
        print(f"\nGATE FAILED at '{name}' (exit {code}). Nothing was committed.", flush=True)
        sys.exit(code)
    print(f"=== {name}: OK", flush=True)


def git_lines(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def guard(paths: list[str], what: str) -> None:
    bad = [p for p in paths if FORBIDDEN.search(p)]
    if bad:
        print(f"\nGATE FAILED: data or secret files {what}: {bad}", flush=True)
        sys.exit(1)
    print(f"=== guard ({what}): OK, {len(paths)} paths checked", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", metavar="MESSAGE", help="commit with this message if green")
    args = parser.parse_args()

    for name, cmd in STEPS:
        run(name, cmd)
    guard(git_lines("ls-files"), "tracked")

    if args.commit:
        subprocess.run(["git", "add", "-A"], check=True)
        guard(git_lines("diff", "--cached", "--name-only"), "staged")
        message = args.commit.rstrip() + "\n\n" + TRAILER + "\n"
        run("git commit", ["git", "commit", "-q", "-m", message])
        print("\n" + git_lines("log", "--oneline", "-1")[0], flush=True)
    print("\nGATE PASSED", flush=True)


if __name__ == "__main__":
    main()
