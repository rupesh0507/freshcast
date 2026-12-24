"""Static leakage check for analysis SQL: only train-only ana_* views may be read."""

from __future__ import annotations

import re
from importlib.resources import files

FORBIDDEN_WORDS = re.compile(
    r"\b(eval|split|read_parquet|stg_\w+|fct_\w+|dim_\w+|mart_\w+|int_\w+)\b", re.IGNORECASE
)
RELATION = re.compile(r"\b(?:from|join)\s+([A-Za-z_][\w.]*)\s*(\()?", re.IGNORECASE)
CTE = re.compile(r"\b([A-Za-z_]\w*)\s+as\s*\(", re.IGNORECASE)
COMMENT = re.compile(r"--[^\n]*")


def violations(sql: str) -> list[str]:
    code = COMMENT.sub("", sql)
    problems = [f"forbidden word: {m.group(1)}" for m in FORBIDDEN_WORDS.finditer(code)]
    ctes = {m.group(1).lower() for m in CTE.finditer(code)}
    for m in RELATION.finditer(code):
        name, call = m.group(1).lower(), m.group(2)
        if call or name.startswith("ana_") or name in ctes:
            continue  # table function, train-only view, or a CTE defined in this file
        problems.append(f"relation not allowed: {name}")
    return problems


def scan_package(package: str = "freshcast.analysis.sql") -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for entry in files(package).iterdir():
        if entry.name.endswith(".sql"):
            found = violations(entry.read_text(encoding="utf-8"))
            if found:
                out[entry.name] = found
    return out
