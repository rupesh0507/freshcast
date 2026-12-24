"""Small formatting helpers for the Markdown report."""

from __future__ import annotations

import math
from typing import Any


def pct(v: float | None, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{100 * v:.{digits}f}%"


def num(v: float | None, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.{digits}f}"


def est(e: dict[str, Any], as_pct: bool = False, digits: int = 3) -> str:
    """'value (95% CI lo to hi)' for an Estimate.as_dict()."""

    def f(v: float | None) -> str:
        return pct(v) if as_pct else num(v, digits)

    return f"{f(e['value'])} (95% CI {f(e['ci95_lo'])} to {f(e['ci95_hi'])})"


def hours(hs: list[int]) -> str:
    if not hs:
        return "none"
    out: list[str] = []
    start = prev = hs[0]
    for h in [*hs[1:], None]:
        if h is not None and h == prev + 1:
            prev = h
            continue
        out.append(f"{start}-{prev}" if start != prev else f"{start}")
        if h is not None:
            start = prev = h
    return ", ".join(out)


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines
