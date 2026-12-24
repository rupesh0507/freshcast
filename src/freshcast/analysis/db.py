"""Read-only access to the marts database for analysis, via tracked SQL files only.

Every analysis query lives in `freshcast/analysis/sql/*.sql` and may reference only the
train-only `ana_*` views (tests enforce this). Parameters are substituted with
string.Template ($name) from trusted, code-defined values only.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt

SQL_PACKAGE = "freshcast.analysis.sql"


class Fragment(str):
    """A trusted SQL fragment defined as a constant in code (never built from data or input)."""

    __slots__ = ()


def sql_text(name: str, **params: Any) -> str:
    raw = (files(SQL_PACKAGE) / f"{name}.sql").read_text(encoding="utf-8")
    return Template(raw).substitute({k: _render(v) for k, v in params.items()})


def _render(value: Any) -> str:
    if isinstance(value, Fragment):
        return str(value)
    if isinstance(value, list | tuple | set):
        return ", ".join(str(int(v)) for v in sorted(value))
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"unsupported SQL parameter {value!r}")
    return repr(value)


class AnalysisDB:
    def __init__(self, path: Path, memory_limit: str = "4GB", threads: int = 4) -> None:
        self.con = duckdb.connect(
            path.as_posix(),
            read_only=True,
            config={"memory_limit": memory_limit, "threads": str(threads)},
        )
        self.con.execute("SET enable_progress_bar = false")

    def rows(self, name: str, **params: Any) -> list[dict[str, Any]]:
        cur = self.con.execute(sql_text(name, **params))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def columns(self, name: str, **params: Any) -> dict[str, npt.NDArray[np.float64]]:
        """Query result as float arrays per column (for bootstrap inputs)."""
        out = self.rows(name, **params)
        if not out:
            return {}
        return {
            k: np.array([float(r[k]) if r[k] is not None else np.nan for r in out]) for k in out[0]
        }

    def batches(self, name: str, rows_per_batch: int = 2_000_000, **params: Any) -> Any:
        """Stream a query result as Arrow record batches (constant memory)."""
        return self.con.sql(sql_text(name, **params)).to_arrow_reader(rows_per_batch)

    def close(self) -> None:
        self.con.close()
