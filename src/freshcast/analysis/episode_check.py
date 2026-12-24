"""Independent check of fct_stockout_episode.

Rebuilds episodes with a plain Python loop over the RAW Hub Parquet files (string dates,
int64 flag lists). It shares no code with the dbt/SQL implementation: no validated layer, no
DuckDB, no window functions. Only the choice of which series to check uses the SQL output.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel

from freshcast.config import SPLITS, Settings

DAY_FIRST, DAY_LAST = 6, 21  # daytime hours, inclusive


@dataclass(frozen=True, order=True)
class Episode:
    series_id: int
    split: str
    start_dt: date
    start_hour: int
    end_dt: date
    end_hour: int
    n_hours: int
    n_daytime_hours: int
    n_days_spanned: int
    crosses_midnight: bool
    left_censored: bool
    right_censored: bool


class EpisodeCheckReport(BaseModel):
    seed: int
    n_random: int
    n_longest: int
    series_checked: int
    python_episodes: int
    sql_episodes: int
    matched: int
    mismatches: list[dict[str, Any]]

    @property
    def ok(self) -> bool:
        return not self.mismatches and self.python_episodes == self.sql_episodes == self.matched


def read_raw_flags(
    path: Path, series: set[int]
) -> tuple[dict[int, list[tuple[date, list[int]]]], date, date]:
    """Flags per series from one raw split file, plus the split's first and last date."""
    out: dict[int, list[tuple[date, list[int]]]] = {s: [] for s in series}
    wanted = pa.array(sorted(series), type=pa.int64())
    first: date | None = None
    last: date | None = None
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["store_id", "product_id", "dt", "hours_stock_status"]):
        dts = [date.fromisoformat(d) for d in batch.column("dt").to_pylist()]
        lo, hi = min(dts), max(dts)
        first = lo if first is None else min(first, lo)
        last = hi if last is None else max(last, hi)
        key = pc.add(pc.multiply(batch.column("store_id"), 1000), batch.column("product_id"))
        mask = pc.is_in(key, value_set=wanted)
        idx = [i for i, m in enumerate(mask.to_pylist()) if m]
        if not idx:
            continue
        keys = key.to_pylist()
        flags = batch.column("hours_stock_status").to_pylist()
        for i in idx:
            out[int(keys[i])].append((dts[i], [int(f) for f in flags[i]]))
    if first is None or last is None:
        raise ValueError(f"no rows in {path}")
    return out, first, last


def episodes_for_series(
    series_id: int, split: str, days: list[tuple[date, list[int]]], first: date, last: date
) -> list[Episode]:
    """Walk hour by hour; a run of flag == 1 on consecutive clock hours is one episode."""
    episodes: list[Episode] = []
    last_t = (last - first).days * 24 + 23
    run: list[tuple[int, date, int]] = []  # (t, dt, hour) of the current run

    def close() -> None:
        if not run:
            return
        t0, d0, h0 = run[0]
        t1, d1, h1 = run[-1]
        episodes.append(
            Episode(
                series_id=series_id,
                split=split,
                start_dt=d0,
                start_hour=h0,
                end_dt=d1,
                end_hour=h1,
                n_hours=len(run),
                n_daytime_hours=sum(1 for _, _, h in run if DAY_FIRST <= h <= DAY_LAST),
                n_days_spanned=(d1 - d0).days + 1,
                crosses_midnight=d0 != d1,
                left_censored=t0 == 0,
                right_censored=t1 == last_t,
            )
        )
        run.clear()

    for dt, flags in sorted(days, key=lambda x: x[0]):
        for hour, flag in enumerate(flags):
            t = (dt - first).days * 24 + hour
            if flag == 1:
                if run and t != run[-1][0] + 1:  # a missing day breaks the run
                    close()
                run.append((t, dt, hour))
            else:
                close()
    close()
    return episodes


def python_episodes(settings: Settings, series: set[int]) -> list[Episode]:
    result: list[Episode] = []
    for split in SPLITS:
        flags, first, last = read_raw_flags(settings.raw_file(split), series)
        for sid in sorted(series):
            result += episodes_for_series(sid, split, flags[sid], first, last)
    return sorted(result)


def sql_episodes(db: Path, series: set[int]) -> list[Episode]:
    con = duckdb.connect(db.as_posix(), read_only=True)
    try:
        rows = con.execute(
            """SELECT series_id, split, start_dt, start_hour, end_dt, end_hour, n_hours,
                      n_daytime_hours, n_days_spanned, crosses_midnight, left_censored,
                      right_censored
               FROM fct_stockout_episode WHERE list_contains(?, series_id)""",
            [sorted(series)],
        ).fetchall()
    finally:
        con.close()
    return sorted(
        Episode(
            series_id=int(r[0]),
            split=str(r[1]),
            start_dt=r[2],
            start_hour=int(r[3]),
            end_dt=r[4],
            end_hour=int(r[5]),
            n_hours=int(r[6]),
            n_daytime_hours=int(r[7]),
            n_days_spanned=int(r[8]),
            crosses_midnight=bool(r[9]),
            left_censored=bool(r[10]),
            right_censored=bool(r[11]),
        )
        for r in rows
    )


def choose_series(db: Path, n_random: int, n_longest: int, seed: int) -> set[int]:
    con = duckdb.connect(db.as_posix(), read_only=True)
    try:
        all_ids = sorted(r[0] for r in con.execute("SELECT series_id FROM dim_series").fetchall())
        longest = [
            r[0]
            for r in con.execute(
                """SELECT series_id FROM fct_stockout_episode GROUP BY series_id
                   ORDER BY max(n_hours) DESC, series_id LIMIT ?""",
                [n_longest],
            ).fetchall()
        ]
    finally:
        con.close()
    chosen = set(random.Random(seed).sample(all_ids, min(n_random, len(all_ids))))
    return chosen | set(longest)


def check_episodes(
    settings: Settings, n_random: int = 200, n_longest: int = 20, seed: int = 20261224
) -> EpisodeCheckReport:
    series = choose_series(settings.marts_db, n_random, n_longest, seed)
    py = python_episodes(settings, series)
    sq = sql_episodes(settings.marts_db, series)
    py_set, sq_set = set(py), set(sq)
    mismatches = [{"source": "python_only", **_jsonable(e)} for e in sorted(py_set - sq_set)]
    mismatches += [{"source": "sql_only", **_jsonable(e)} for e in sorted(sq_set - py_set)]
    return EpisodeCheckReport(
        seed=seed,
        n_random=n_random,
        n_longest=n_longest,
        series_checked=len(series),
        python_episodes=len(py),
        sql_episodes=len(sq),
        matched=len(py_set & sq_set),
        mismatches=mismatches[:50],
    )


def _jsonable(e: Episode) -> dict[str, Any]:
    return {k: v.isoformat() if isinstance(v, date) else v for k, v in asdict(e).items()}
