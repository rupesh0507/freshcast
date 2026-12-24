"""Fixed-seed development sample of complete store-product series (train and eval kept apart)."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
from pydantic import BaseModel

from freshcast.config import SPLITS, Settings
from freshcast.logconfig import get_logger
from freshcast.storage.duckdb import connect, sql_path
from freshcast.storage.files import atomic_write_text, tmp_sibling
from freshcast.validation.sql import one

log = get_logger(__name__)

DAYTIME_HOURS = 16  # hours 6..21, per the resolved meaning of stock_hour6_22_cnt

SeriesKey = tuple[int, int]


class SampleStats(BaseModel):
    rows: int
    series: int
    mean_sale_amount: float | None
    zero_sales_rate: float | None
    daytime_stockout_rate: float | None  # share of hours 6..21 flagged out of stock


class SampleManifest(BaseModel):
    dataset_revision: str
    seed: int
    n_series: int
    eligible_series: int
    keys_sha256: str
    files: dict[str, str]
    sample: dict[str, SampleStats]
    full: dict[str, SampleStats]


@dataclass(frozen=True)
class SampleResult:
    keys: list[SeriesKey]
    manifest: SampleManifest
    manifest_path: Path


def complete_series(con: duckdb.DuckDBPyConnection) -> list[SeriesKey]:
    """Series with one row for every date of their split, in BOTH splits, sorted by key."""
    per_split = []
    for split in SPLITS:
        per_split.append(
            f"""SELECT store_id, product_id FROM {split} GROUP BY store_id, product_id
                HAVING count(DISTINCT dt) = (SELECT count(DISTINCT dt) FROM {split})
                   AND count(*) = count(DISTINCT dt)"""
        )
    sql = " INTERSECT ".join(per_split) + " ORDER BY store_id, product_id"
    return [(int(s), int(p)) for s, p in con.execute(sql).fetchall()]


def select_keys(eligible: list[SeriesKey], n: int, seed: int) -> list[SeriesKey]:
    """Sort first so input order cannot change the result, then draw with a fixed seed."""
    ordered = sorted(eligible)
    if n > len(ordered):
        raise ValueError(f"requested {n} series but only {len(ordered)} complete series exist")
    return sorted(random.Random(seed).sample(ordered, n))


def keys_digest(keys: list[SeriesKey]) -> str:
    return hashlib.sha256("\n".join(f"{s},{p}" for s, p in keys).encode()).hexdigest()


def split_stats(con: duckdb.DuckDBPyConnection, rel: str) -> SampleStats:
    m = one(
        con,
        f"""SELECT count(*) AS rows,
                   count(DISTINCT (store_id, product_id)) AS series,
                   avg(sale_amount) AS mean_sale_amount,
                   avg((sale_amount = 0)::INT) AS zero_sales_rate,
                   sum(stock_hour6_22_cnt) / (count(*) * {DAYTIME_HOURS}.0) AS daytime_stockout_rate
            FROM {rel}""",
    )
    return SampleStats(**m)


def _write_split(con: duckdb.DuckDBPyConnection, split: str, out: Path) -> None:
    tmp = tmp_sibling(out)
    tmp.unlink(missing_ok=True)
    con.execute(
        f"""COPY (SELECT d.* FROM {split} d
                  SEMI JOIN sample_keys k USING (store_id, product_id)
                  ORDER BY d.store_id, d.product_id, d.dt)
            TO {sql_path(tmp)} (FORMAT parquet, COMPRESSION zstd)"""
    )
    tmp.replace(out)


def build_sample(settings: Settings, n_series: int, seed: int) -> SampleResult:
    """Sample whole series from the validated layer; overwrite outputs atomically."""
    src = {s: settings.validated_dir / f"{s}.parquet" for s in SPLITS}
    missing = [p.as_posix() for p in src.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"validated layer missing (run `freshcast validate`): {missing}")

    con = connect(settings.duckdb_memory_limit, settings.duckdb_threads, settings.duckdb_temp_dir)
    for split, path in src.items():
        con.execute(f"CREATE VIEW {split} AS SELECT * FROM read_parquet({sql_path(path)})")

    eligible = complete_series(con)
    keys = select_keys(eligible, n_series, seed)
    key_table = pa.table(
        {"store_id": [k[0] for k in keys], "product_id": [k[1] for k in keys]},
        schema=pa.schema([("store_id", pa.int64()), ("product_id", pa.int64())]),
    )
    con.register("sample_keys", key_table)

    out_dir = settings.sample_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    sample_stats: dict[str, SampleStats] = {}
    full_stats: dict[str, SampleStats] = {}
    for split in SPLITS:
        out = out_dir / f"{split}.parquet"
        _write_split(con, split, out)
        files[split] = out.as_posix()
        con.execute(
            f"CREATE OR REPLACE VIEW s_{split} AS SELECT * FROM read_parquet({sql_path(out)})"
        )
        sample_stats[split] = split_stats(con, f"s_{split}")
        full_stats[split] = split_stats(con, split)
        log.info("sample.written", split=split, rows=sample_stats[split].rows)

    con.close()

    manifest = SampleManifest(
        dataset_revision=settings.hf_revision,
        seed=seed,
        n_series=n_series,
        eligible_series=len(eligible),
        keys_sha256=keys_digest(keys),
        files=files,
        sample=sample_stats,
        full=full_stats,
    )
    path = out_dir / "sample_manifest.json"
    atomic_write_text(path, manifest.model_dump_json(indent=2) + "\n")
    return SampleResult(keys=keys, manifest=manifest, manifest_path=path)


def comparison_rows(manifest: SampleManifest) -> list[dict[str, Any]]:
    """Flat sample-vs-full table for display."""
    out: list[dict[str, Any]] = []
    for split in SPLITS:
        s, f = manifest.sample[split], manifest.full[split]
        for metric in ("mean_sale_amount", "zero_sales_rate", "daytime_stockout_rate"):
            out.append(
                {
                    "split": split,
                    "metric": metric,
                    "sample": getattr(s, metric),
                    "full": getattr(f, metric),
                }
            )
    return out
