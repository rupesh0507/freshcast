# ADR 0001: DuckDB + Parquet for analysis, PostgreSQL for serving

- **Status:** Accepted
- **Date:** 2026-12-24
- **Module:** 1 (data foundation)

## Context

FreshCast handles two very different workloads:

1. **Analytical batch work** such as validation, feature building and model training. These jobs
   scan all 4.85M rows, and each row holds two 24-value hourly arrays. That comes to about
   **233M hourly values**. The work must run on a 16 GB RAM laptop and in CI.
2. **Serving**, from Module 2 onward. This means small, indexed, concurrent reads and writes, such
   as forecasts and order recommendations for a single store and product, with data integrity
   guaranteed.

No single engine is good at both.

## Decision

- **Analysis:** store the data as **Parquet** in immutable layers (`raw` → `validated` →
  `sample`), each keyed by dataset revision. Query it with **embedded DuckDB**, which has an
  explicit `memory_limit` (default 4 GB) and a disk spill directory.
- **Serving:** run **PostgreSQL 16** in Docker Compose, bound to `127.0.0.1` with a `pg_isready`
  health check. Postgres receives only curated, serving-sized results produced by later modules.
  It is never used for full-table scans.

## Why

| Concern | DuckDB + Parquet | PostgreSQL |
|---|---|---|
| Full scans and aggregations over lists | Columnar, vectorised, native `LIST` functions | Row-oriented. Arrays work, but scans are slow |
| Memory safety on a laptop | Hard `memory_limit` plus spill to disk. A measured full validation peaked at about 3.3 GB RSS | Needs server tuning, and loading 4.85M rows takes a long time |
| Setup cost | `pip`-installable and in-process. CI needs no services | Needs a running server |
| Reproducibility | Immutable files with SHA-256 in the manifest | Mutable state |
| Concurrent transactional access | Single-writer, embedded | Built for this |
| Constraints and indexes for an API | Limited | Full: PK, FK, indexes, roles |

## Consequences

- Validation and tests run without Docker. CI runs DuckDB against tiny synthetic Parquet fixtures.
- Each Postgres schema is added by the module that first needs it. Module 1 creates none.
- The pipeline is the only writer to the Parquet layers, and it writes atomically (temp file, then
  rename). Nothing edits these files in place.
- Two engines means two SQL dialects. Shared business logic should stay in Python, or be
  duplicated deliberately with tests.

## Alternatives considered

- **Only Postgres.** Rejected. Bulk scans over the hourly arrays would be slow, and every test run
  would need a server.
- **Only DuckDB.** Rejected for serving. It is single-writer and has no network server, roles or
  concurrent transactional access.
- **pandas or Polars in memory.** Rejected as the default. A 4.85M-row frame with list columns
  risks running out of memory on 16 GB, and gives no spill behaviour.
