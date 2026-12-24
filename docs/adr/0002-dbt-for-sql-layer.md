# ADR 0002: dbt (dbt-duckdb) for the SQL analytics layer

- **Status:** Accepted
- **Date:** 2026-12-24
- **Module:** 2 (SQL analytics layer and stockout analysis)

## Context

Module 2 turns the validated daily Parquet into several tables: a 116.4M-row hourly fact table,
stockout episodes, dimensions and a series profile. Each needs tests for keys, relationships,
accepted values, row counts and hourly-to-daily reconciliation. Writing this as ad hoc Python
plus SQL strings gives no dependency graph, no shared testing conventions and no lineage.

## Decision

Use **dbt-core 1.12.8 with dbt-duckdb 1.12.0**, both pinned, against **DuckDB 2.0.1**, also
pinned.
- **Storage:** dbt builds into a single DuckDB database file, `data/marts/<revision>/freshcast.duckdb`.
- **Source:** the validated Parquet files from Module 1.
- **`freshcast build-marts` wraps dbt** in-process. It:
  - checks free disk space and stops with a clear message if it's low;
  - passes the exact source row count read from the Parquet footers;
  - builds into a fresh file and renames it into place only on success;
  - records time, peak memory, file size, row counts, dbt test results and rebuild
    fingerprints.
- **No network or tracking:** usage tracking is off, and no dbt packages are used (`dbt deps`
  would need network access in CI). The generic tests are written locally in
  `dbt/tests/generic/`.

## Why

| Need | How dbt meets it |
|---|---|
| Correct build order | `ref()` builds the dependency graph |
| Tests next to models | Schema tests (unique, relationships, accepted values) plus singular SQL tests |
| Readable lineage | One SQL file per model, with documentation in YAML |
| Same engine as Module 1 | dbt-duckdb runs the DuckDB already used for validation |
| CI without services | The whole project builds on small synthetic fixtures inside pytest |

## Consequences and lessons from the build

- **Memory caps must go in `config_options`, not `settings`.** dbt-duckdb re-applies `settings`
  on every cursor, and DuckDB refuses to change `temp_directory` after it has spilled. Only the
  per-connection `enable_progress_bar` stays in `settings`.
- **dbt-duckdb caches its DuckDB instance per process.** The runner releases it after every
  invocation; otherwise later connections with different settings are refused.
- **A global `ORDER BY` over 116.4M hourly rows ran out of memory at the 4 GB cap.** Sorting the
  4.85M daily rows first (`int_daily_ordered`) and unnesting hours in the select list keeps the
  order and the memory limit. A full-scale position check found 0 rows out of order.
- **The database file doubled on rebuild** (DuckDB doesn't shrink after drops). Building into a
  fresh file fixed this.
- **Partial builds in tests use `--indirect-selection cautious`.** Otherwise cross-model tests
  run against tables that weren't built.
- **Analysis code may read only train-only `ana_*` views.** A static SQL scan and a poisoned-eval
  test enforce this.

## Alternatives considered

- **Plain SQL files run by Python:** rejected. That means rebuilding ordering, testing and
  documentation by hand.
- **SQLMesh:** capable, but less widely known and not needed at this scale.
- **Building into PostgreSQL:** rejected for the analytical layer (see ADR 0001). Postgres stays
  the serving store.
