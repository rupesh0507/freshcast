# CLAUDE.md: FreshCast project rules

These rules apply to every contributor, human or AI. Read the README first.

## Scope
- Build modules in order. **Module 1** covers the foundation, ingestion and validation. Don't add
  models, APIs or UI unless the current module asks for them.

## Data integrity
- **Never invent results.** Every number in docs, reports, PRs or messages must come from a real
  run. Name its source: a report file, a manifest or a quoted query.
- **Never silently drop, fix or impute rows.** Validation reports problems and never changes the
  data. The validated layer has exactly the raw row count.
- **Don't loosen a check to make it pass.** If real data breaks an assumption, report the evidence
  and agree on any change first.
- **Keep train and eval separate** at every stage. Store them in separate files, validate and
  sample them separately, and never fit anything on eval. Overlapping dates between the splits
  are a hard failure.
- **Sales are normalised.** Never describe `sale_amount` or `hours_sale` as units or money.
- **Stock flag:** `hours_stock_status == 1` means out of stock, and `stock_hour6_22_cnt` counts
  hours 6–21. Both pieces of evidence support this (see `docs/data_dictionary.md`). Out-of-stock
  hours *can* still have sales.
- The dataset is pinned by commit SHA in `Settings.hf_revision`. Change it only on purpose, then
  re-run download and validate, and update the data dictionary.

## Never commit
- Anything under `data/` or `reports/`, any `*.parquet`, `*.duckdb` or `*.csv` file, or `.env`.
  `.gitignore`, a pre-commit hook and a CI guard all enforce this.

## Engineering
- Python 3.11+, managed only with **uv**. Use a `src/` layout. Settings live in
  `freshcast.config.Settings`, which reads `FRESHCAST_*` environment variables.
- **Memory:** run heavy work in DuckDB over Parquet using `freshcast.storage.duckdb.connect()`,
  which sets the memory limit and spill directory. Don't load full splits into pandas.
- Every command must be safe to rerun. Write files atomically (temp file, then rename), overwrite
  instead of appending, and make downloads verify hashes.
- Use `pathlib` for paths, never hard-code separators, and use the DuckDB lambda syntax
  `lambda x: ...` (DuckDB 2.x rejects `x -> ...`).
- Keep modules small and typed. `mypy --strict` must pass. Log through structlog
  (`freshcast.logconfig.get_logger`), not `print`, except for CLI output.
- Every validation check needs a passing test and a failing test. Validation coverage must stay at
  or above 85%.
- CI uses synthetic fixtures (`tests/factory.py`) only and must never download the dataset.

## Before you commit
```bash
uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy && uv run pytest
```
