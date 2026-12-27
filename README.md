# FreshCast

FreshCast is a platform for fresh retail that recovers demand hidden by stockouts, forecasts
demand and recommends order quantities.

**This repository currently contains Modules 1 to 3:**
- **Module 1:** the project foundation, data ingestion and data validation.
- **Module 2:** a dbt SQL analytics layer and a train-only stockout analysis.
- **Module 3:** recovery of demand hidden by stockouts, on train data (see
  [Hidden demand recovery](#hidden-demand-recovery-module-3)).

There are no forecasting models, API endpoints or UI yet.

## Dataset and licence

FreshCast uses **FreshRetailNet-50K** by Dingdong Inc., published on Hugging Face as
[`Dingdong-Inc/FreshRetailNet-50K`](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
under the **Creative Commons Attribution 4.0 (CC BY 4.0)** licence.

> Wang et al. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for
> Latent Demand Recovery and Forecasting in Fresh Retail.* arXiv:2505.16319.

All credit for the data belongs to the dataset authors. This repository never stores or
redistributes the data. You download it yourself, and the download is pinned to dataset commit
`c374e85975c82816c495acfa904cc55ab14a47d3`.

> [!IMPORTANT]
> **Sales values are normalised. They are not real units and not money.** The dataset card says
> `sale_amount` and `hours_sale` were "multiplied by a specific coefficient", and that coefficient
> is not published. Treat sales as relative quantities only. Never present them as item counts or
> currency.

## Prerequisites

| Tool | Needed for | Install (Windows) |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python 3.11, dependencies and running commands | `winget install astral-sh.uv` |
| Git | cloning | `winget install Git.Git` |
| Docker Desktop | PostgreSQL only (optional in Module 1) | <https://www.docker.com/products/docker-desktop/> |

uv installs the right Python for you, so you don't need a system Python. After installing tools
with winget, restart your terminal or VS Code so the new `PATH` takes effect.

## Setup from a clean clone

```bash
git clone <repo-url> freshcast
cd freshcast
uv sync                      # installs Python 3.11 + locked dependencies into .venv
cp .env.example .env         # PowerShell: Copy-Item .env.example .env
uv run pre-commit install    # optional, for contributors
```

## Run the pipeline

```bash
uv run freshcast download    # ~115 MB, pinned revision -> data/raw/<rev>/ + manifest.json
uv run freshcast validate    # all checks -> reports/ ; typed Parquet -> data/validated/<rev>/
uv run freshcast sample      # 500 complete series, seed 42 -> data/sample/<rev>/

# Module 2
uv run freshcast build-marts     # dbt build -> data/marts/<rev>/freshcast.duckdb (+ all dbt tests)
uv run freshcast check-episodes  # independent Python re-check of stockout episodes vs SQL
uv run freshcast analyse         # train-only analysis -> reports/stockout_analysis.{md,json}
```

You can rerun any of these commands safely. Outputs are overwritten atomically and never
appended to.

- **`download`** checks each file's SHA-256 against the hash published on the Hub and reads row
  counts from the Parquet metadata. It writes `manifest.json` containing the revision, hashes,
  row counts and download/verification times. If the hashes still match, a rerun downloads
  nothing.
- **`validate`** exits with code **1** if any *hard* check fails. In that case it does **not**
  write the validated layer, and it deletes stale validated files left by an earlier run. Warnings
  are reported but don't block anything. Each run writes
  `reports/validation_<UTC timestamp>.{json,md}` and `reports/validation_latest.{json,md}`.
  Every report records the dataset revision and the code commit.
- **`sample`** accepts `--n-series N --seed S`. Before the seeded draw, it sorts the series keys,
  so file order can't change the result. It writes train and eval to **separate** files and
  saves a manifest that compares the sample with the full data on average sales, zero-sales rate
  and stockout rate.

- **`build-marts`** first checks free disk space, and stops with exit code 2 if it is below
  `FRESHCAST_MIN_FREE_DISK_GB`. It then runs `dbt build` against the validated layer.
  - It builds into a fresh database file and renames it into place only on success. A failed
    build is kept as `freshcast.failed.duckdb`, and the old database is removed.
  - It writes `reports/build_marts_<ts>.json` and `build_marts_latest.json`, with time, peak
    memory, file size, row counts, dbt test results and rebuild fingerprints.
- **`check-episodes`** rebuilds stockout episodes for 200 random series (fixed seed) plus the 20
  with the longest episodes. It uses plain Python on the raw files and requires an exact match
  with the SQL table.
- **`analyse`** answers the seven stockout questions on **train data only**, with charts and
  cluster-bootstrap 95% intervals. `--only q1,q4` runs a subset. The modelling decisions it
  supports are in [docs/modelling_rules.md](docs/modelling_rules.md).

## Hidden demand recovery (Module 3)

```bash
uv run freshcast evaluate-recovery            # Tune: fake stockouts, methods 1-4 and 4b
uv run freshcast evaluate-recovery --window test --final --methods 1,2,3,4   # Test, ONCE
uv run freshcast recover                      # method 3 on all real train stockouts
```

**What runs where:**

- **`evaluate-recovery`** scores the methods on three sets of cases. Test A uses fake stockouts
  created by depletion, Test B copies real stockout patterns onto in-stock days, and Check C
  hides in-stock hours on real stockout days. It writes `reports/demand_recovery.{md,json}`.
- **`--final`** uses the Test window once. It writes `reports/demand_recovery_final.{md,json}`
  and a **committed** run record, `docs/results/module3/final_run.json`, holding the commit, the
  date and the gate result.
  - It refuses to run if either already exists, so the guard also works in a fresh clone.
  - Copies of the final and recovery reports are committed next to the record, because
    `reports/` is never committed.
- **`recover`** runs only if the final run showed method 3 beating method 2 in both tests. It
  writes `data/recovered/<rev>/recovered_{daily,hourly}.parquet` and
  `reports/recovery.{md,json}`.

**The selected method is method 3:** an hourly profile times a day factor, with a Gamma–Poisson
update. The full story is in [ADR 0003](docs/adr/0003-recovery-method-selection.md) and the
[model card](docs/model_card_demand_recovery.md). The headline numbers are on TRAIN only, and
sales are normalised.

- **Unmet demand on real stockouts is 19.84% of all observed sales** in hours 05:00–22:59.
  - Methods 2–4 give 17.19%–19.84%. That is the spread across methods, **not a confidence
    interval**.
  - All three methods are biased low on real stockout days, so the true value may be higher.
  - Bias fell from Tune to Test for every method. Rising June demand is a likely cause, but it
    isn't proven.
  - The first 14 days explain about half of the gap between methods 3 and 2. With less than 3
    in-stock observations for an hour, method 2 predicts 0.
  - The low-confidence category label did not replicate on Test. It is kept as fixed. Details
    are in the [model card](docs/model_card_demand_recovery.md).
- **The ranges are too narrow on real days.** On real stockout days (Check C), the 80% ranges
  covered about **66%** on Tune (65.7%) and 64.7% on Test.
- **Demand lost inside the run-out hour is not included.**
- **Shoppers may buy substitutes,** so unmet demand is not the same as lost sales.
- **Recovered series-days with a low-confidence label are kept and flagged.** The label covers
  some categories, stockouts starting at 20:00 or later, and the first 14 days.

`uv run freshcast info` prints the effective settings, with secrets redacted. You can override
any setting with a `FRESHCAST_*` environment variable or in `.env`.

## PostgreSQL (serving layer, used from Module 2)

```bash
docker compose up -d --wait   # postgres:16, bound to 127.0.0.1 only, with a pg_isready health check
docker compose ps
```

`.env` must set `POSTGRES_PASSWORD`, so replace the placeholder with a strong local password.
`.env` is gitignored.

> **Verified 2026-12-24** on Windows 11 with Docker 29.10.2 / Compose v5.8.1. The container
> reached `healthy`, ran a SQL query and returned PostgreSQL 16.16. The only host listener was
> `127.0.0.1:5432`, and connections through the Wi-Fi and all other non-loopback addresses were
> refused. After `docker compose restart postgres` it became `healthy` again in about 4 s.

Module 1 doesn't use Postgres yet. It is set up now so later modules have a serving database.
Heavy analysis runs on Parquet + DuckDB (see
[ADR 0001](docs/adr/0001-duckdb-for-analysis-postgres-for-serving.md)).

## Data layout (never committed)

```
data/
  raw/<rev>/data/{train,eval}.parquet   unchanged files from the Hub + README.md + manifest.json
  validated/<rev>/{train,eval}.parquet  same rows, explicit types (dt -> DATE), sorted by series/date
  sample/<rev>/{train,eval}.parquet     dev sample of complete series + sample_manifest.json
  marts/<rev>/freshcast.duckdb          dbt marts (Module 2)
  models/<rev>/method4_final.{txt,json}  method 4 refit from the final run (comparison only)
  recovered/<rev>/recovered_{daily,hourly}.parquet   recovered demand (Module 3)
  tmp/duckdb/                           DuckDB spill directory
reports/                                validation reports (JSON + Markdown)
```

Train and eval are stored, validated and sampled separately, which prevents leakage between
them. Validation fails hard if the two splits share any date or any store-product-date key.

## Validation checks

| Hard failure (blocks the validated layer) | Warning (reported only) |
|---|---|
| Schema: columns, order and type family match the card | Integer width differs from the card |
| Dates are unparseable | Nulls in covariates |
| Nulls in key, sales or stock columns | Missing days inside a series |
| Duplicate (store, product, date) keys | Hourly sales sum ≠ daily total (abs tol 1e-3) |
| Hourly arrays don't have exactly 24 non-null values | Stock flags disagree with `stock_hour6_22_cnt` |
| Negative or non-finite sales | Meaning of the stock flag can't be resolved |
| Stock flags outside {0,1}, or daytime count outside [0,17] | Discount outside (0, 1] |
| Train and eval share a date or key (leakage) | Impossible weather values |
| | A store linked to more than one city |
| | A product linked to more than one category path |
| | Eval doesn't start the day after train ends |
| | Train and eval contain different series |

Validation never drops or fixes rows. The validated layer has exactly the raw row count, and the
writer checks that row count before it renames the file into place.

## Memory

Every query runs in DuckDB directly over the Parquet files. DuckDB is capped at
`FRESHCAST_DUCKDB_MEMORY_LIMIT` (default `4GB`) and spills to `data/tmp/duckdb`, so nothing is
loaded into pandas. A measured full `validate` run peaked at about **3.3 GB** RSS on a
16 GB laptop.

## Development

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy                                   # strict
uv run pytest --cov=freshcast
uv run coverage report --include="src/freshcast/validation/*" --fail-under=85
```

Tests use small synthetic fixtures (`tests/factory.py`) that mirror the real Arrow schema. CI
runs on Ubuntu and Windows and never downloads the dataset.

> **CI verified 2026-12-24:** GitHub Actions passed all three jobs on commit `ca5d663`:
> `test (ubuntu-latest)`, `test (windows-latest)` and `postgres health check`.

## Documentation

- [Data dictionary](docs/data_dictionary.md): columns, types, units, stock-flag evidence, open questions
- [ADR 0001: DuckDB for analysis, PostgreSQL for serving](docs/adr/0001-duckdb-for-analysis-postgres-for-serving.md)
- [ADR 0002: dbt for the SQL layer](docs/adr/0002-dbt-for-sql-layer.md)
- [ADR 0003: demand-recovery method selection](docs/adr/0003-recovery-method-selection.md)
- [Model card: hidden demand recovery](docs/model_card_demand_recovery.md)
- [Status](docs/STATUS.md): current module, decisions, open items, next step
- [Modelling rules](docs/modelling_rules.md): hours to model, censored sales, discount, day type, series labels
- [CLAUDE.md](CLAUDE.md): project rules for contributors and AI assistants
