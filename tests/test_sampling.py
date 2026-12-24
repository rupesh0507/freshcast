from __future__ import annotations

from datetime import UTC, datetime

import duckdb
import pytest
from typer.testing import CliRunner

from freshcast.cli import app
from freshcast.config import Settings
from freshcast.sampling.sample import build_sample, select_keys
from freshcast.validation.runner import run_validation
from tests.factory import make_split_pair, write_rows

FIXED = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def validated(project: Settings) -> Settings:
    """Bigger fixture (5 stores x 4 products) with one incomplete series, then validated."""
    train, evl = make_split_pair(n_stores=5, n_products=4)
    # Series (4, 3) loses a train day -> incomplete -> must never be sampled.
    train = [
        r
        for r in train
        if not (r["store_id"] == 4 and r["product_id"] == 3 and r["dt"] == "2024-03-30")
    ]
    write_rows(train, project.raw_file("train"))
    write_rows(evl, project.raw_file("eval"))
    report = run_validation(project, now=lambda: FIXED)
    assert report.counts["fail"] == 0  # date gap is a warning, layer is written
    return project


def _series_counts(path: str) -> dict[tuple[int, int], int]:
    rows = duckdb.sql(
        f"SELECT store_id, product_id, count(*) FROM '{path}' GROUP BY ALL"
    ).fetchall()
    return {(s, p): n for s, p, n in rows}


def test_select_keys_is_repeatable_and_order_independent() -> None:
    keys = [(s, p) for s in range(20) for p in range(10)]
    a = select_keys(keys, 15, seed=42)
    b = select_keys(list(reversed(keys)), 15, seed=42)
    c = select_keys(keys, 15, seed=43)
    assert a == b
    assert a != c
    assert a == sorted(a)


def test_select_keys_rejects_too_many() -> None:
    with pytest.raises(ValueError, match="only 3"):
        select_keys([(0, 0), (0, 1), (1, 0)], 4, seed=1)


def test_sample_is_repeatable(validated: Settings) -> None:
    first = build_sample(validated, n_series=6, seed=7)
    second = build_sample(validated, n_series=6, seed=7)
    assert first.keys == second.keys
    assert first.manifest.keys_sha256 == second.manifest.keys_sha256


def test_sample_keeps_full_series_and_excludes_incomplete(validated: Settings) -> None:
    result = build_sample(validated, n_series=19, seed=7)
    m = result.manifest
    assert m.eligible_series == 19  # 20 series minus the one with a gap
    assert (4, 3) not in result.keys
    train = _series_counts(m.files["train"])
    evl = _series_counts(m.files["eval"])
    assert set(train) == set(evl) == set(result.keys)
    assert set(train.values()) == {6}  # every train day of each series
    assert set(evl.values()) == {2}  # every eval day of each series


def test_sample_keeps_splits_separate(validated: Settings) -> None:
    m = build_sample(validated, n_series=5, seed=1).manifest
    train_max = duckdb.sql(f"SELECT max(dt) FROM '{m.files['train']}'").fetchall()[0][0]
    eval_min = duckdb.sql(f"SELECT min(dt) FROM '{m.files['eval']}'").fetchall()[0][0]
    assert train_max < eval_min


def test_rerun_does_not_duplicate_rows(validated: Settings) -> None:
    build_sample(validated, n_series=5, seed=3)
    build_sample(validated, n_series=5, seed=3)
    n = duckdb.sql(f"SELECT count(*) FROM '{(validated.sample_dir / 'train.parquet').as_posix()}'")
    assert n.fetchall() == [(30,)]
    assert sorted(p.name for p in validated.sample_dir.iterdir()) == [
        "eval.parquet",
        "sample_manifest.json",
        "train.parquet",
    ]


def test_sample_reports_comparison_stats(validated: Settings) -> None:
    m = build_sample(validated, n_series=5, seed=3).manifest
    assert m.full["train"].series == 20
    assert m.sample["train"].series == 5
    for stats in (m.sample["train"], m.full["eval"]):
        assert stats.mean_sale_amount is not None
        assert stats.zero_sales_rate is not None and 0 <= stats.zero_sales_rate <= 1
        assert stats.daytime_stockout_rate is not None and 0 <= stats.daytime_stockout_rate <= 1


def test_sample_requires_validated_layer(project: Settings) -> None:
    with pytest.raises(FileNotFoundError, match="freshcast validate"):
        build_sample(project, n_series=1, seed=1)


def test_cli_sample(validated: Settings) -> None:
    result = CliRunner().invoke(app, ["sample", "--n-series", "4", "--seed", "11"])
    assert result.exit_code == 0, result.output
    assert "4 of 19 complete" in result.output
    assert "daytime_stockout_rate" in result.output
