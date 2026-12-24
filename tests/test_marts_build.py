from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from freshcast.cli import app
from freshcast.config import Settings, get_settings
from freshcast.marts.build import InsufficientDiskError, build_marts, check_disk, peak_rss
from freshcast.marts.fingerprint import Fingerprint, compare
from tests.factory import make_split_pair
from tests.marts_helpers import FIXED, validate_rows


@pytest.fixture
def validated(project: Settings) -> Settings:
    validate_rows(project, *make_split_pair())
    return project


def test_build_report_counts_and_rebuild_is_equivalent(validated: Settings) -> None:
    first = build_marts(validated, now=lambda: FIXED)
    assert first.success, first.dbt_failures
    assert first.row_counts["stg_daily"] == 48
    assert first.row_counts["fct_series_hour"] == 48 * 24
    assert first.row_counts["mart_series_profile"] == 6
    assert first.expected_daily_rows == 48
    assert first.dbt_counts.get("fail", 0) == 0
    assert first.peak_rss_mb > 0 and first.db_size_mb > 0
    assert set(first.episode_summary) == {"train", "eval"}

    second = build_marts(validated, now=lambda: FIXED)
    assert compare(first.fingerprints, second.fingerprints) == []


def test_compare_flags_real_differences() -> None:
    a = {"t": Fingerprint(rows=2, key_hash="10", int_sums={"n": 3}, float_sums={"x": 1.0})}
    same = {
        "t": Fingerprint(rows=2, key_hash="10", int_sums={"n": 3}, float_sums={"x": 1.0 + 1e-13})
    }
    keys = {"t": Fingerprint(rows=2, key_hash="11", int_sums={"n": 3}, float_sums={"x": 1.0})}
    floats = {"t": Fingerprint(rows=2, key_hash="10", int_sums={"n": 3}, float_sums={"x": 1.1})}
    assert compare(a, same) == []
    assert compare(a, keys) == ["t: rows/keys/int sums differ"]
    assert compare(a, floats) and "t.x" in compare(a, floats)[0]
    assert compare(a, {}) == ["t: present in only one build"]


def test_disk_check_stops_with_clear_message(validated: Settings) -> None:
    low = validated.model_copy(update={"min_free_disk_gb": 1e12})
    with pytest.raises(InsufficientDiskError, match="FRESHCAST_MIN_FREE_DISK_GB"):
        check_disk(low)


def test_cli_build_marts_and_disk_exit_code(
    validated: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = CliRunner().invoke(app, ["build-marts"])
    assert ok.exit_code == 0, ok.output
    assert "fct_series_hour" in ok.output
    data = json.loads((validated.reports_dir / "build_marts_latest.json").read_text("utf-8"))
    assert data["success"] is True and data["row_counts"]["dim_series"] == 6

    monkeypatch.setenv("FRESHCAST_MIN_FREE_DISK_GB", "1000000000")
    get_settings.cache_clear()
    stopped = CliRunner().invoke(app, ["build-marts"])
    assert stopped.exit_code == 2
    assert "STOPPED" in stopped.output


def test_peak_rss_sampler() -> None:
    with peak_rss(interval=0.01) as get:
        blob = bytearray(50 * 2**20)
        assert get() > 0
    del blob


def test_rebuild_replaces_file_without_growth(validated: Settings) -> None:
    first = build_marts(validated, now=lambda: FIXED)
    second = build_marts(validated, now=lambda: FIXED)
    assert first.success and second.success
    assert second.db_size_mb <= first.db_size_mb * 1.05  # fresh file each time, no doubling
    leftovers = sorted(p.name for p in validated.marts_dir.glob("freshcast.*.duckdb"))
    assert leftovers == []
    assert validated.marts_db.exists()


def test_failed_build_removes_stale_db_and_keeps_failed_copy(project: Settings) -> None:
    train, evl = make_split_pair()
    validate_rows(project, train, evl)
    assert build_marts(project, now=lambda: FIXED).success
    train[0]["city_id"] = 99  # store in two cities -> unique_dim_store_store_id fails
    validate_rows(project, train, evl)
    report = build_marts(project, now=lambda: FIXED)
    assert not report.success
    assert any("unique_dim_store" in f.unique_id for f in report.dbt_failures)
    assert not project.marts_db.exists()
    assert (project.marts_dir / "freshcast.failed.duckdb").exists()
