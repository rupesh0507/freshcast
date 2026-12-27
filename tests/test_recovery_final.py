"""The one-time Test run and `recover` (ADR 0003), on tiny synthetic fixtures."""

from __future__ import annotations

import json
from typing import Any

import pyarrow.parquet as pq
import pytest

from freshcast.config import Settings
from freshcast.recovery.final import (
    FINAL_JSON,
    FinalAlreadyRunError,
    model_path,
    record_path,
    run_final,
)
from freshcast.recovery.recover import RecoveryNotAllowedError, out_dir, run_recover
from freshcast.recovery.report import render_final, render_recovery, write_final
from tests.factory import make_split_pair
from tests.marts_helpers import FIXED, build, failed, validate_rows


def _fixture(project: Settings, poison_eval: bool = False) -> None:
    train, evl = make_split_pair(n_stores=3, n_products=2, train_days=90, eval_days=7)
    if poison_eval:
        for r in evl:
            r["hours_sale"] = [v * 1000 + 5 for v in r["hours_sale"]]
            r["sale_amount"] = sum(r["hours_sale"])
            r["hours_stock_status"] = [1 - f for f in r["hours_stock_status"]]
            r["stock_hour6_22_cnt"] = sum(r["hours_stock_status"][6:22])
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)


def _final_with_gate(project: Settings, passed: bool) -> dict[str, Any]:
    payload = run_final(project, now=lambda: FIXED)
    payload["gate"]["passed"] = passed  # the tiny fixture cannot decide the gate; force it
    write_final(payload, project.reports_dir, record_path(project))
    return payload


def _stable(p: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in p.items() if k not in ("runtime_seconds", "peak_rss_mb", "code")}


def test_final_runs_once_and_recover_needs_a_passed_gate(project: Settings) -> None:
    _fixture(project)
    with pytest.raises(RecoveryNotAllowedError, match="--final"):
        run_recover(project)
    payload = _final_with_gate(project, passed=False)
    assert set(payload["results"]["A"]["methods"]) == {"1", "2", "3", "4"}
    assert "coverage80" in payload["results"]["C"]["methods"]["3"]["overall"]
    assert payload["selected"] == "3" and "hazard" not in payload
    assert model_path(project).exists()
    assert "Tune vs Test" in render_final(payload)
    with pytest.raises(FinalAlreadyRunError):
        run_final(project)
    with pytest.raises(FileExistsError):
        write_final(payload, project.reports_dir, record_path(project))
    record = json.loads(record_path(project).read_text(encoding="utf-8"))
    assert record["gate"]["passed"] is False and record["selected"] == "3"
    (project.reports_dir / FINAL_JSON).unlink()  # a fresh clone has no reports/
    with pytest.raises(FinalAlreadyRunError, match=r"final_run.json"):
        run_final(project)
    with pytest.raises(RecoveryNotAllowedError, match="did not beat"):
        run_recover(project)


def test_recover_checks_labels_and_outputs(project: Settings) -> None:
    _fixture(project)
    _final_with_gate(project, passed=True)
    r = run_recover(project, now=lambda: FIXED)
    assert r["checks"]["passed"] and r["checks"]["hours_checked"] > 0
    assert r["checks"]["instock_hours_changed"] == 0 and r["checks"]["below_observed"] == 0
    sd = r["series_days"]
    assert (
        sd["recovered"] + sum(sd["not_recovered"].values()) == sd["with_any_flagged_modelled_hour"]
    )
    assert {"category", "hour", "label"} <= set(r["by"])
    assert r["unmet"]["total"]["3"] >= 0
    daily = pq.read_table(out_dir(project) / "recovered_daily.parquet").to_pandas()
    assert (daily["recovered_total"] >= daily["observed_total"] - 1e-9).all()
    assert daily["low_conf_short_history"].sum() > 0  # first 14 days are labelled, not removed
    hourly = pq.read_table(out_dir(project) / "recovered_hourly.parquet").to_pandas()
    assert (hourly["rec"] >= hourly["obs"] - 1e-12).all()
    assert "Checks" in render_recovery(r)


def test_recover_reads_no_eval(project: Settings) -> None:
    """LEAKAGE RULE: recovery output is identical when eval is corrupted."""
    _fixture(project)
    _final_with_gate(project, passed=True)
    clean = run_recover(project, now=lambda: FIXED)
    clean_daily = pq.read_table(out_dir(project) / "recovered_daily.parquet")
    _fixture(project, poison_eval=True)
    (project.reports_dir / FINAL_JSON).unlink()  # fresh clone: only the record
    poisoned = run_recover(project, now=lambda: FIXED)
    assert json.dumps(_stable(clean), default=str) == json.dumps(_stable(poisoned), default=str)
    assert clean_daily.equals(pq.read_table(out_dir(project) / "recovered_daily.parquet"))
