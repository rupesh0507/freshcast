from __future__ import annotations

import random

from freshcast.validation.checks import stock
from freshcast.validation.models import CheckConfig, Status
from tests.conftest import ViewFactory
from tests.factory import Row


def test_stock_flag_values_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    res = stock.check_stock_flag_values(view(rows), "t", "train", cfg)
    assert res.status is Status.PASS


def test_stock_flag_values_fail(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["hours_stock_status"] = [2, *rows[0]["hours_stock_status"][1:]]
    rows[1]["stock_hour6_22_cnt"] = 18
    res = stock.check_stock_flag_values(view(rows), "t", "train", cfg)
    assert res.status is Status.FAIL
    assert res.metrics["rows_with_invalid_flags"] == 1
    assert res.metrics["rows_with_invalid_count"] == 1


def test_semantics_resolves_one_is_oos_window_6_21(view: ViewFactory, rows: list[Row]) -> None:
    res, sem = stock.check_stock_semantics(view(rows), "t", "train")
    assert res.status is Status.PASS
    assert (sem.oos_value, sem.window) == (1, "6-21")
    assert res.metrics["evidence_a_match_rates"]["flag1_window6-21"] == 1.0
    assert res.metrics["evidence_b_flag_value"] == 1


def test_semantics_resolves_zero_when_flags_inverted(view: ViewFactory, rows: list[Row]) -> None:
    for r in rows:
        r["hours_stock_status"] = [1 - x for x in r["hours_stock_status"]]
    _, sem = stock.check_stock_semantics(view(rows), "t", "train")
    assert sem.oos_value == 0


def test_semantics_unresolved_when_count_is_noise(view: ViewFactory, rows: list[Row]) -> None:
    rng = random.Random(3)
    for r in rows:
        r["stock_hour6_22_cnt"] = rng.randint(0, 17)
    res, sem = stock.check_stock_semantics(view(rows), "t", "train")
    assert res.status is Status.WARN
    assert sem.oos_value is None
    assert sem.evidence_a is None


def test_semantics_unresolved_when_evidence_disagrees(view: ViewFactory, rows: list[Row]) -> None:
    # Counts still say 1 = OOS, but flagged hours sell MORE: evidence B must disagree.
    for r in rows:
        r["hours_sale"] = [1.0 if f else 0.0 for f in r["hours_stock_status"]]
        r["sale_amount"] = sum(r["hours_sale"])
    res, sem = stock.check_stock_semantics(view(rows), "t", "train")
    assert sem.evidence_a == 1
    assert sem.evidence_b == 0
    assert sem.oos_value is None
    assert res.status is Status.WARN


def test_count_consistency_pass(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    con = view(rows)
    _, sem = stock.check_stock_semantics(con, "t", "train")
    res = stock.check_stock_count_consistency(con, "t", "train", cfg, sem)
    assert res.status is Status.PASS


def test_count_consistency_warn(view: ViewFactory, rows: list[Row], cfg: CheckConfig) -> None:
    rows[0]["stock_hour6_22_cnt"] += 1
    con = view(rows)
    _, sem = stock.check_stock_semantics(con, "t", "train")
    assert sem.oos_value == 1  # 35/36 rows still match: semantics stays resolved
    res = stock.check_stock_count_consistency(con, "t", "train", cfg, sem)
    assert res.status is Status.WARN
    assert res.metrics["mismatched_rows"] == 1
    assert res.metrics["flags_below_count"] == 1


def test_count_consistency_skipped_when_unresolved(
    view: ViewFactory, rows: list[Row], cfg: CheckConfig
) -> None:
    sem = stock.StockSemantics(oos_value=None, window=None, evidence_a=None, evidence_b=None)
    res = stock.check_stock_count_consistency(view(rows), "t", "train", cfg, sem)
    assert res.status is Status.WARN
    assert "skipped" in res.message
