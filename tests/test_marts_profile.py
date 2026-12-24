from __future__ import annotations

from freshcast.config import Settings
from tests.factory import make_split_pair
from tests.marts_helpers import assert_rows_close, build, failed, query, validate_rows


def test_profile_is_train_only_one_row_per_series(project: Settings) -> None:
    train, evl = make_split_pair()
    validate_rows(project, train, evl)
    assert build(project).success
    rows = query(project, "SELECT count(*), min(n_days), max(n_days) FROM mart_series_profile")
    assert rows == [(6, 6, 6)]  # 6 series, 6 TRAIN days each (eval's 2 days excluded)


def test_profile_ignores_eval_values(project: Settings) -> None:
    """Poison eval: profile must be identical to the clean build."""
    train, evl = make_split_pair()
    validate_rows(project, train, evl)
    assert build(project).success
    cols = (
        "series_id, avg_daily_sale, zero_sales_rate, stockout_rate_daytime, adi, cv2, demand_type"
    )
    clean = query(project, f"SELECT {cols} FROM mart_series_profile ORDER BY series_id")

    for r in evl:
        r["hours_sale"] = [v * 1000 + 5 for v in r["hours_sale"]]
        r["sale_amount"] = sum(r["hours_sale"])
        r["hours_stock_status"] = [1] * 24
        r["stock_hour6_22_cnt"] = 16
    validate_rows(project, train, evl)
    run = build(project)
    assert run.success, failed(run)
    poisoned = query(project, f"SELECT {cols} FROM mart_series_profile ORDER BY series_id")
    assert_rows_close(poisoned, clean)


def test_demand_type_insufficient_when_few_full_days(project: Settings) -> None:
    # Fixture series have 6 train days, below min_full_instock_days = 14.
    train, evl = make_split_pair()
    validate_rows(project, train, evl)
    assert build(project).success
    assert query(project, "SELECT DISTINCT demand_type FROM mart_series_profile") == [
        ("insufficient_data",)
    ]


def test_demand_type_classified_with_relaxed_thresholds(project: Settings) -> None:
    train, evl = make_split_pair(train_days=20)
    validate_rows(project, train, evl)
    run = build(project, min_full_instock_days=1, min_nonzero_days=2)
    assert run.success, failed(run)
    types = {t for (t,) in query(project, "SELECT DISTINCT demand_type FROM mart_series_profile")}
    assert types <= {"smooth", "intermittent", "erratic", "lumpy"}
    check = query(
        project,
        """SELECT count(*) FROM mart_series_profile WHERE demand_type <> CASE
             WHEN adi < 1.32 AND cv2 < 0.49 THEN 'smooth'
             WHEN adi >= 1.32 AND cv2 < 0.49 THEN 'intermittent'
             WHEN adi < 1.32 THEN 'erratic' ELSE 'lumpy' END""",
    )
    assert check == [(0,)]
