from __future__ import annotations

import pytest

from freshcast.config import Settings
from tests.factory import make_split_pair
from tests.marts_helpers import build, failed, query, validate_rows


@pytest.fixture
def built(project: Settings) -> Settings:
    train, evl = make_split_pair()
    validate_rows(project, train, evl)
    run = build(project, expected_daily_rows=len(train) + len(evl))
    assert run.success, failed(run)
    return project


def test_hourly_is_24x_daily_and_reconciles(built: Settings) -> None:
    n_hour = query(built, "SELECT count(*) FROM fct_series_hour")[0][0]
    n_day = query(built, "SELECT count(*) FROM stg_daily")[0][0]
    assert n_hour == 24 * n_day
    diff = query(
        built,
        """SELECT max(abs(h.s - d.sale_amount)) FROM stg_daily d
           JOIN (SELECT series_id, dt, sum(sale) s FROM fct_series_hour GROUP BY ALL) h
           USING (series_id, dt)""",
    )[0][0]
    assert diff < 1e-9


def test_hourly_values_match_source_arrays(built: Settings) -> None:
    mism = query(
        built,
        """SELECT count(*) FROM fct_series_hour h JOIN stg_daily d USING (series_id, dt)
           WHERE h.sale <> d.hours_sale[h.hour + 1]
              OR h.is_stockout <> (d.hours_stock_status[h.hour + 1] = 1)""",
    )
    assert mism == [(0,)]


def test_hourly_physical_order_is_series_date_hour(built: Settings) -> None:
    out_of_order = query(
        built,
        """SELECT count(*) FROM (
             SELECT (series_id, dt, hour) AS k,
                    lag((series_id, dt, hour)) OVER (ORDER BY rowid) AS p
             FROM fct_series_hour) WHERE p IS NOT NULL AND k <= p""",
    )
    assert out_of_order == [(0,)]


def test_dimensions(built: Settings) -> None:
    assert query(built, "SELECT count(*), sum(n_splits) FROM dim_date") == [(8, 8)]
    assert query(built, "SELECT count(*) FROM dim_series") == [(6,)]
    assert query(built, "SELECT DISTINCT n_train_days, n_eval_days FROM dim_series") == [(6, 2)]
    assert query(built, "SELECT count(*) FROM dim_store") == [(2,)]
    assert query(built, "SELECT count(*) FROM dim_product") == [(3,)]


def test_store_in_two_cities_fails_unique_test(project: Settings) -> None:
    train, evl = make_split_pair()
    train[0]["city_id"] = 99  # store 0 now appears in two cities
    validate_rows(project, train, evl)
    run = build(project)
    assert any("unique_dim_store_store_id" in u for u in failed(run))
