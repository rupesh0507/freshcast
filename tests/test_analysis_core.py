from __future__ import annotations

import numpy as np
import pytest

from freshcast.analysis.bootstrap import cluster_bootstrap, difference_of_ratios, ratio
from freshcast.analysis.db import sql_text
from freshcast.analysis.leakage import scan_package, violations


def _clusters(seed: int = 0, n: int = 300) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    den = rng.integers(50, 150, n).astype(float)
    num = den * 0.5 + rng.normal(0, 5, n)  # true ratio 0.5
    return {"num": num, "den": den}


def test_bootstrap_is_repeatable_with_fixed_seed() -> None:
    a = cluster_bootstrap(_clusters(), ratio("num", "den"), "store", seed=7)
    b = cluster_bootstrap(_clusters(), ratio("num", "den"), "store", seed=7)
    c = cluster_bootstrap(_clusters(), ratio("num", "den"), "store", seed=8)
    assert a == b
    assert (a.lo, a.hi) != (c.lo, c.hi)


def test_bootstrap_ci_covers_truth_and_brackets_estimate() -> None:
    e = cluster_bootstrap(_clusters(), ratio("num", "den"), "store", n_boot=1000)
    assert e.lo < 0.5 < e.hi
    assert e.lo <= e.value <= e.hi
    assert e.n_clusters == 300 and e.n_boot == 1000


def test_bootstrap_zero_spread_when_every_cluster_identical() -> None:
    same = {"num": np.full(10, 2.0), "den": np.full(10, 4.0)}
    e = cluster_bootstrap(same, ratio("num", "den"), "series", n_boot=200)
    assert e.value == e.lo == e.hi == 0.5


def test_difference_of_ratios_and_input_checks() -> None:
    d = {"a": np.array([1.0, 1.0]), "b": np.array([2.0, 2.0]),
         "c": np.array([1.0, 1.0]), "e": np.array([4.0, 4.0])}  # fmt: skip
    assert difference_of_ratios("a", "b", "c", "e")(d) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        cluster_bootstrap({"x": np.ones(3), "y": np.ones(4)}, ratio("x", "y"), "s")
    with pytest.raises(ValueError):
        cluster_bootstrap({"x": np.ones(1), "y": np.ones(1)}, ratio("x", "y"), "s")


def test_every_analysis_sql_file_reads_train_only_views() -> None:
    assert scan_package() == {}


@pytest.mark.parametrize(
    "bad",
    [
        "select * from fct_series_hour",
        "select * from ana_hour where split = 'eval'",
        "select * from read_parquet('x.parquet')",
        "with t as (select 1) select * from t join stg_daily using (x)",
        "select * from main.mart_series_profile",
    ],
)
def test_leakage_scanner_catches_bad_sql(bad: str) -> None:
    assert violations(bad)


def test_leakage_scanner_allows_ctes_functions_and_comments() -> None:
    ok = """-- comments may say eval or fct_series_hour
            with x as (select * from ana_hour), y as (select * from range(3))
            select * from x join y on true join ana_episode using (series_id)"""
    assert violations(ok) == []


def test_sql_params_are_validated() -> None:
    assert "0, 1, 22" in sql_text("q1_store_clusters", night=[22, 0, 1], day=[6])
    with pytest.raises(TypeError):
        sql_text("q1_store_clusters", night="1; drop table x", day=[6])


def test_modelled_hours_rule_and_committed_decision() -> None:
    from freshcast.analysis.decisions import MODELLED_HOURS
    from freshcast.analysis.q1_hours import modelled_hours

    share = dict.fromkeys(range(24), 0.0) | {5: 0.0102, 6: 0.05, 22: 0.0105, 23: 0.0062}
    assert modelled_hours(share, 0.01) == [5, 6, 22]
    assert tuple(range(5, 23)) == MODELLED_HOURS
