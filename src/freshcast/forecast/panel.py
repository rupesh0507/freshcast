"""Module 4 daily panel (TRAIN only; ADR 0004): one row per series-day with the three targets.

Daily demand = the modelled hours 05:00-22:59. "Possibly not on sale" (NOS) days get no target.
  a  raw:        observed sales.
  b  simple fix: in-stock sales / share, share = sum of method 3's as-of hourly profile (days < d,
                 k = 100) over the day's in-stock hours. share >= MIN_SHARE: max(observed,
                 in-stock sales / share); share < MIN_SHARE (incl. no in-stock hour): max(observed,
                 L), L = method 3's as-of expected day level; no history: observed.
  c  recovered:  method 3 recovered total (Module 3 `recover`); observed on days without a stockout
                 or without recovery history.
The share and level for day d use only days < d; day d's own stock flags define its in-stock hours.
Low-confidence labels come from Module 3 and apply to recovered series-days only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube
from freshcast.recovery.final import M3_FROZEN
from freshcast.recovery.labels import LABELS
from freshcast.recovery.state import HistoryState

F64 = npt.NDArray[np.float64]
B = npt.NDArray[np.bool_]
MIN_SHARE = 0.2
B_RULES = ("share", "level", "observed", "nos")  # which rule set target b
LOW_CONF_COLUMNS = tuple(f"low_conf_{x}" for x in (*LABELS, "any"))


@dataclass
class Panel:
    """(S, D) arrays; NaN targets on NOS days."""

    observed: F64
    instock_sales: F64
    n_instock: npt.NDArray[np.int64]
    share: F64
    level: F64
    fully_in_stock: B
    nos: B
    target_a: F64
    target_b: F64
    target_c: F64
    b_rule: npt.NDArray[np.int8]  # index into B_RULES
    recovered: B  # Module 3 recovered this series-day
    low_conf: dict[str, B]


def asof_share_and_level(cube: Cube) -> tuple[F64, F64]:
    """Expected in-stock share and expected day level for every series-day, from days < d."""
    n_s, n_d, _ = cube.sales.shape
    share = np.zeros((n_s, n_d))
    level = np.zeros((n_s, n_d))
    state = HistoryState(cube)
    k, version = float(M3_FROZEN["k"]), str(M3_FROZEN["version"])
    for d in range(n_d):
        st = state.day_stats(d, k, version)
        share[:, d] = (st.profile * ~cube.stockout[:, d, :]).sum(axis=1)
        level[:, d] = st.level
        state.advance(d)
    return share, level


def build_arrays(cube: Cube, recovered: dict[str, Any]) -> Panel:
    """Targets a, b, c. `recovered` holds Module 3 daily output as arrays: series_index, day,
    recovered_total, recovered (bool) and the low_conf_* columns."""
    n_s, n_d, _ = cube.sales.shape
    observed = cube.sales.sum(axis=2)
    instock = ~cube.stockout
    instock_sales = (cube.sales * instock).sum(axis=2)
    n_instock = instock.sum(axis=2).astype(np.int64)
    nos = cube.nos.copy()
    fully = (n_instock == cube.sales.shape[2]) & ~nos
    share, level = asof_share_and_level(cube)
    share = np.where(n_instock == cube.sales.shape[2], 1.0, share)  # exact on full days

    big = share >= MIN_SHARE
    has_level = level > 0
    b = np.where(
        big,
        np.maximum(observed, instock_sales / np.where(big, share, 1.0)),
        np.where(has_level, np.maximum(observed, level), observed),
    )
    rule = np.where(big, 0, np.where(has_level, 1, 2)).astype(np.int8)

    c = observed.copy()
    rec = np.zeros((n_s, n_d), dtype=bool)
    si, di = recovered["series_index"], recovered["day"]
    ok = np.asarray(recovered["recovered"], dtype=bool)
    c[si[ok], di[ok]] = np.maximum(observed[si[ok], di[ok]], recovered["recovered_total"][ok])
    rec[si[ok], di[ok]] = True
    low = {}
    for col in LOW_CONF_COLUMNS:
        m = np.zeros((n_s, n_d), dtype=bool)
        m[si[ok], di[ok]] = np.asarray(recovered[col], dtype=bool)[ok]
        low[col] = m

    nan = np.nan
    return Panel(
        observed=observed,
        instock_sales=instock_sales,
        n_instock=n_instock,
        share=share,
        level=level,
        fully_in_stock=fully,
        nos=nos,
        target_a=np.where(nos, nan, observed),
        target_b=np.where(nos, nan, b),
        target_c=np.where(nos, nan, c),
        b_rule=np.where(nos, 3, rule).astype(np.int8),
        recovered=rec & ~nos,
        low_conf=low,
    )


def summary(p: Panel) -> dict[str, Any]:
    keep = ~p.nos
    partial = keep & ~p.fully_in_stock
    tot = {
        g: {arm: float(np.nansum(getattr(p, f"target_{arm}")[m])) for arm in ("a", "b", "c")}
        for g, m in (("all", keep), ("fully_in_stock", p.fully_in_stock), ("partial", partial))
    }
    rules = {name: int((p.b_rule == i).sum()) for i, name in enumerate(B_RULES)}
    return {
        "series_days": int(p.nos.size),
        "nos_series_days": int(p.nos.sum()),
        "fully_in_stock_series_days": int(p.fully_in_stock.sum()),
        "partial_series_days": int(partial.sum()),
        "recovered_series_days": int(p.recovered.sum()),
        "low_conf_series_days": int(p.low_conf["low_conf_any"].sum()),
        "b_rule_counts": rules,
        "target_totals": tot,
        "ratio_to_raw": {
            g: {arm: v[arm] / v["a"] if v["a"] else None for arm in ("b", "c")}
            for g, v in tot.items()
        },
        "checks": {
            "b_below_observed": int(
                (np.nan_to_num(p.target_b) < np.nan_to_num(p.target_a) - 1e-9).sum()
            ),
            "c_below_observed": int(
                (np.nan_to_num(p.target_c) < np.nan_to_num(p.target_a) - 1e-9).sum()
            ),
            "fully_in_stock_b_differs_from_a": int(
                (np.abs(p.target_b - p.target_a)[p.fully_in_stock] > 1e-9).sum()
            ),
            "fully_in_stock_c_differs_from_a": int(
                (np.abs(p.target_c - p.target_a)[p.fully_in_stock] > 1e-9).sum()
            ),
        },
    }
