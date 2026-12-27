"""Did demand rise in June? (Module 4 plan, M4.1; TRAIN only, in-stock hours only.)

Implied demand per series-day = in-stock sales / expected in-stock share (method 3's as-of
profile, days < d). Rows: non-NOS series-days with share >= MIN_SHARE and day >= 14 (enough
history for the profile). Weekly index = (sum of in-stock sales / sum of shares) in week w,
relative to the base week (the first full Monday-Sunday week after day 14). 95% CIs resample
stores. Fully in-stock days alone (share = 1) are shown as a check; they are quieter days.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.analysis.bootstrap import cluster_bootstrap, ratio_of_ratios
from freshcast.forecast.panel import MIN_SHARE, Panel
from freshcast.recovery.windows import MIN_HISTORY_DAYS

F64 = npt.NDArray[np.float64]


def _store_sums(store: npt.NDArray[np.int64], v: F64, uniq: npt.NDArray[np.int64]) -> F64:
    idx = np.searchsorted(uniq, store)
    return np.bincount(idx, weights=v, minlength=len(uniq)).astype(np.float64)


def _index(
    store: npt.NDArray[np.int64], num: F64, den: F64, m: Any, base: Any, uniq: npt.NDArray[np.int64]
) -> dict[str, Any]:
    arrays = {
        "n1": _store_sums(store[m], num[m], uniq),
        "d1": _store_sums(store[m], den[m], uniq),
        "n0": _store_sums(store[base], num[base], uniq),
        "d0": _store_sums(store[base], den[base], uniq),
    }
    return cluster_bootstrap(arrays, ratio_of_ratios("n1", "d1", "n0", "d0"), "store").as_dict()


def weekly_trend(
    p: Panel, dates: list[date], store_of_series: npt.NDArray[np.int64], holiday: Any
) -> dict[str, Any]:
    n_s, n_d = p.share.shape
    day = np.broadcast_to(np.arange(n_d), (n_s, n_d))
    ok = ~p.nos & (p.share >= MIN_SHARE) & (day >= MIN_HISTORY_DAYS)
    si, di = np.nonzero(ok)
    store = store_of_series[si]
    uniq = np.unique(store)
    num, den = p.instock_sales[si, di], p.share[si, di]
    full = p.fully_in_stock[si, di]
    monday = [d - timedelta(days=d.weekday()) for d in dates]
    week = np.array([monday[d] for d in di])
    first = dates[MIN_HISTORY_DAYS]
    base_week = first if first.weekday() == 0 else first + timedelta(days=7 - first.weekday())
    base = week == base_week
    weeks = []
    for w in sorted(set(week.tolist())):
        if w < base_week:
            continue
        m = week == w
        days_in = sorted({dates[d] for d in di[m]})
        weeks.append(
            {
                "week_start": str(w),
                "days": len(days_in),
                "series_days": int(m.sum()),
                "holiday_share": float(np.mean([holiday[dates.index(x)] for x in days_in])),
                "implied_index": _index(store, num, den, m, base, uniq),
                "fully_in_stock_index": _index(
                    store, num, np.ones_like(num), m & full, base & full, uniq
                ),
                "stockout_day_share": float(1 - full[m].mean()),
            }
        )
    month = np.array([dates[d].month for d in di])
    june = month == 6
    may = month == 5
    return {
        "rows": len(si),
        "base_week": str(base_week),
        "min_share": MIN_SHARE,
        "weeks": weeks,
        "june_vs_may": {
            "implied": _index(store, num, den, june, may, uniq),
            "fully_in_stock_only": _index(
                store, num, np.ones_like(num), june & full, may & full, uniq
            ),
            "june_days": f"{dates[di[june].min()]} to {dates[di[june].max()]}"
            if june.any()
            else None,
        },
    }
