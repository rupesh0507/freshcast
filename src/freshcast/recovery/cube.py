"""Load train data for the modelled hours into dense arrays (series x day x hour)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.analysis.db import AnalysisDB
from freshcast.recovery.windows import FIRST_HOUR, HOURS, N_HOURS

DISCOUNT_CODES = {"ok": 0, "below_0_2": 1, "zero": 2, "above_one": 3}

F64 = npt.NDArray[np.float64]
B = npt.NDArray[np.bool_]
I64 = npt.NDArray[np.int64]


@dataclass
class Cube:
    series_ids: I64  # (S,)
    store: I64  # (S,)
    category: I64  # (S,)
    demand_type: list[str]  # (S,)
    dates: list[date]  # (D,)
    day_type: npt.NDArray[np.int8]  # (D,) holiday_flag
    sales: F64  # (S, D, H)
    stockout: B  # (S, D, H)
    nos: B  # (S, D) "possibly not on sale" label
    discount: npt.NDArray[np.int8]  # (S, D) DISCOUNT_CODES
    activity: npt.NDArray[np.int8]  # (S, D) activity_flag (known for the day itself)
    meta: dict[str, int] = field(default_factory=dict)

    @property
    def visible(self) -> B:
        """In-stock hours that can be used as demand observations."""
        return ~self.stockout & ~self.nos[:, :, None]


def _ids(series: list[int] | None) -> dict[str, Any]:
    return {"all": 1, "ids": [-1]} if series is None else {"all": 0, "ids": sorted(series)}


def load_cube(db: AnalysisDB, series: list[int] | None = None) -> Cube:
    meta_rows = db.rows("rec_series", **_ids(series))
    series_ids = np.array([r["series_id"] for r in meta_rows], dtype=np.int64)
    date_rows = db.rows("rec_dates")
    dates = [r["dt"] for r in date_rows]
    n_s, n_d = len(series_ids), len(dates)

    sales = np.zeros((n_s, n_d, N_HOURS), dtype=np.float64)
    stockout = np.zeros((n_s, n_d, N_HOURS), dtype=bool)
    filled = 0
    for batch in db.batches(
        "rec_hourly", first_hour=FIRST_HOUR, last_hour=HOURS[-1], **_ids(series)
    ):
        sid = batch.column("series_id").to_numpy().astype(np.int64)
        si = np.searchsorted(series_ids, sid)  # series_ids is sorted
        di = batch.column("day_index").to_numpy().astype(np.int64)
        hi = batch.column("hour_index").to_numpy().astype(np.int64)
        sales[si, di, hi] = batch.column("sale").to_numpy()
        stockout[si, di, hi] = batch.column("is_stockout").to_numpy(zero_copy_only=False)
        filled += len(sid)
    if filled != n_s * n_d * N_HOURS:
        raise ValueError(f"expected {n_s * n_d * N_HOURS} hourly rows, loaded {filled}")

    nos = np.zeros((n_s, n_d), dtype=bool)
    discount = np.zeros((n_s, n_d), dtype=np.int8)
    activity = np.zeros((n_s, n_d), dtype=np.int8)
    for batch in db.batches("rec_daily", **_ids(series)):
        si = np.searchsorted(series_ids, batch.column("series_id").to_numpy().astype(np.int64))
        di = batch.column("day_index").to_numpy().astype(np.int64)
        nos[si, di] = batch.column("is_possibly_not_on_sale").to_numpy(zero_copy_only=False)
        codes = [DISCOUNT_CODES.get(s, 3) for s in batch.column("discount_status").to_pylist()]
        discount[si, di] = np.array(codes, dtype=np.int8)
        activity[si, di] = batch.column("activity_flag").to_numpy().astype(np.int8)

    return Cube(
        series_ids=series_ids,
        store=np.array([r["store_id"] for r in meta_rows], dtype=np.int64),
        category=np.array([r["first_category_id"] for r in meta_rows], dtype=np.int64),
        demand_type=[str(r["demand_type"]) for r in meta_rows],
        dates=dates,
        day_type=np.array([int(r["holiday_flag"]) for r in date_rows], dtype=np.int8),
        sales=sales,
        stockout=stockout,
        nos=nos,
        discount=discount,
        activity=activity,
        meta={"hourly_rows": filled},
    )
