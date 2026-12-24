"""Null simulation for Q5: what ratio does selection alone produce?

World with NO link between demand and stockout days:
  - each series has the same expected demand every day, shaped by the real in-stock hourly
    profile (hours 6..22); hourly demand ~ Poisson(lambda * profile_h);
  - each day starts at 06:00 with a random stock S = round(lambda * U(STOCK_LOW, hi)),
    drawn independently of that day's demand; hi is calibrated so the simulated daytime
    stockout rate matches the real one;
  - sales = min(demand, stock left); no restock during the day.
A stockout usually starts because the last item was sold, so the hours just before it contain
a sale by construction. Any Q5 ratio above 1 here is produced by that selection (and by random
day-to-day variation in realised sales), not by higher underlying demand.

Two flag conventions bound the unknown real one:
  start_empty      an hour is flagged when it starts with zero stock
  runs_out_in_hour an hour is also flagged when stock runs out during it
Normalised sales hide the real item counts, so results are shown on a grid of daily scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

FIRST, LAST = 6, 22  # simulated hours 06:00-22:59
HOURS = np.arange(FIRST, LAST + 1)
STOCK_LOW = 0.3
SCALES = (2, 5, 10, 20, 50, 100)  # expected items per day (06-22)
FLAG_MODES = ("start_empty", "runs_out_in_hour")
SEED = 20261224


@dataclass(frozen=True)
class NullResult:
    scale: float
    flag_mode: str
    stock_high: float
    daytime_stockout_rate: float
    ratio_pre3: float
    episodes_pre3: int
    ratio_gap: float
    episodes_gap: int
    share_flagged_hours_with_sale: float


def simulate_days(
    lam: float,
    profile: npt.NDArray[np.float64],
    n_series: int,
    n_days: int,
    stock_high: float,
    flag_mode: str,
    seed: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Sales and flags, shape (n_series, n_days, n_hours) for hours FIRST..LAST."""
    rng = np.random.default_rng(seed)
    p = profile / profile.sum()
    demand = rng.poisson(lam * p, size=(n_series, n_days, len(p))).astype(np.int64)
    stock0 = np.rint(lam * rng.uniform(STOCK_LOW, stock_high, size=(n_series, n_days)))
    stock0 = stock0.astype(np.int64)
    sales = np.zeros(demand.shape, dtype=np.float64)
    flags = np.zeros(demand.shape, dtype=bool)
    left = stock0.copy()
    for h in range(len(p)):
        start_empty = left == 0
        sold = np.minimum(demand[:, :, h], left)
        runs_out = (~start_empty) & (demand[:, :, h] >= left)
        flags[:, :, h] = start_empty if flag_mode == "start_empty" else (start_empty | runs_out)
        sales[:, :, h] = sold
        left = left - sold
    return sales, flags


def q5_ratios(
    sales: npt.NDArray[np.float64], flags: npt.NDArray[np.bool_], k: int = 3, gap_start: int = 14
) -> tuple[float, int, float, int]:
    """Apply the Q5 main metric (k hours before start) and the gap metric (hours 6-9 for
    starts >= gap_start) exactly as on real data, with stockout-free days as controls."""
    any_flag: npt.NDArray[np.bool_] = np.asarray(flags.any(axis=2))
    first = np.where(any_flag, flags.argmax(axis=2), -1)  # index of first flagged hour
    clean: npt.NDArray[np.bool_] = ~any_flag
    n_clean = clean.sum(axis=1).astype(np.int64)
    has_ctrl = n_clean > 0
    ctrl_mean = (sales * clean[:, :, None]).sum(axis=1) / np.maximum(n_clean, 1)[:, None]
    start_hour = np.where(first >= 0, first + FIRST, -1)

    ok = (start_hour >= FIRST + k) & (start_hour <= LAST) & has_ctrl[:, None]
    si, di = np.nonzero(ok)
    h0 = first[si, di]
    offsets = h0[:, None] - np.arange(1, k + 1)[None, :]  # the k hours before the start
    pre_num = float(sales[si[:, None], di[:, None], offsets].sum())
    pre_den = float(ctrl_mean[si[:, None], offsets].sum())

    early = np.arange(0, 4)  # hours 6..9
    gap_ok = (start_hour >= gap_start) & (start_hour <= LAST) & has_ctrl[:, None]
    gi, gd = np.nonzero(gap_ok)
    gap_num = float(sales[gi[:, None], gd[:, None], early[None, :]].sum())
    gap_den = float(ctrl_mean[gi[:, None], early[None, :]].sum())
    return (
        pre_num / pre_den if pre_den else float("nan"),
        len(si),
        gap_num / gap_den if gap_den else float("nan"),
        len(gi),
    )


def _flagged_with_sale(sales: npt.NDArray[np.float64], flags: npt.NDArray[np.bool_]) -> float:
    """Share of daytime (6-21) flagged hours that still record a sale (real data: 2.92%)."""
    day = slice(0, 21 - FIRST + 1)
    f = flags[:, :, day]
    n = int(f.sum())
    return float(((sales[:, :, day] > 0) & f).sum() / n) if n else float("nan")


def calibrate_stock_high(
    lam: float, profile: npt.NDArray[np.float64], flag_mode: str, target: float, seed: int
) -> float:
    """Pick the stock upper bound whose simulated daytime (6-21) stockout rate is closest
    to the real one. Coarse grid, deterministic."""
    best, best_err = 1.0, float("inf")
    for hi in np.linspace(0.6, 4.0, 69):
        _, flags = simulate_days(lam, profile, 300, 60, float(hi), flag_mode, seed)
        rate = float(flags[:, :, : 21 - FIRST + 1].mean())
        if abs(rate - target) < best_err:
            best, best_err = float(hi), abs(rate - target)
    return best


def run_null(
    profile: npt.NDArray[np.float64],
    target_stockout_rate: float,
    n_series: int = 2000,
    n_days: int = 90,
    scales: tuple[float, ...] = SCALES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    out = []
    for flag_mode in FLAG_MODES:
        for scale in scales:
            hi = calibrate_stock_high(scale, profile, flag_mode, target_stockout_rate, seed)
            sales, flags = simulate_days(scale, profile, n_series, n_days, hi, flag_mode, seed + 1)
            r3, n3, rg, ng = q5_ratios(sales, flags)
            out.append(
                NullResult(
                    scale=scale,
                    flag_mode=flag_mode,
                    stock_high=hi,
                    daytime_stockout_rate=float(flags[:, :, : 21 - FIRST + 1].mean()),
                    ratio_pre3=r3,
                    episodes_pre3=n3,
                    ratio_gap=rg,
                    episodes_gap=ng,
                    share_flagged_hours_with_sale=_flagged_with_sale(sales, flags),
                ).__dict__
            )
    return out
