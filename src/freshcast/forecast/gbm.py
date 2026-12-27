"""Module 4 M4.3: LightGBM forecasts for arms a, b, c (ADR 0004, fixed before results).

Training rows for origin o: pseudo-origins o-7, o-14, o-21, o-28, horizons 1-7, so every label
day is on or before o; NOS label days are dropped. Label = target / level, where level = raw
28-day mean to the pseudo-origin + 0.05 (the same for every arm); predictions are multiplied
back. Features at pseudo-origin o' for target day f use data up to o' only, or calendar data and
planned discount/activity for f. Models: P10, P50, P90 (quantile loss) and a mean model (squared
error). No calibration; crossing quantiles are put back in order and counted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.forecast.panel import Panel
from freshcast.recovery.cube import Cube

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
I64 = npt.NDArray[np.int64]

HORIZON = 7
PSEUDO_LAGS = (7, 14, 21, 28)
LEVEL_FLOOR = 0.05
QUANTILES = (0.1, 0.5, 0.9)
LEARNING_RATE = 0.05
GRID: tuple[tuple[int, int], ...] = ((31, 100), (63, 200), (127, 500), (255, 1000))
TREES = (150, 300, 600)
BASE_PARAMS: dict[str, Any] = {
    "learning_rate": LEARNING_RATE,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 20261227,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
    "verbosity": -1,
}
FEATURES = (
    "horizon",
    "dow",
    "holiday",
    "discount",
    "activity",
    "category",
    "level",
    "ma7",
    "ma28",
    "last",
    "sdow1",
    "sdow2",
    "std28",
    "trend",
    "zero28",
    "ma7_r",
    "ma28_r",
    "last_r",
    "sdow1_r",
    "sdow2_r",
    "so_days7",
    "so_hours7",
    "so_days28",
    "so_hours28",
    "instock_last",
    "nos_last",
)
RECOVERED_FEATURES = ("rec_ma7_r", "rec_ma28_r", "rec_sdow1_r")
SENSITIVITY_DROP = ("discount", "activity")
CATEGORICAL = ("dow", "category")


@dataclass
class Inputs:
    """(S, D) arrays known day by day; NaN sales on NOS days."""

    raw: F64
    flagged: F64  # flagged modelled hours per day
    instock: F64  # in-stock modelled hours per day
    nos: npt.NDArray[np.bool_]
    recovered: F64  # target c (secondary arm features only)
    dow: I64  # (D,)
    holiday: I64  # (D,)
    discount: npt.NDArray[np.int8]
    activity: npt.NDArray[np.int8]
    category: I64  # (S,)


def inputs(cube: Cube, panel: Panel) -> Inputs:
    flagged = cube.stockout.sum(axis=2).astype(np.float64)
    return Inputs(
        raw=panel.target_a,
        flagged=flagged,
        instock=cube.sales.shape[2] - flagged,
        nos=cube.nos,
        recovered=panel.target_c,
        dow=np.array([d.weekday() for d in cube.dates], dtype=np.int64),
        holiday=cube.day_type.astype(np.int64),
        discount=cube.discount,
        activity=cube.activity,
        category=cube.category,
    )


def _nanmean(x: F64) -> F64:
    cnt = np.isfinite(x).sum(axis=1)
    return np.where(cnt > 0, np.nansum(x, axis=1) / np.maximum(cnt, 1), np.nan)


def features_at(inp: Inputs, o: int, names: tuple[str, ...]) -> tuple[F32, F64]:
    """(S * HORIZON, F) features at origin o for days o+1..o+7 (row = series * 7 + h - 1) and
    the (S,) level. Uses inp[:, :o+1] plus calendar and planned discount/activity for the
    target day."""
    n_s = inp.raw.shape[0]
    raw = inp.raw[:, : o + 1]
    w7, w28 = raw[:, max(0, o - 6) :], raw[:, max(0, o - 27) :]
    with np.errstate(all="ignore"):
        ma7, ma28 = _nanmean(w7), _nanmean(w28)
        std28 = np.nanstd(w28, axis=1)
        zero28 = np.nansum(w28 == 0, axis=1) / np.maximum(np.isfinite(w28).sum(axis=1), 1)
    level = np.nan_to_num(ma28, nan=0.0) + LEVEL_FLOOR
    fl7, fl28 = inp.flagged[:, max(0, o - 6) : o + 1], inp.flagged[:, max(0, o - 27) : o + 1]
    base = {
        "level": level,
        "ma7": ma7,
        "ma28": ma28,
        "last": raw[:, o],
        "std28": std28,
        "trend": ma7 / (np.nan_to_num(ma28) + LEVEL_FLOOR),
        "zero28": zero28,
        "ma7_r": ma7 / level,
        "ma28_r": ma28 / level,
        "last_r": raw[:, o] / level,
        "so_days7": (fl7 > 0).mean(axis=1),
        "so_hours7": fl7.mean(axis=1),
        "so_days28": (fl28 > 0).mean(axis=1),
        "so_hours28": fl28.mean(axis=1),
        "instock_last": inp.instock[:, o],
        "nos_last": inp.nos[:, o].astype(float),
        "category": inp.category.astype(float),
    }
    if any(n.startswith("rec_") for n in names):
        rec = inp.recovered[:, : o + 1]
        with np.errstate(all="ignore"):
            base["rec_ma7_r"] = _nanmean(rec[:, max(0, o - 6) :]) / level
            base["rec_ma28_r"] = _nanmean(rec[:, max(0, o - 27) :]) / level
    X = np.empty((n_s, HORIZON, len(names)), dtype=np.float32)
    for h in range(1, HORIZON + 1):
        f = o + h
        per_h = base | {
            "horizon": np.full(n_s, h, dtype=float),
            "dow": np.full(n_s, inp.dow[f], dtype=float),
            "holiday": np.full(n_s, inp.holiday[f], dtype=float),
            "discount": inp.discount[:, f].astype(float),
            "activity": inp.activity[:, f].astype(float),
            "sdow1": raw[:, f - 7],
            "sdow2": raw[:, f - 14],
            "sdow1_r": raw[:, f - 7] / level,
            "sdow2_r": raw[:, f - 14] / level,
        }
        if "rec_sdow1_r" in names:
            per_h["rec_sdow1_r"] = inp.recovered[:, f - 7] / level
        for j, name in enumerate(names):
            X[:, h - 1, j] = per_h[name]
    return X.reshape(n_s * HORIZON, len(names)), level


def training_set(inp: Inputs, target: F64, o: int, names: tuple[str, ...]) -> tuple[F32, F64, I64]:
    """Rows from pseudo-origins o-7..o-28; returns X, label (target / level) and label days."""
    xs, ys, days = [], [], []
    n_s = target.shape[0]
    for lag in PSEUDO_LAGS:
        op = o - lag
        X, level = features_at(inp, op, names)
        f = op + np.tile(np.arange(1, HORIZON + 1), n_s)
        s = np.repeat(np.arange(n_s), HORIZON)
        y = target[s, f] / level[s]
        ok = np.isfinite(y)
        xs.append(X[ok])
        ys.append(y[ok])
        days.append(f[ok])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(days)


def fix_crossing(q: F64) -> tuple[F64, int]:
    """(3, N) quantiles put back in order per row; returns the count of rows that needed it."""
    crossed = int(((q[0] > q[1]) | (q[1] > q[2])).sum())
    return np.sort(q, axis=0), crossed


@dataclass
class ArmModel:
    boosters: dict[str, Any] = field(default_factory=dict)  # "q0.1", "q0.5", "q0.9", "mean"
    trees: int = 0
    seconds: float = 0.0
    gain: dict[str, float] = field(default_factory=dict)


def _params(leaves: int, min_leaf: int, objective: str, alpha: float | None) -> dict[str, Any]:
    p = BASE_PARAMS | {"num_leaves": leaves, "min_data_in_leaf": min_leaf, "objective": objective}
    if alpha is not None:
        p["alpha"] = alpha
    return p


def fit_arm(
    X: F32,
    y: F64,
    names: tuple[str, ...],
    leaves: int,
    min_leaf: int,
    trees: int,
    with_mean: bool = True,
) -> ArmModel:
    import lightgbm as lgb

    t0 = time.perf_counter()
    cats = [names.index(c) for c in CATEGORICAL if c in names]
    ds = lgb.Dataset(X, label=y, feature_name=list(names), categorical_feature=cats,
                     free_raw_data=False)  # fmt: skip
    m = ArmModel(trees=trees)
    for q in QUANTILES:
        m.boosters[f"q{q}"] = lgb.train(_params(leaves, min_leaf, "quantile", q), ds, trees)
    if with_mean:
        m.boosters["mean"] = lgb.train(_params(leaves, min_leaf, "regression", None), ds, trees)
    g = m.boosters["q0.5"].feature_importance(importance_type="gain")
    m.gain = dict(zip(names, map(float, g / max(g.sum(), 1e-12)), strict=True))
    m.seconds = time.perf_counter() - t0
    return m


def predict(
    m: ArmModel, X: F32, level: F64, rows: I64, trees: int | None = None
) -> tuple[F64, F64 | None, int]:
    """(3, N) quantiles and (N,) mean (daily demand, >= 0) for flat feature rows `rows`."""
    n = trees or m.trees
    lv = level[rows // HORIZON]
    q = np.stack([m.boosters[f"q{a}"].predict(X[rows], num_iteration=n) for a in QUANTILES])
    q = np.maximum(q * lv[None, :], 0.0)
    q, crossed = fix_crossing(q)
    mean = None
    if "mean" in m.boosters:
        mean = np.maximum(m.boosters["mean"].predict(X[rows], num_iteration=n) * lv, 0.0)
    return q, mean, crossed
