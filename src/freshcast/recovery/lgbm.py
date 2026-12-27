"""Method 4: LightGBM with a count-style (Tweedie / Poisson) loss.

Rows: one per unavailable (hidden) hour of a case (training: one per TARGET hour).
Features use ONLY: as-of history (days < d, via HistoryState / HistoryMeans) and the same
day's AVAILABLE hours (before or after the gap). Never hidden hours, never later days.
Method 4 training rows: fake gaps on fully in-stock Fit-train days. Method 4b (ADR 0003): the
same features and settings, fake gaps on ALL non-NOS Fit-train days, targets only in really
in-stock hours, rows weighted by 1 / P(still in stock) from hazard.py.
Early stopping and loss choice: Fit hold-out. Intervals: split-conformal on the Fit hold-out,
binned by predicted hidden total (weighted quantiles when weights are given).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.methods import INTERVAL, Estimates, apply_rules
from freshcast.recovery.state import DayStats
from freshcast.storage.files import atomic_write_text, tmp_sibling

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
I64 = npt.NDArray[np.int64]

FEATURES = (
    "hour",
    "day_type",
    "dow",
    "category",
    "discount",
    "activity",
    "cell_mean",
    "level",
    "share",
    "expected",
    "visible_sales",
    "expected_visible",
    "visible_ratio",
    "visible_share",
    "n_visible",
    "prev_sale",
    "prev_dist",
    "next_sale",
    "next_dist",
    "trail7",
    "trail28",
)
CATEGORICAL = ("dow", "category", "discount")
OBJECTIVES: tuple[tuple[str, dict[str, float]], ...] = (
    ("tweedie_1.2", {"tweedie_variance_power": 1.2}),
    ("tweedie_1.5", {"tweedie_variance_power": 1.5}),
    ("poisson", {}),
)
BASE_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 20261224,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
    "verbosity": -1,
}
CONFORMAL_BINS = 10


@dataclass
class Rows:
    X: F32  # (R, F)
    case: I64  # (R,) case index
    hour: I64  # (R,) hour index


def _neighbours(avail: npt.NDArray[np.bool_]) -> tuple[I64, I64]:
    """Index of the nearest available hour strictly before / after each hour (-1 if none)."""
    n, h = avail.shape
    idx = np.arange(h)[None, :]
    a = np.where(avail, idx, -1)
    prev_incl = np.maximum.accumulate(a, axis=1)
    prev = np.concatenate([np.full((n, 1), -1), prev_incl[:, :-1]], axis=1)
    b = np.where(avail, idx, h)
    next_incl = np.minimum.accumulate(b[:, ::-1], axis=1)[:, ::-1]
    nxt = np.concatenate([next_incl[:, 1:], np.full((n, 1), h)], axis=1)
    return prev.astype(np.int64), np.where(nxt >= h, -1, nxt).astype(np.int64)


def _row_block(
    cube: Cube,
    cases: Cases,
    idx: I64,
    unavail: npt.NDArray[np.bool_],
    observed: F64,
    target_mask: npt.NDArray[np.bool_],
    d: int,
    stats: DayStats,
    cell_mean: F64,
    trail7: F64,
    trail28: F64,
) -> tuple[F32, I64, I64]:
    s = cases.series[idx]
    avail = ~unavail
    prof = stats.profile[s]
    lvl = stats.level[s]
    y = (observed * avail).sum(axis=1)
    mu_v = lvl * (prof * avail).sum(axis=1)
    prev, nxt = _neighbours(avail)
    ci, hi = np.nonzero(target_mask)
    rows = len(ci)
    X = np.empty((rows, len(FEATURES)), dtype=np.float32)
    si = s[ci]
    pv, nx = prev[ci, hi], nxt[ci, hi]
    obs_rows = observed[ci]
    prev_sale = np.where(pv >= 0, obs_rows[np.arange(rows), np.maximum(pv, 0)], np.nan)
    next_sale = np.where(nx >= 0, obs_rows[np.arange(rows), np.maximum(nx, 0)], np.nan)
    cols = {
        "hour": hi,
        "day_type": np.full(rows, cube.day_type[d]),
        "dow": np.full(rows, date.weekday(cube.dates[d])),
        "category": cube.category[si],
        "discount": cube.discount[si, d],
        "activity": cube.activity[si, d],
        "cell_mean": cell_mean[si, hi],
        "level": lvl[ci],
        "share": prof[ci, hi],
        "expected": lvl[ci] * prof[ci, hi],
        "visible_sales": y[ci],
        "expected_visible": mu_v[ci],
        "visible_ratio": (y[ci] + 0.01) / (mu_v[ci] + 0.01),
        "visible_share": (prof * avail).sum(axis=1)[ci],
        "n_visible": avail.sum(axis=1)[ci],
        "prev_sale": prev_sale,
        "prev_dist": np.where(pv >= 0, hi - pv, np.nan),
        "next_sale": next_sale,
        "next_dist": np.where(nx >= 0, nx - hi, np.nan),
        "trail7": trail7[si],
        "trail28": trail28[si],
    }
    for j, name in enumerate(FEATURES):
        X[:, j] = cols[name]
    return X, idx[ci], hi.astype(np.int64)


def build_rows(
    cube: Cube,
    cases: Cases,
    idx: I64,
    d: int,
    stats: DayStats,
    cell_mean: F64,
    trail7: F64,
    trail28: F64,
    targets_only: bool = False,
) -> Rows:
    """Rows for the hidden hours (training: only the target hours) of cases `idx` on day d.
    Features always see the full unavailable mask, so they are the same either way."""
    u = cases.unavailable[idx]
    o = cases.observed[idx]
    tm = cases.scored[idx] if targets_only else u
    X, ci, hi = _row_block(cube, cases, idx, u, o, tm, d, stats, cell_mean, trail7, trail28)
    return Rows(X=X, case=ci, hour=hi)


def concat(parts: list[Rows]) -> Rows:
    if not parts:
        return Rows(
            np.zeros((0, len(FEATURES)), np.float32),
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
        )
    return Rows(
        X=np.concatenate([p.X for p in parts]),
        case=np.concatenate([p.case for p in parts]),
        hour=np.concatenate([p.hour for p in parts]),
    )


@dataclass
class TrainedModel:
    objective: str
    booster: Any
    best_iteration: int
    holdout_wape: dict[str, float]
    train_seconds: float
    train_rows: int
    feature_gain: dict[str, float] = field(default_factory=dict)
    bin_edges: F64 = field(default_factory=lambda: np.zeros(0))
    bin_q: F64 = field(default_factory=lambda: np.zeros((0, 2)))


def _dataset(rows: Rows, y: F64, ref: Any = None, weight: F64 | None = None) -> Any:
    import lightgbm as lgb

    cats = [FEATURES.index(c) for c in CATEGORICAL]
    return lgb.Dataset(
        rows.X,
        label=y,
        weight=weight,
        feature_name=list(FEATURES),
        categorical_feature=cats,
        reference=ref,
        free_raw_data=False,
    )


def train(
    train_rows: Rows,
    y_train: F64,
    hold_rows: Rows,
    y_hold: F64,
    hold_case_total: Any,
    w_train: F64 | None = None,
    w_hold: F64 | None = None,
) -> TrainedModel:
    """Train each objective with early stopping on hold-out rows; keep the one with the lowest
    hold-out case-level WAPE (hidden totals; weighted when the caller's scorer is)."""
    import lightgbm as lgb

    best: TrainedModel | None = None
    scores: dict[str, float] = {}
    dtrain = _dataset(train_rows, y_train, weight=w_train)
    dhold = _dataset(hold_rows, y_hold, dtrain, weight=w_hold)
    for name, extra in OBJECTIVES:
        params = BASE_PARAMS | {"objective": name.split("_")[0]} | extra
        t0 = time.perf_counter()
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=2000,
            valid_sets=[dhold],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        secs = time.perf_counter() - t0
        pred = booster.predict(hold_rows.X, num_iteration=booster.best_iteration)
        wape = hold_case_total(pred)
        scores[name] = wape
        if best is None or wape < scores[best.objective]:
            gain = booster.feature_importance(importance_type="gain")
            best = TrainedModel(
                objective=name,
                booster=booster,
                best_iteration=int(booster.best_iteration),
                holdout_wape={},
                train_seconds=secs,
                train_rows=len(y_train),
                feature_gain=dict(
                    zip(FEATURES, map(float, gain / max(gain.sum(), 1e-12)), strict=True)
                ),
            )
    assert best is not None
    best.holdout_wape = scores
    return best


def predict_hourly(model: TrainedModel, cases: Cases, rows: Rows) -> tuple[F64, F64]:
    """(expected (N, H) with predictions on hidden hours, hidden totals (N,))."""
    pred = (
        model.booster.predict(rows.X, num_iteration=model.best_iteration)
        if len(rows.case)
        else np.zeros(0)
    )
    expected = np.zeros(cases.observed.shape)
    expected[rows.case, rows.hour] = np.maximum(pred, 0.0)
    hidden_total = (np.where(cases.unavailable, expected, 0.0)).sum(axis=1)
    return expected, hidden_total


def weighted_quantile(x: F64, w: F64, qs: tuple[float, ...]) -> F64:
    """Quantiles of x under weights w (inverse of the weighted empirical CDF, midpoint rule)."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cdf = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return np.asarray(np.interp(qs, cdf, xs), dtype=np.float64)


def fit_conformal(
    model: TrainedModel, hidden_pred: F64, hidden_true: F64, weights: F64 | None = None
) -> None:
    """Residual quantiles (true - predicted hidden total) by bins of predicted total."""
    edges = np.unique(np.quantile(hidden_pred, np.linspace(0, 1, CONFORMAL_BINS + 1)))
    b = np.clip(np.searchsorted(edges, hidden_pred, side="right") - 1, 0, max(len(edges) - 2, 0))
    q = np.zeros((max(len(edges) - 1, 1), 2))
    for k in range(q.shape[0]):
        res = (hidden_true - hidden_pred)[b == k]
        if not len(res):
            q[k] = (0.0, 0.0)
        elif weights is None:
            q[k] = np.quantile(res, INTERVAL)
        else:
            q[k] = weighted_quantile(res, weights[b == k], INTERVAL)
    model.bin_edges, model.bin_q = edges, q


def estimate(model: TrainedModel, cases: Cases, rows: Rows, name: str = "4_lightgbm") -> Estimates:
    expected, hidden = predict_hourly(model, cases, rows)
    edges = model.bin_edges
    b = np.clip(np.searchsorted(edges, hidden, side="right") - 1, 0, max(len(edges) - 2, 0))
    avail = (cases.observed * ~cases.unavailable).sum(axis=1)
    lo = avail + np.maximum(hidden + model.bin_q[b, 0], 0.0)
    hi = avail + np.maximum(hidden + model.bin_q[b, 1], 0.0)
    est = apply_rules(cases, expected, lo, hi, name)
    est.expected = expected
    return est


def train_fixed(train_rows: Rows, y_train: F64, objective: str, n_trees: int) -> TrainedModel:
    """Refit with settings frozen on Tune (no hold-out left, so no early stopping)."""
    import lightgbm as lgb

    params = (
        BASE_PARAMS
        | {"objective": objective.split("_", maxsplit=1)[0]}
        | dict(OBJECTIVES)[objective]
    )
    t0 = time.perf_counter()
    booster = lgb.train(params, _dataset(train_rows, y_train), num_boost_round=n_trees)
    gain = booster.feature_importance(importance_type="gain")
    return TrainedModel(
        objective=objective,
        booster=booster,
        best_iteration=n_trees,
        holdout_wape={},
        train_seconds=time.perf_counter() - t0,
        train_rows=len(y_train),
        feature_gain=dict(zip(FEATURES, map(float, gain / max(gain.sum(), 1e-12)), strict=True)),
    )


def save(model: TrainedModel, path: Path) -> None:
    """Booster text file plus a JSON sidecar (objective, trees, conformal bins), atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_sibling(path)
    model.booster.save_model(str(tmp), num_iteration=model.best_iteration)
    tmp.replace(path)
    meta = {
        "objective": model.objective,
        "best_iteration": model.best_iteration,
        "bin_edges": model.bin_edges.tolist(),
        "bin_q": model.bin_q.tolist(),
        "features": list(FEATURES),
    }
    atomic_write_text(path.with_suffix(".json"), json.dumps(meta, indent=2) + "\n")


def load(path: Path) -> TrainedModel:
    import lightgbm as lgb

    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["features"] != list(FEATURES):
        raise ValueError(f"{path} was saved with different features")
    return TrainedModel(
        objective=meta["objective"],
        booster=lgb.Booster(model_file=str(path)),
        best_iteration=int(meta["best_iteration"]),
        holdout_wape={},
        train_seconds=0.0,
        train_rows=0,
        bin_edges=np.asarray(meta["bin_edges"], dtype=np.float64),
        bin_q=np.asarray(meta["bin_q"], dtype=np.float64),
    )
