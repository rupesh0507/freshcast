"""Method 4b training weights (ADR 0003): a discrete-time stockout hazard, weights, checks.

lambda_j = P(the day's first stockout starts at hour j | in stock in hours 0..j-1). j = 0 (hour 5)
covers "already out of stock at the first modelled hour". Features for hour j use as-of history
(days < d), the day's calendar and labels, and same-day sales up to hour j-1 ONLY.
Fit on Fit-train days; "possibly not on sale" (NOS) days are excluded everywhere.

Weight of a training target hour h in a case with first hidden hour f and last visible hour L:
    w = 1 / P(in stock in every hour f..max(h, L) | in stock in 0..f-1)
      = 1 / prod_{j=f}^{max(h, L)} (1 - lambda_j),
capped at the 99th percentile of the training-row weights. The weights only correct for what
the hazard can see; unseen causes of selling out (e.g. smaller orders on some days) remain.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.history import HistoryMeans
from freshcast.recovery.lgbm import BASE_PARAMS
from freshcast.recovery.windows import N_HOURS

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
    "log_expected_day",
    "expected_share_before",
    "pace",
    "sold_share",
    "past_out_by_hour",
    "prev_last_flag",
    "prev_out_by_hour",
)
CATEGORICAL = ("dow", "category", "discount")
PARAMS: dict[str, Any] = BASE_PARAMS | {
    "objective": "binary",
    "num_leaves": 31,
    "min_data_in_leaf": 500,
}
MAX_TRAIN_DAYS = 400_000  # sampled series-days for the hazard fit
VALID_SHARE = 0.1  # series held out inside Fit-train for early stopping
CAP_QUANTILE = 0.99
LAMBDA_MAX = 1 - 1e-6
COVARIATES = ("log_expected_day_smd", "category_tvd", "holiday_share_diff")


def _day_features(
    cube: Cube,
    hist: HistoryMeans,
    tau: I64,
    d: int,
    past_out: F64,
    past_n: F64,
) -> F32:
    """(S, H, F) features for every series and hour of day d. Uses sales of hours < j only."""
    n_s, n_h = cube.sales.shape[0], N_HOURS
    e_h = hist.hourly[d]
    e_day = e_h.sum(axis=1)
    cum_e = np.cumsum(e_h, axis=1) - e_h  # expected sales in hours < j
    s = cube.sales[:, d, :]
    cum_s = np.cumsum(s, axis=1) - s  # actual sales in hours < j
    has_e = np.isfinite(hist.expected_day[:, d]) & (e_day > 0)
    safe_e = np.where(has_e, e_day, 1.0)
    if d > 0:
        prev_ok = tau[:, d - 1] >= 0
        prev_last = np.where(prev_ok, cube.stockout[:, d - 1, -1].astype(float), np.nan)
        prev_by = np.where(
            prev_ok[:, None], (tau[:, d - 1, None] <= np.arange(n_h)).astype(float), np.nan
        )
    else:
        prev_last = np.full(n_s, np.nan)
        prev_by = np.full((n_s, n_h), np.nan)
    cols = {
        "hour": np.broadcast_to(np.arange(n_h), (n_s, n_h)),
        "day_type": np.full((n_s, n_h), cube.day_type[d]),
        "dow": np.full((n_s, n_h), date.weekday(cube.dates[d])),
        "category": np.broadcast_to(cube.category[:, None], (n_s, n_h)),
        "discount": np.broadcast_to(cube.discount[:, d, None], (n_s, n_h)),
        "activity": np.broadcast_to(cube.activity[:, d, None], (n_s, n_h)),
        "log_expected_day": np.broadcast_to(
            np.where(has_e, np.log(safe_e), np.nan)[:, None], (n_s, n_h)
        ),
        "expected_share_before": np.where(has_e[:, None], cum_e / safe_e[:, None], np.nan),
        "pace": (cum_s + 0.01) / (cum_e + 0.01),
        "sold_share": np.where(has_e[:, None], cum_s / safe_e[:, None], np.nan),
        "past_out_by_hour": np.where(
            past_n[:, None] > 0, past_out / np.maximum(past_n, 1)[:, None], np.nan
        ),
        "prev_last_flag": np.broadcast_to(prev_last[:, None], (n_s, n_h)),
        "prev_out_by_hour": prev_by,
    }
    X = np.empty((n_s, n_h, len(FEATURES)), dtype=np.float32)
    for k, name in enumerate(FEATURES):
        X[:, :, k] = cols[name]
    return X


def _days_with_features(cube: Cube, hist: HistoryMeans, tau: I64, wanted: set[int]) -> Any:
    """Yield (d, X) for wanted days, keeping the as-of 'past days sold out by hour j' counts."""
    n_s = cube.sales.shape[0]
    past_out = np.zeros((n_s, N_HOURS))
    past_n = np.zeros(n_s)
    hours = np.arange(N_HOURS)
    for d in range(max(wanted) + 1):
        if d in wanted:
            yield d, _day_features(cube, hist, tau, d, past_out, past_n)
        ok = tau[:, d] >= 0
        past_out += ok[:, None] & (tau[:, d, None] <= hours)
        past_n += ok


def eligible(cube: Cube, hist: HistoryMeans, tau: I64, d: int) -> npt.NDArray[np.bool_]:
    """Series usable on day d: not NOS and with as-of expected demand."""
    e = hist.expected_day[:, d]
    return np.asarray((tau[:, d] >= 0) & np.isfinite(e) & (e > 0))


@dataclass
class HazardModel:
    booster: Any
    best_iteration: int
    info: dict[str, Any] = field(default_factory=dict)

    def predict(self, X: F32) -> F64:
        p = self.booster.predict(X, num_iteration=self.best_iteration)
        return np.asarray(np.clip(p, 0.0, LAMBDA_MAX), dtype=np.float64)


def fit(cube: Cube, hist: HistoryMeans, tau: I64, days: list[int], seed: int) -> HazardModel:
    """Fit the hazard on at-risk hours of sampled (series, day) pairs from `days`."""
    import lightgbm as lgb

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    pairs = [(s, d) for d in days for s in np.nonzero(eligible(cube, hist, tau, d))[0]]
    n_pairs = len(pairs)
    pick = (
        np.sort(rng.choice(n_pairs, MAX_TRAIN_DAYS, replace=False))
        if n_pairs > MAX_TRAIN_DAYS
        else np.arange(n_pairs)
    )
    chosen: dict[int, list[int]] = {}
    for i in pick:
        s, d = pairs[i]
        chosen.setdefault(d, []).append(int(s))
    valid_series = np.asarray(rng.random(cube.sales.shape[0]) < VALID_SHARE, dtype=bool)
    xs, ys, vs = [], [], []
    hours = np.arange(N_HOURS)
    for d, X in _days_with_features(cube, hist, tau, set(chosen)):
        s = np.asarray(chosen[d], dtype=np.int64)
        t = tau[s, d]
        at_risk = hours[None, :] <= np.minimum(t, N_HOURS - 1)[:, None]
        si, hi = np.nonzero(at_risk)
        xs.append(X[s[si], hi])
        ys.append((t[si] == hi).astype(np.float64))
        vs.append(valid_series[s[si]])
    X_all, y_all, v_all = np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)
    cats = [FEATURES.index(c) for c in CATEGORICAL]
    dtrain = lgb.Dataset(
        X_all[~v_all], y_all[~v_all], feature_name=list(FEATURES), categorical_feature=cats
    )
    dvalid = lgb.Dataset(X_all[v_all], y_all[v_all], reference=dtrain)
    booster = lgb.train(
        PARAMS,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    gain = booster.feature_importance(importance_type="gain")
    return HazardModel(
        booster=booster,
        best_iteration=int(booster.best_iteration),
        info={
            "series_days_available": n_pairs,
            "series_days_used": len(pick),
            "at_risk_rows": len(y_all),
            "events": int(y_all.sum()),
            "valid_rows": int(v_all.sum()),
            "valid_logloss": float(booster.best_score["valid_0"]["binary_logloss"]),
            "trees": int(booster.best_iteration),
            "fit_seconds": time.perf_counter() - started,
            "feature_gain": dict(
                zip(FEATURES, map(float, gain / max(gain.sum(), 1e-12)), strict=True)
            ),
        },
    )


def cum_log_survival(
    model: HazardModel, cube: Cube, hist: HistoryMeans, tau: I64, days: list[int]
) -> F32:
    """(S, max(days)+1, H): cl[s, d, j] = sum_{i<=j} log(1 - lambda_i); NaN on other days."""
    n_s = cube.sales.shape[0]
    cl = np.full((n_s, max(days) + 1, N_HOURS), np.nan, dtype=np.float32)
    for d, X in _days_with_features(cube, hist, tau, set(days)):
        lam = model.predict(X.reshape(-1, len(FEATURES))).reshape(n_s, N_HOURS)
        cl[:, d, :] = np.cumsum(np.log1p(-lam), axis=1)
    return cl


def _last_visible(cases: Cases) -> I64:
    idx = np.arange(N_HOURS)[None, :]
    return np.asarray(np.where(~cases.unavailable, idx, -1).max(axis=1), dtype=np.int64)


def target_weights(cases: Cases, cl: F32) -> F64:
    """(N, H) raw weights 1 / P(in stock f..max(h, L)) at target (scored) hours; NaN elsewhere."""
    c = cl[cases.series, cases.day].astype(np.float64)  # (N, H)
    f = cases.unavailable.argmax(axis=1)
    last = _last_visible(cases)
    m = np.maximum(np.arange(N_HOURS)[None, :], last[:, None])
    cl_m = np.take_along_axis(c, m, axis=1)
    base = np.where(f > 0, c[np.arange(len(f)), np.maximum(f - 1, 0)], 0.0)
    w = np.exp(base[:, None] - cl_m)
    return np.where(cases.scored, w, np.nan)


def complete_case_weight(cases: Cases, w: F64) -> F64:
    """Weight of a case whose hidden hours are ALL targets (largest row weight); NaN otherwise.
    Equals 1 / P(in stock f..max(last hidden hour, L)) because survival falls with m."""
    complete = (cases.scored == cases.unavailable).all(axis=1)
    return np.where(complete, np.nanmax(np.where(cases.scored, w, -np.inf), axis=1), np.nan)


def cap_value(train_w: F64) -> float:
    vals = train_w[np.isfinite(train_w)]
    return float(np.quantile(vals, CAP_QUANTILE)) if vals.size else 1.0


def _ess(w: F64) -> float:
    return float(w.sum() ** 2 / (w**2).sum()) if w.size else 0.0


def ess_by_hour(w: F64, cap: float) -> list[dict[str, Any]]:
    out = []
    for h in range(N_HOURS):
        col = w[:, h]
        raw = col[np.isfinite(col)]
        capped = np.minimum(raw, cap)
        out.append(
            {
                "hour_index": h,
                "rows": int(raw.size),
                "ess": _ess(capped),
                "ess_share": _ess(capped) / raw.size if raw.size else None,
                "share_capped": float((raw > cap).mean()) if raw.size else None,
                "mean_weight": float(capped.mean()) if raw.size else None,
            }
        )
    return out


def _imbalance(
    sample: npt.NDArray[np.bool_], w: F64, loge: F64, cat: I64, hol: F64, cats: I64
) -> dict[str, float]:
    ws = w[sample]
    sd = float(loge.std()) or 1.0
    smd = (np.average(loge[sample], weights=ws) - loge.mean()) / sd
    pop = np.array([(cat == c).mean() for c in cats])
    smp = np.array([ws[cat[sample] == c].sum() for c in cats]) / ws.sum()
    return {
        "log_expected_day_smd": float(smd),
        "category_tvd": float(0.5 * np.abs(smp - pop).sum()),
        "holiday_share_diff": float(np.average(hol[sample], weights=ws) - hol.mean()),
    }


def checks(
    cube: Cube,
    hist: HistoryMeans,
    tau: I64,
    cl: F32,
    holdout_days: list[int],
    cap: float,
    train_w: F64,
    hold_w: F64,
) -> dict[str, Any]:
    """Pre-training checks on the Fit hold-out (out of sample) and the STOP decision."""
    si_l, di_l = [], []
    for d in holdout_days:
        s = np.nonzero(eligible(cube, hist, tau, d))[0]
        si_l.append(s)
        di_l.append(np.full(len(s), d))
    si, di = np.concatenate(si_l), np.concatenate(di_l)
    c = cl[si, di].astype(np.float64)  # (n, H)
    lam = 1 - np.exp(np.diff(np.concatenate([np.zeros((len(si), 1)), c], axis=1), axis=1))
    t = tau[si, di]
    hours = np.arange(N_HOURS)
    at_risk = hours[None, :] <= np.minimum(t, N_HOURS - 1)[:, None]
    event = t[:, None] == hours[None, :]

    by_hour = []
    for h in hours:
        r = at_risk[:, h]
        by_hour.append(
            {
                "hour_index": int(h),
                "at_risk": int(r.sum()),
                "predicted_rate": float(lam[r, h].mean()) if r.any() else None,
                "actual_rate": float(event[r, h].mean()) if r.any() else None,
                "predicted_still_in_stock": float(np.exp(c[:, h]).mean()),
                "actual_still_in_stock": float((t > h).mean()),
            }
        )
    p_r, e_r = lam[at_risk], event[at_risk]
    edges = np.quantile(p_r, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, p_r, side="right") - 1, 0, 9)
    by_decile = [
        {
            "decile": k + 1,
            "rows": int((b == k).sum()),
            "predicted_rate": float(p_r[b == k].mean()) if (b == k).any() else None,
            "actual_rate": float(e_r[b == k].mean()) if (b == k).any() else None,
        }
        for k in range(10)
    ]

    loge = np.log(hist.expected_day[si, di])
    cat = cube.category[si]
    hol = cube.day_type[di].astype(np.float64)
    cats = np.unique(cat)
    balance: list[dict[str, Any]] = []
    for h in hours:
        sample = t > h
        if not sample.any():
            continue
        w = np.minimum(np.exp(-c[:, h]), cap)
        balance.append(
            {
                "hour_index": int(h),
                "days_in_stock": int(sample.sum()),
                "days_all": len(t),
                "unweighted": _imbalance(sample, np.ones(len(t)), loge, cat, hol, cats),
                "weighted": _imbalance(sample, w, loge, cat, hol, cats),
            }
        )
    mean_abs = {
        kind: {cv: float(np.mean([abs(r[kind][cv]) for r in balance])) for cv in COVARIATES}
        for kind in ("unweighted", "weighted")
    }
    worse = [cv for cv in COVARIATES if mean_abs["weighted"][cv] > mean_abs["unweighted"][cv]]
    tw, hw = train_w[np.isfinite(train_w)], hold_w[np.isfinite(hold_w)]
    return {
        "holdout_series_days": len(t),
        "calibration_by_hour": by_hour,
        "calibration_by_decile": by_decile,
        "balance_by_hour": balance,
        "balance_mean_abs": mean_abs,
        "covariates_worse_after_weighting": worse,
        "passed": not worse,
        "cap": cap,
        "cap_quantile": CAP_QUANTILE,
        "train_rows": int(tw.size),
        "train_share_capped": float((tw > cap).mean()) if tw.size else None,
        "train_max_raw_weight": float(tw.max()) if tw.size else None,
        "train_weight_quantiles": (
            {str(q): float(np.quantile(tw, q)) for q in (0.5, 0.9, 0.99)} if tw.size else {}
        ),
        "hold_rows": int(hw.size),
        "hold_share_capped": float((hw > cap).mean()) if hw.size else None,
        "train_ess_by_hour": ess_by_hour(train_w, cap),
        "hold_ess_by_hour": ess_by_hour(hold_w, cap),
        "train_ess_total": _ess(np.minimum(tw, cap)),
        "hold_ess_total": _ess(np.minimum(hw, cap)),
    }
