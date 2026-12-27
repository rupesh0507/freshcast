"""Module 4 M4.2 (ADR 0004): rolling folds, the in-stock-hour scorer, baselines on all three
targets, and the scoring-bias test. TRAIN only; eval is never read.

Folds: origins 28 May (tuning, shown but kept out of the pooled selection result), 4, 11 and
18 June (comparison). Horizons 1-7. A scored row is a non-NOS series-day in the 7 days after the
origin with at least one in-stock hour. Truth = observed sales in its in-stock hours. Every
forecast (daily demand) is multiplied by the same in-stock share: the hourly profile known at the
origin (method 3's visible-share profile from days up to the origin day, k = 100, by day type)
summed over the day's in-stock hours; exactly 1 on fully in-stock days. Future stock flags are
used for scoring only.
Metrics per group (overall, fully in-stock, partial): WAPE and bias of the median, pinball loss
= sum of quantile losses over 10/50/90 / (3 x sum of truth), and 80% coverage. 95% CIs resample
stores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.analysis.bootstrap import cluster_bootstrap, cluster_ratio, difference_of_ratios
from freshcast.forecast.panel import Panel
from freshcast.recovery.cube import Cube
from freshcast.recovery.final import M3_FROZEN
from freshcast.recovery.state import HistoryState

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
B = npt.NDArray[np.bool_]

ORIGINS: dict[date, str] = {
    date(2024, 5, 28): "tune",
    date(2024, 6, 4): "compare",
    date(2024, 6, 11): "compare",
    date(2024, 6, 18): "compare",
}
HORIZON = 7
QUANTILES = (0.1, 0.5, 0.9)
ARMS = ("a", "b", "c")
BASELINES = ("snaive", "ma7", "ma28")
RESID_WINDOW = 28
GROUPS = ("overall", "fully_in_stock", "partial")


@dataclass
class Fold:
    origin: int
    origin_date: date
    role: str
    series: I64  # scored rows
    day: I64
    truth: F64  # in-stock sales on the scored day
    share: F64  # expected in-stock share, profile known at the origin
    fully: B
    b_rule: npt.NDArray[np.int8]
    store: I64
    meta: dict[str, int] = field(default_factory=dict)


def origin_profiles(cube: Cube, origins: list[int]) -> dict[int, F64]:
    """(2, S, H) visible-share profile by day type, from days up to and including each origin."""
    state = HistoryState(cube)
    k = float(M3_FROZEN["k"])
    out: dict[int, F64] = {}
    for d in range(max(origins) + 1):
        state.advance(d)
        if d in origins:
            out[d] = np.stack([state.profile_for_type(t, k) for t in (0, 1)])
    return out


def make_fold(cube: Cube, panel: Panel, origin: int, profile: F64, role: str) -> Fold:
    _, n_d, n_h = cube.sales.shape
    days = [f for f in range(origin + 1, origin + 1 + HORIZON) if f < n_d]
    s_l, d_l, y_l, sh_l, fu_l = [], [], [], [], []
    for f in days:
        instock = ~cube.stockout[:, f, :]
        n_in = instock.sum(axis=1)
        ok = ~cube.nos[:, f] & (n_in > 0)
        s = np.nonzero(ok)[0]
        full = n_in[s] == n_h
        share = (profile[int(cube.day_type[f])][s] * instock[s]).sum(axis=1)
        s_l.append(s)
        d_l.append(np.full(len(s), f))
        y_l.append((cube.sales[s, f, :] * instock[s]).sum(axis=1))
        sh_l.append(np.where(full, 1.0, share))
        fu_l.append(full)
    series, day = np.concatenate(s_l), np.concatenate(d_l)
    return Fold(
        origin=origin,
        origin_date=cube.dates[origin],
        role=role,
        series=series,
        day=day,
        truth=np.concatenate(y_l),
        share=np.concatenate(sh_l),
        fully=np.concatenate(fu_l),
        b_rule=panel.b_rule[series, day],
        store=cube.store[series],
        meta={"days": len(days), "rows": len(series)},
    )


# ---------- baselines (daily demand, as of the origin) ----------


def _nanmean(x: F64) -> F64:
    cnt = np.isfinite(x).sum(axis=1)
    tot = np.nansum(x, axis=1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _rolling_point(t: F64, d: int, kind: str) -> F64:
    """Point forecast made at the end of day d - 1 for day d (used for residuals) or, with
    d = origin + 1 and kind != snaive, the origin's level."""
    if kind == "ma7":
        return _nanmean(t[:, max(0, d - 7) : d])
    if kind == "ma28":
        return _nanmean(t[:, max(0, d - 28) : d])
    return t[:, d - 7] if d >= 7 else np.full(t.shape[0], np.nan)


def baseline(target: F64, origin: int, kind: str) -> tuple[F64, F64, F64]:
    """(S, HORIZON) point, and (S,) lower/upper residual quantiles; uses days <= origin only."""
    t = target[:, : origin + 1]
    n_s = t.shape[0]
    ma7 = _nanmean(t[:, max(0, origin - 6) :])
    point = np.empty((n_s, HORIZON))
    for h in range(1, HORIZON + 1):
        if kind == "snaive":
            same = t[:, origin + h - 7]
            point[:, h - 1] = np.where(np.isfinite(same), same, ma7)
        else:
            point[:, h - 1] = _rolling_point(t, origin + 1, kind)
    resid = np.stack(
        [
            t[:, d] - _rolling_point(t, d, kind)
            for d in range(max(1, origin - RESID_WINDOW + 1), origin + 1)
        ],
        axis=1,
    )
    with np.errstate(all="ignore"):
        lo = np.nanquantile(resid, QUANTILES[0], axis=1)
        hi = np.nanquantile(resid, QUANTILES[2], axis=1)
    point = np.nan_to_num(point, nan=0.0)
    return point, np.nan_to_num(lo), np.nan_to_num(hi)


def forecast_rows(fold: Fold, target: F64, kind: str) -> F64:
    """(3, N) daily-demand quantiles for the fold's scored rows (q10 <= q50 <= q90, >= 0)."""
    point, lo, hi = baseline(target, fold.origin, kind)
    p = point[fold.series, fold.day - fold.origin - 1]
    q10 = np.minimum(np.maximum(p + lo[fold.series], 0.0), p)
    q90 = np.maximum(p + hi[fold.series], p)
    return np.stack([q10, p, q90])


# ---------- scoring ----------


def row_scores(truth: F64, q: F64, share: F64, mean: F64 | None = None) -> dict[str, F64]:
    """Per-row sums. q is (3, N) daily-demand quantiles and `mean` the (N,) mean forecast, both
    multiplied by the in-stock share. WAPE uses P50; bias uses the MEAN forecast (ADR 0004);
    bias_p50 is kept for comparison. Without `mean`, the mean is P50 (the baselines' point)."""
    qs = q * share[None, :]
    m = (q[1] if mean is None else mean) * share
    pin = np.zeros(len(truth))
    for k, tau in enumerate(QUANTILES):
        u = truth - qs[k]
        pin += np.maximum(tau * u, (tau - 1) * u)
    return {
        "abs": np.abs(qs[1] - truth),
        "err": m - truth,
        "err_p50": qs[1] - truth,
        "pin": pin,
        "cov": ((qs[0] <= truth + 1e-12) & (truth <= qs[2] + 1e-12)).astype(float),
        "y": truth,
        "y3": 3 * truth,
        "one": np.ones(len(truth)),
    }


def _store_sums(store: I64, sc: dict[str, F64], uniq: I64) -> dict[str, F64]:
    idx = np.searchsorted(uniq, store)
    return {
        k: np.bincount(idx, weights=v, minlength=len(uniq)).astype(np.float64)
        for k, v in sc.items()
    }


def summarise(store: I64, sc: dict[str, F64], mask: B, with_ci: bool = True) -> dict[str, Any]:
    if not mask.any():
        return {"rows": 0}
    sub = {k: v[mask] for k, v in sc.items()}
    uniq = np.unique(store[mask])
    s = _store_sums(store[mask], sub, uniq)
    pairs = {
        "pinball": ("pin", "y3"),
        "wape": ("abs", "y"),
        "bias": ("err", "y"),
        "bias_p50": ("err_p50", "y"),
        "coverage80": ("cov", "one"),
    }
    out: dict[str, Any] = {"rows": int(mask.sum()), "truth_total": float(sub["y"].sum())}
    for name, (num, den) in pairs.items():
        if with_ci and len(uniq) >= 2:
            out[name] = cluster_ratio(s[num], s[den], "store").as_dict()
        else:
            d = s[den].sum()
            out[name] = {"value": float(s[num].sum() / d) if d else None}
    return out


def group_masks(fully: B) -> dict[str, B]:
    return {"overall": np.ones(len(fully), dtype=bool), "fully_in_stock": fully, "partial": ~fully}


def paired_pinball_diff(store: I64, a: dict[str, F64], b: dict[str, F64]) -> dict[str, Any]:
    """Pinball(a) - pinball(b) on the same rows, resampling stores."""
    uniq = np.unique(store)
    sa = _store_sums(store, {"pin": a["pin"], "y3": a["y3"]}, uniq)
    sb = _store_sums(store, {"pin": b["pin"]}, uniq)
    arrays = {"pa": sa["pin"], "pb": sb["pin"], "y3": sa["y3"]}
    return cluster_bootstrap(
        arrays, difference_of_ratios("pa", "y3", "pb", "y3"), "store"
    ).as_dict()


# ---------- scoring-bias test (ADR 0004 section 4) ----------


def donor_masks(cube: Cube, fold: Fold, rows: I64, seed: int) -> B:
    """Real stockout patterns (same category and day type, donor days <= origin, non-NOS) for
    the given fully in-stock scored rows. Returns (len(rows), H) in-stock masks."""
    days = np.arange(fold.origin + 1)
    st = cube.stockout[:, days, :]
    ok = st.any(axis=2) & ~cube.nos[:, days] & ~st.all(axis=2)
    ds, dd = np.nonzero(ok)
    keys = cube.category[ds] * 2 + cube.day_type[days[dd]]
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    s, f = fold.series[rows], fold.day[rows]
    tk = cube.category[s] * 2 + cube.day_type[f]
    lo, hi = np.searchsorted(ks, tk, "left"), np.searchsorted(ks, tk, "right")
    u = np.random.default_rng([seed, fold.origin]).random(len(rows))
    pick = order[np.minimum(lo + (u * (hi - lo)).astype(np.int64), len(order) - 1)]
    mask = ~cube.stockout[ds[pick], days[dd[pick]], :]
    mask[hi <= lo] = True  # no donor: stays fully in stock (counted)
    return mask


def bias_test(
    cube: Cube, folds: list[Fold], profiles: dict[int, F64], targets: dict[str, F64], kind: str
) -> dict[str, Any]:
    """Shift = pinball on masked in-stock hours - pinball on the full-day truth, per arm, on
    fully in-stock days with a real pattern copied on. Claim 'remaining bias favours arm a'
    holds vs X if shift_a - shift_X has a 95% CI below 0 (stores resampled)."""
    per: dict[str, list[F64]] = {f"{w}_{a}": [] for a in ARMS for w in ("pm", "pf")}
    ym, yf, store = [], [], []
    for fold in folds:
        rows = np.nonzero(fold.fully)[0]
        mask = donor_masks(cube, fold, rows, seed=20261227)
        partial = ~mask.all(axis=1)
        rows, mask = rows[partial], mask[partial]
        s, f = fold.series[rows], fold.day[rows]
        prof = profiles[fold.origin][cube.day_type[f].astype(int), s]
        share_m = (prof * mask).sum(axis=1)
        y_m = (cube.sales[s, f, :] * mask).sum(axis=1)
        y_f = fold.truth[rows]
        for a in ARMS:
            q = forecast_rows(fold, targets[a], kind)[:, rows]
            per[f"pm_{a}"].append(row_scores(y_m, q, share_m)["pin"])
            per[f"pf_{a}"].append(row_scores(y_f, q, np.ones(len(rows)))["pin"])
        ym.append(3 * y_m)
        yf.append(3 * y_f)
        store.append(cube.store[s])
    st = np.concatenate(store)
    uniq = np.unique(st)
    sums = _store_sums(
        st,
        {k: np.concatenate(v) for k, v in per.items()}
        | {"ym": np.concatenate(ym), "yf": np.concatenate(yf)},
        uniq,
    )

    def shift(arm: str) -> Any:
        return lambda x: float(
            x[f"pm_{arm}"].sum() / x["ym"].sum() - x[f"pf_{arm}"].sum() / x["yf"].sum()
        )

    def diff(a1: str, a2: str) -> Any:
        s1, s2 = shift(a1), shift(a2)
        return lambda x: s1(x) - s2(x)

    out: dict[str, Any] = {
        "baseline": kind,
        "rows": len(st),
        "shift": {a: cluster_bootstrap(sums, shift(a), "store").as_dict() for a in ARMS},
    }
    for other in ("b", "c"):
        est = cluster_bootstrap(sums, diff("a", other), "store")
        out[f"a_minus_{other}"] = est.as_dict() | {"claim_holds": bool(est.hi < 0)}
    return out
