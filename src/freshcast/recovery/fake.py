"""Fake stockouts on fully in-stock days, plus the Check C diagnostic on real stockout days.

Test A (depletion, main): stock is set BEFORE looking at the day's sales:
    stock = R x expected day demand (history up to d-1 only),
    R = exp(mu + sigma * z), z drawn from a stream seeded only by (seed, series_id): it cannot
    depend on the day's sales. Real sales are subtracted hour by hour; a stockout happens only
    if and when stock runs out. Days that never run out are counted, not tested.
    The run-out hour keeps its partial sale and LOOKS IN STOCK to the methods (they are never
    told it is partial). Only the hours after it are scored.
Test B (real patterns): the full hourly stockout pattern of a real stockout day (same
    category and day type, donor days from Fit) is copied onto a fully in-stock day.
Check C (diagnostic): on REAL stockout days, in-stock hours that end at least 3 hours before
    the first stockout are hidden and recovered. Simulated C applies the same hiding to Test A
    fake sell-out days, to measure how much selection alone moves Check C (ADR 0003).
all_days=True (method 4b training, ADR 0003): the same fake gaps on every non-NOS day, including
    days that later sold out. A case is kept only if every visible hour is really in stock, the
    hours shown as unavailable are exactly the fake gap (never real flags), and only hidden
    hours before the real first stockout are scored (targets).
Hour index i covers hour FIRST_HOUR + i.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr

from freshcast.recovery.cube import Cube
from freshcast.recovery.windows import N_HOURS

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
B = npt.NDArray[np.bool_]
SEED = 20261224
CHECK_C_GAP = 3  # hidden hours must end >= 3 hours before the first stockout


@dataclass
class Cases:
    """A batch of test cases. `observed` and `unavailable` are what the methods see."""

    name: str
    series: I64  # (N,) index into the cube
    day: I64  # (N,)
    true: F64  # (N, H) real sales
    observed: F64  # (N, H) sales shown to methods (0 where unavailable)
    unavailable: B  # (N, H) hours shown to methods as stocked out
    scored: B  # (N, H) hours whose hidden demand is scored
    pattern: list[str] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)

    @property
    def start_index(self) -> I64:
        return np.asarray(self.scored.argmax(axis=1), dtype=np.int64)


# ---------- shared helpers ----------


def draw_z(series_ids: I64, n_days: int, seed: int = SEED) -> F64:
    """Standard normal draws per (series, day), seeded only by (seed, series_id)."""
    return np.stack(
        [np.random.default_rng([seed, int(s)]).standard_normal(n_days) for s in series_ids]
    )


def depletion(true: F64, stock: F64) -> tuple[I64, F64]:
    """Run-out hour index per day (-1 = never) and the sales visible after depletion."""
    cum = np.cumsum(true, axis=1)
    hit = cum >= stock[:, None]
    runout = np.where(hit.any(axis=1), hit.argmax(axis=1), -1).astype(np.int64)
    observed = true.copy()
    rows = np.nonzero(runout >= 0)[0]
    for i in rows:
        k = runout[i]
        before = cum[i, k - 1] if k > 0 else 0.0
        observed[i, k] = stock[i] - before
        observed[i, k + 1 :] = 0.0
    return runout, observed


def fully_in_stock(cube: Cube, days: list[int]) -> tuple[I64, I64]:
    """(series, day) pairs with no flag in the modelled hours and no NOS label."""
    sub = cube.stockout[:, days, :].any(axis=2) | cube.nos[:, days]
    si, dj = np.nonzero(~sub)
    return si.astype(np.int64), np.asarray(days, dtype=np.int64)[dj]


def first_stockout(cube: Cube) -> I64:
    """(S, D) index of the first flagged modelled hour; N_HOURS if none. NOS days get -1."""
    st = cube.stockout
    tau = np.where(st.any(axis=2), st.argmax(axis=2), N_HOURS).astype(np.int64)
    return np.where(cube.nos, -1, tau)


def candidate_days(cube: Cube, days: list[int], all_days: bool) -> tuple[I64, I64]:
    """Fully in-stock (series, day) pairs, or every non-NOS pair when all_days."""
    if not all_days:
        return fully_in_stock(cube, days)
    si, dj = np.nonzero(~cube.nos[:, days])
    return si.astype(np.int64), np.asarray(days, dtype=np.int64)[dj]


def real_start_counts(cube: Cube, days: list[int]) -> F64:
    """Counts of first daytime stockout start index (1..H-1) on real days where hour index 0
    was in stock (comparable to a day that starts stocked). NOS days excluded."""
    st = cube.stockout[:, days, :]
    ok = ~st[:, :, 0] & st.any(axis=2) & ~cube.nos[:, days]
    first = st.argmax(axis=2)[ok]
    return np.bincount(first, minlength=N_HOURS)[1:].astype(np.float64)


def ks(p: F64, q: F64) -> float:
    """Kolmogorov-Smirnov distance between two discrete distributions on the same support."""
    cp, cq = np.cumsum(p / p.sum()), np.cumsum(q / q.sum())
    return float(np.max(np.abs(cp - cq)))


def expected_start_probs(log_ratio: F64, mu: float, sigma: float) -> tuple[F64, float]:
    """Exact expected start-index distribution (1..H-1) over days for lognormal R.
    log_ratio[i, k] = log(cumulative sales up to hour k / expected day demand).
    P(run-out at k) = P(c_{k-1} < R <= c_k); start = k + 1 (k = H-1 has no hidden hour)."""
    cdf = ndtr((log_ratio - mu) / sigma)  # P(R <= c_k)
    prev = np.concatenate([np.zeros((cdf.shape[0], 1)), cdf[:, :-1]], axis=1)
    p_run = cdf - prev  # (N, H)
    p_start = p_run[:, :-1].sum(axis=0)  # run-out at 0..H-2 -> start 1..H-1
    total = float(p_start.sum())
    return p_start / max(total, 1e-12), total / log_ratio.shape[0]


# ---------- Test A ----------


@dataclass(frozen=True)
class RFit:
    mu: float
    sigma: float
    ks_expected: float
    n_days: int


def fit_r(
    cube: Cube,
    expected_day: F64,
    fit_days: list[int],
    target_counts: F64,
    max_days: int = 150_000,
    seed: int = SEED,
) -> RFit:
    """Fit lognormal R on Fit days so fake start hours match real ones (minimise KS)."""
    si, di = fully_in_stock(cube, fit_days)
    e = expected_day[si, di]
    keep = np.isfinite(e) & (e > 0)
    si, di, e = si[keep], di[keep], e[keep]
    if len(si) > max_days:
        pick = np.sort(np.random.default_rng(seed).choice(len(si), max_days, replace=False))
        si, di, e = si[pick], di[pick], e[pick]
    cum = np.cumsum(cube.sales[si, di, :], axis=1)
    with np.errstate(divide="ignore"):
        log_ratio = np.log(cum / e[:, None])

    def score(mu: float, sigma: float) -> float:
        return ks(expected_start_probs(log_ratio, mu, sigma)[0], target_counts)

    best = (float("inf"), 0.0, 0.5)
    for mu in np.log(np.geomspace(0.2, 3.0, 25)):
        for sigma in np.linspace(0.05, 1.5, 25):
            s = score(float(mu), float(sigma))
            if s < best[0]:
                best = (s, float(mu), float(sigma))
    _, mu0, s0 = best
    for mu in np.linspace(mu0 - 0.12, mu0 + 0.12, 13):
        for sigma in np.linspace(max(0.02, s0 - 0.06), s0 + 0.06, 13):
            s = score(float(mu), float(sigma))
            if s < best[0]:
                best = (s, float(mu), float(sigma))
    return RFit(mu=best[1], sigma=best[2], ks_expected=best[0], n_days=len(si))


def stock_level(expected_day: F64, z: F64, fit: RFit) -> F64:
    """Stock = R x expected day demand; R depends only on z (seeded by series) and the fit."""
    return np.exp(fit.mu + fit.sigma * z) * expected_day


def build_test_a(
    cube: Cube, expected_day: F64, z: F64, fit: RFit, days: list[int], all_days: bool = False
) -> tuple[Cases, dict[str, Any]]:
    si, di = candidate_days(cube, days, all_days)
    e = expected_day[si, di]
    no_history = ~(np.isfinite(e) & (e > 0))
    counts = {"fully_in_stock_days": len(si), "no_expected_demand": int(no_history.sum())}
    si, di, e = si[~no_history], di[~no_history], e[~no_history]
    stock = stock_level(e, z[si, di], fit)
    true = cube.sales[si, di, :]
    runout, observed = depletion(true, stock)
    never = runout < 0
    last = runout == N_HOURS - 1
    counts |= {
        "candidate_days": len(si),
        "never_ran_out": int(never.sum()),
        "ran_out_in_last_hour": int(last.sum()),
    }
    case = ~never & ~last
    tau = first_stockout(cube)[si, di]
    if all_days:  # every visible hour (0..run-out) must really be in stock
        case &= tau > runout
        counts["real_stockout_before_fake_runout"] = int((~never & ~last & (tau <= runout)).sum())
    idx = np.arange(N_HOURS)[None, :]
    k = runout[case][:, None]
    hidden = idx > k
    scored = hidden & (idx < tau[case][:, None])  # never a really flagged hour
    keep = scored.any(axis=1)
    counts["test_cases"] = int(keep.sum())
    rows = np.nonzero(case)[0][keep]
    cases = Cases(
        name="A_depletion_all_days" if all_days else "A_depletion",
        series=si[rows],
        day=di[rows],
        true=true[rows],
        observed=observed[rows],
        unavailable=hidden[keep],  # the run-out hour itself is shown as in stock
        scored=scored[keep],
        counts=counts,
    )
    sold_out = ~never
    sellout = {
        "series": si,
        "day": di,
        "sold_out": sold_out,
        "actual_total": true.sum(axis=1),
        "expected_total": e,
    }
    return cases, sellout


# ---------- Test B ----------


def classify_pattern(mask: B) -> str:
    """Gap shape of one day's stockout pattern over the modelled hours."""
    padded = np.concatenate([[False], mask, [False]])
    starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
    ends = np.nonzero(~padded[1:] & padded[:-1])[0] - 1
    if len(starts) == 0:
        return "none"
    if len(starts) > 1:
        return "multiple_gaps"
    at_start, at_end = starts[0] == 0, ends[0] == len(mask) - 1
    if at_start and at_end:
        return "all_day"
    if at_start:
        return "morning"
    if at_end:
        return "evening"
    return "midday"


def build_test_b(
    cube: Cube, days: list[int], donor_days: list[int], seed: int = SEED, all_days: bool = False
) -> Cases:
    st = cube.stockout[:, donor_days, :]
    donor_ok = st.any(axis=2) & ~cube.nos[:, donor_days]
    ds, dd = np.nonzero(donor_ok)
    donor_day = np.asarray(donor_days)[dd]
    keys = cube.category[ds] * 2 + cube.day_type[donor_day]
    order = np.argsort(keys, kind="stable")
    keys_sorted = keys[order]

    si, di = candidate_days(cube, days, all_days)
    target_keys = cube.category[si] * 2 + cube.day_type[di]
    lo = np.searchsorted(keys_sorted, target_keys, side="left")
    hi = np.searchsorted(keys_sorted, target_keys, side="right")
    has = hi > lo
    rng = np.random.default_rng([seed, 2])
    u = rng.random(len(si))
    pick = order[np.minimum(lo + (u * (hi - lo)).astype(np.int64), len(order) - 1)]
    si, di, pick = si[has], di[has], pick[has]
    mask = cube.stockout[ds[pick], donor_day[pick], :]
    tau = first_stockout(cube)[si, di]
    idx = np.arange(N_HOURS)[None, :]
    last_visible = np.where(~mask, idx, -1).max(axis=1)
    scored = mask & (idx < tau[:, None])  # never a really flagged hour
    keep = (tau > last_visible) & scored.any(axis=1)  # every visible hour really in stock
    counts = {
        "candidate_days": len(has),
        "no_donor": int((~has).sum()),
        "visible_hour_really_flagged": int((tau <= last_visible).sum()),
        "test_cases": int(keep.sum()),
    }
    si, di, mask, scored = si[keep], di[keep], mask[keep], scored[keep]
    true = cube.sales[si, di, :]
    return Cases(
        name="B_real_pattern_all_days" if all_days else "B_real_pattern",
        series=si,
        day=di,
        true=true,
        observed=np.where(mask, 0.0, true),
        unavailable=mask,
        scored=scored,
        pattern=[classify_pattern(m) for m in mask],
        counts=counts,
    )


# ---------- Check C ----------


def build_check_c(cube: Cube, days: list[int]) -> Cases:
    st = cube.stockout[:, days, :]
    any_flag = st.any(axis=2) & ~cube.nos[:, days]
    first = st.argmax(axis=2)
    ok = any_flag & (first >= CHECK_C_GAP + 1)
    si, dj = np.nonzero(ok)
    di = np.asarray(days, dtype=np.int64)[dj]
    tau = first[si, dj]
    idx = np.arange(N_HOURS)[None, :]
    hidden = idx <= (tau - CHECK_C_GAP - 1)[:, None]  # hours ending >= 3 h before the stockout
    true = cube.sales[si, di, :]
    real_flags = cube.stockout[si, di, :]
    unavailable = hidden | real_flags
    return Cases(
        name="C_real_days",
        series=si.astype(np.int64),
        day=di,
        true=true,
        observed=np.where(hidden, 0.0, true),  # real flagged hours keep their real sales
        unavailable=unavailable,
        scored=hidden,
        counts={"real_stockout_days": int(any_flag.sum()), "test_cases": int(ok.sum())},
    )


def simulated_check_c(a: Cases) -> Cases:
    """Check C's hiding applied to Test A fake sell-out days: f = first hidden hour (the hour
    after the run-out hour); hide in-stock hours with index <= f - 4 (ending >= 3 h before the
    fake stockout); score only those. Cases need f >= 4, as in Check C."""
    f = a.unavailable.argmax(axis=1)
    ok = a.unavailable.any(axis=1) & (f >= CHECK_C_GAP + 1)
    rows = np.nonzero(ok)[0]
    idx = np.arange(N_HOURS)[None, :]
    hidden = idx <= (f[rows] - CHECK_C_GAP - 1)[:, None]
    return Cases(
        name=f"sim_C_{a.name}",
        series=a.series[rows],
        day=a.day[rows],
        true=a.true[rows],
        observed=np.where(hidden, 0.0, a.observed[rows]),
        unavailable=hidden | a.unavailable[rows],
        scored=hidden,
        counts={"fake_sellout_days": len(a.series), "test_cases": len(rows)},
    )


# ---------- Test A sensitivity ----------


def trailing_expected(cube: Cube, window: int = 28) -> F64:
    """Expected day demand = mean OBSERVED daily total over the previous `window` days (as-of)."""
    tot = cube.sales.sum(axis=2)
    n_s, n_d = tot.shape
    csum = np.concatenate([np.zeros((n_s, 1)), np.cumsum(tot, axis=1)], axis=1)
    out = np.full((n_s, n_d), np.nan)
    for d in range(1, n_d):
        lo = max(0, d - window)
        out[:, d] = (csum[:, d] - csum[:, lo]) / (d - lo)
    return out


def shift_for_runout_share(
    cube: Cube,
    expected_day: F64,
    fit_days: list[int],
    fit: RFit,
    target: float,
    max_days: int = 150_000,
    seed: int = SEED,
) -> RFit:
    """Same sigma, new median, so the expected share of Fit candidate days that run out
    (P(R <= cumulative day sales / expected)) equals `target`. Bisection on mu, Fit only."""
    si, di = fully_in_stock(cube, fit_days)
    e = expected_day[si, di]
    keep = np.isfinite(e) & (e > 0)
    si, di, e = si[keep], di[keep], e[keep]
    if len(si) > max_days:
        pick = np.sort(np.random.default_rng(seed).choice(len(si), max_days, replace=False))
        si, di, e = si[pick], di[pick], e[pick]
    with np.errstate(divide="ignore"):
        log_total = np.log(cube.sales[si, di, :].sum(axis=1) / e)

    def share(mu: float) -> float:
        return float(ndtr((log_total - mu) / fit.sigma).mean())

    lo, hi = -6.0, 6.0  # share decreases as mu increases
    for _ in range(80):
        mid = (lo + hi) / 2
        if share(mid) > target:
            lo = mid
        else:
            hi = mid
    mu = (lo + hi) / 2
    return RFit(mu=mu, sigma=fit.sigma, ks_expected=float("nan"), n_days=len(si))
