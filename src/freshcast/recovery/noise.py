"""Count-assumption diagnostics: noise floor, variance check, sales step by category.

NOISE FLOOR (an ESTIMATE that depends on the count assumption): if one notional item = c sales
units and demand is Poisson around a perfectly known rate, a perfect method that predicts the
rate still makes an error. Using each case's true hidden demand T as the rate:
    floor WAPE = sum E|c*N - T| / sum T,  N ~ Poisson(T / c).
Real demand is likely over-dispersed, so the true floor is probably higher.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.recovery.cube import Cube

F64 = npt.NDArray[np.float64]
C_VALUES = (0.05, 0.1, 0.2)
SEED = 20261224


def noise_floor(
    t: F64, c_values: tuple[float, ...] = C_VALUES, draws: int = 50
) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    out = {}
    total = float(t.sum())
    for c in c_values:
        err = 0.0
        for _ in range(draws):
            err += float(np.abs(c * rng.poisson(t / c) - t).sum())
        out[str(c)] = err / draws / total if total else float("nan")
    return out


def variance_check(cube: Cube, days: list[int], min_days: int = 10) -> dict[str, Any]:
    """Fit Var = c * mean + mean^2 / alpha across series, on fully in-stock days' totals."""
    full = ~cube.stockout[:, days, :].any(axis=2) & ~cube.nos[:, days]
    tot = cube.sales[:, days, :].sum(axis=2)
    n = full.sum(axis=1)
    ok = n >= min_days
    x = np.where(full, tot, np.nan)[ok]
    mu = np.nanmean(x, axis=1)
    var = np.nanvar(x, axis=1, ddof=1)
    edges = np.unique(np.quantile(mu, np.linspace(0, 1, 21)))
    b = np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, len(edges) - 2)
    groups = [k for k in range(len(edges) - 1) if (b == k).sum() > 0]
    bm = np.array([mu[b == k].mean() for k in groups])
    bv = np.array([var[b == k].mean() for k in groups])
    fin = np.isfinite(bm) & np.isfinite(bv)
    bm, bv = bm[fin], bv[fin]
    if len(bm) < 3:
        return {
            "series_used": int(ok.sum()),
            "c_hat": None,
            "alpha_hat": None,
            "r2_on_bins": None,
            "bins": [],
        }
    design = np.stack([bm, bm**2], axis=1)
    coef, *_ = np.linalg.lstsq(design, bv, rcond=None)
    fitted = design @ coef
    ss_res = float(((bv - fitted) ** 2).sum())
    ss_tot = float(((bv - bv.mean()) ** 2).sum())
    return {
        "series_used": int(ok.sum()),
        "c_hat": float(coef[0]),
        "alpha_hat": float(1 / coef[1]) if coef[1] > 0 else None,
        "r2_on_bins": 1 - ss_res / ss_tot if ss_tot else None,
        "bins": [{"mean": float(m), "variance": float(v)} for m, v in zip(bm, bv, strict=True)],
    }


def sales_step_by_category(cube: Cube, days: list[int]) -> dict[str, Any]:
    """Share of daily totals that are multiples of 0.1, and the smallest positive hourly sale,
    per first-level category (a hint about the normalisation step, not a fact)."""
    tot = cube.sales[:, days, :].sum(axis=2)
    mult = np.abs(tot * 10 - np.round(tot * 10)) < 1e-6
    hourly = cube.sales[:, days, :]
    out: dict[str, dict[str, Any]] = {}
    for cat in np.unique(cube.category):
        sel = cube.category == cat
        pos = hourly[sel][hourly[sel] > 0]
        out[str(int(cat))] = {
            "series": int(sel.sum()),
            "share_daily_multiple_of_0_1": float(mult[sel].mean()),
            "min_positive_hourly": float(pos.min()) if pos.size else None,
        }
    shares = [float(v["share_daily_multiple_of_0_1"] or 0.0) for v in out.values()]
    return {"by_category": out, "min_share": float(min(shares)), "max_share": float(max(shares))}
