"""`freshcast evaluate-recovery`: fake-stockout tests and scoring (TRAIN split only)."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np

from freshcast.analysis.bootstrap import cluster_bootstrap, ratio_of_ratios
from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.logconfig import get_logger
from freshcast.marts.build import peak_rss
from freshcast.recovery import fake, methods, metrics
from freshcast.recovery.cube import DISCOUNT_CODES, Cube, load_cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.history import history_means
from freshcast.recovery.windows import FIRST_HOUR, MIN_HISTORY_DAYS, N_HOURS, window_days
from freshcast.validation.runner import code_version

log = get_logger(__name__)
TIER_MIN_OBS = 10
AVAILABLE_METHODS = ("1", "2")


def sample_series(db: AnalysisDB, n: int | None, seed: int = fake.SEED) -> list[int] | None:
    if n is None:
        return None
    ids = sorted(int(r["series_id"]) for r in db.rows("rec_series", all=1, ids=[-1]))
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def _groups(cube: Cube, cases: Cases, fit_days: list[int]) -> dict[str, list[Any]]:
    obs = cube.visible[:, fit_days, :].sum(axis=1)  # (S, H) in-stock observations on Fit
    good = (obs >= TIER_MIN_OBS).sum(axis=1)
    tier = np.where(
        good == N_HOURS, "sufficient", np.where(good * 2 >= N_HOURS, "partial", "insufficient")
    )
    zero_seg = (cube.discount[:, fit_days] == DISCOUNT_CODES["zero"]).any(axis=1)
    s = cases.series
    return {
        "start_hour": (FIRST_HOUR + cases.start_index).tolist(),
        "category": cube.category[s].tolist(),
        "demand_type": [cube.demand_type[i] for i in s],
        "data_tier": tier[s].tolist(),
        "discount_zero_segment": np.where(zero_seg[s], "yes", "no").tolist(),
    }


def _score_test(
    cube: Cube,
    hist: Any,
    cases: Cases,
    fit_days: list[int],
    wanted: tuple[str, ...],
    pattern: bool = False,
) -> dict[str, Any]:
    ests = {}
    if "1" in wanted:
        ests["1"] = methods.method_1(cases)
    if "2" in wanted:
        ests["2"] = methods.method_2(cube, hist, cases)
    groups = _groups(cube, cases, fit_days)
    if pattern:
        groups["pattern"] = cases.pattern
    out: dict[str, Any] = {"counts": cases.counts, "methods": {}}
    scores = {}
    for m, est in ests.items():
        sc = metrics.case_scores(cases, est)
        scores[m] = sc
        out["methods"][m] = {
            "name": est.method,
            "overall": metrics.summarise(cube, cases, sc),
            "info": est.info,
            "by": {g: metrics.breakdown(cube, cases, sc, lab) for g, lab in groups.items()},
        }
    if "1" in scores and "2" in scores:
        out["wape_2_minus_1"] = metrics.paired_wape_difference(
            cube, cases, scores["2"], scores["1"]
        )
    t_total = float((cases.true * cases.scored).sum())
    out["missed_in_runout_hour"] = {
        "total": float(cases.missed_in_runout.sum()),
        "share_of_scored_hidden_demand": float(cases.missed_in_runout.sum() / t_total)
        if t_total
        else None,
    }
    return out


def _sellout(cube: Cube, s: dict[str, Any]) -> dict[str, Any]:
    store = cube.store[s["series"]]
    uniq, inv = np.unique(store, return_inverse=True)
    sold = s["sold_out"]

    def sums(mask: Any, v: Any) -> Any:
        return np.bincount(inv[mask], weights=v[mask], minlength=len(uniq))

    arrays = {
        "act_sold": sums(sold, s["actual_total"]),
        "exp_sold": sums(sold, s["expected_total"]),
        "act_not": sums(~sold, s["actual_total"]),
        "exp_not": sums(~sold, s["expected_total"]),
    }
    ratio = cluster_bootstrap(
        arrays, ratio_of_ratios("act_sold", "exp_sold", "act_not", "exp_not"), "store"
    )
    return {
        "days_sold_out": int(sold.sum()),
        "days_not_sold_out": int((~sold).sum()),
        "mean_actual_sold_out": float(s["actual_total"][sold].mean()) if sold.any() else None,
        "mean_actual_not_sold_out": float(s["actual_total"][~sold].mean())
        if (~sold).any()
        else None,
        "actual_over_expected_sold_out": float(arrays["act_sold"].sum() / arrays["exp_sold"].sum()),
        "actual_over_expected_not_sold_out": float(
            arrays["act_not"].sum() / arrays["exp_not"].sum()
        ),
        "ratio_sold_out_vs_not": ratio.as_dict(),
    }


def run_evaluation(
    settings: Settings,
    window: str = "tune",
    wanted: tuple[str, ...] = AVAILABLE_METHODS,
    series_sample: int | None = None,
    final: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    if final or window == "test":
        raise fake_test_refusal()
    unknown = [m for m in wanted if m not in AVAILABLE_METHODS]
    if unknown:
        raise ValueError(f"methods {unknown} are not built yet; available: {AVAILABLE_METHODS}")
    started = time.perf_counter()
    with peak_rss() as get_peak:
        db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
        try:
            series = sample_series(db, series_sample)
            cube = load_cube(db, series)
        finally:
            db.close()
        t_load = time.perf_counter() - started
        dates = cube.dates
        fit_days = window_days("fit", dates)
        target = window_days(window, dates)
        hist = history_means(cube, keep_days=set(target))
        calib_days = [d for d in fit_days if d >= MIN_HISTORY_DAYS]
        real_fit = fake.real_start_counts(cube, fit_days)
        rfit = fake.fit_r(cube, hist.expected_day, calib_days, real_fit)
        z = fake.draw_z(cube.series_ids, len(dates))
        test_a, sell = fake.build_test_a(cube, hist.expected_day, z, rfit, target)
        test_b = fake.build_test_b(cube, target, fit_days)
        check_c = fake.build_check_c(cube, target)
        fake_counts = np.bincount(test_a.start_index, minlength=N_HOURS)[1:].astype(float)
        real_target = fake.real_start_counts(cube, target)
        result_a = _score_test(cube, hist, test_a, fit_days, wanted)
        result_b = _score_test(cube, hist, test_b, fit_days, wanted, pattern=True)
        result_c = _score_test(cube, hist, check_c, fit_days, tuple(m for m in wanted if m == "2"))
        sellout = _sellout(cube, sell)
        peak = get_peak()
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "stage": "CHECKPOINT: methods 1-2 only, Tune window only",
        "window": window,
        "n_series": len(cube.series_ids),
        "series_sample": series_sample,
        "calibration": {
            "r_mu": rfit.mu,
            "r_sigma": rfit.sigma,
            "r_median": float(np.exp(rfit.mu)),
            "ks_expected_on_fit": rfit.ks_expected,
            "calibration_days": rfit.n_days,
            "real_fit_start_counts": real_fit.tolist(),
            "fake_window_start_counts": fake_counts.tolist(),
            "real_window_start_counts": real_target.tolist(),
            "ks_fake_window_vs_real_fit": fake.ks(fake_counts, real_fit),
            "ks_fake_window_vs_real_window": fake.ks(fake_counts, real_target),
            "start_hours": [FIRST_HOUR + i for i in range(1, N_HOURS)],
        },
        "test_a": result_a,
        "test_b": result_b,
        "check_c": result_c,
        "sellout_vs_not": sellout,
        "runtime_seconds": {
            "load": round(t_load, 1),
            "total": round(time.perf_counter() - started, 1),
        },
        "peak_rss_mb": round(peak),
    }


def fake_test_refusal() -> Exception:
    from freshcast.recovery.windows import TestWindowError

    return TestWindowError(
        "Test window and --final are not available at this checkpoint (methods 3-4 not built)."
    )
