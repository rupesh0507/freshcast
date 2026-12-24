"""`freshcast evaluate-recovery`: fake-stockout tests and scoring (TRAIN split only, Tune window).

Settings for methods 3 and 4 are tuned on the Fit HOLD-OUT (last 14 Fit days) only; nothing is
learned from Test A, B or C results. The Test window is refused.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from freshcast.analysis.bootstrap import cluster_bootstrap, cluster_ratio, ratio_of_ratios
from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.logconfig import get_logger
from freshcast.marts.build import peak_rss
from freshcast.recovery import engine, fake, lgbm, method3, methods, metrics, noise, select
from freshcast.recovery.cube import DISCOUNT_CODES, Cube, load_cube
from freshcast.recovery.fake import Cases
from freshcast.recovery.history import history_means
from freshcast.recovery.windows import (
    FIRST_HOUR,
    MIN_HISTORY_DAYS,
    N_HOURS,
    TestWindowError,
    window_days,
)
from freshcast.validation.runner import code_version

log = get_logger(__name__)
F64 = npt.NDArray[np.float64]

TIER_MIN_OBS = 10
HOLDOUT_DAYS = 14
K_GRID = (100.0, 300.0, 1000.0, 3000.0)
KAPPA_GRID = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
C_GRID = (0.05, 0.1, 0.2, 0.3)
M4_K = 300.0
TRAIN_ROW_CAP = 4_500_000
METHOD_NAMES = {
    "1": "1 no recovery",
    "2": "2 cell average",
    "3": "3 profile x day factor",
    "3f": "3 (full-days history, comparison)",
    "4": "4 LightGBM",
}
AVAILABLE_METHODS = ("1", "2", "3", "4")


def sample_series(db: AnalysisDB, n: int | None, seed: int = fake.SEED) -> list[int] | None:
    if n is None:
        return None
    ids = sorted(int(r["series_id"]) for r in db.rows("rec_series", all=1, ids=[-1]))
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def _groups(cube: Cube, cases: Cases, fit_days: list[int]) -> dict[str, list[Any]]:
    obs = cube.visible[:, fit_days, :].sum(axis=1)
    good = (obs >= TIER_MIN_OBS).sum(axis=1)
    tier = np.where(
        good == N_HOURS, "sufficient", np.where(good * 2 >= N_HOURS, "partial", "insufficient")
    )
    zero_seg = (cube.discount[:, fit_days] == DISCOUNT_CODES["zero"]).any(axis=1)
    s = cases.series
    out: dict[str, list[Any]] = {
        "start_hour": (FIRST_HOUR + cases.start_index).tolist(),
        "category": cube.category[s].tolist(),
        "demand_type": [cube.demand_type[i] for i in s],
        "data_tier": tier[s].tolist(),
        "discount_zero_segment": np.where(zero_seg[s], "yes", "no").tolist(),
    }
    if cases.pattern:
        out["pattern"] = cases.pattern
        out["visibility"] = ["all_day" if p == "all_day" else "has_visible" for p in cases.pattern]
    return out


def _wape(cases: Cases, hidden_est: F64) -> float:
    t = (cases.true * cases.scored).sum(axis=1)
    return float(np.abs(hidden_est - t).sum() / t.sum()) if t.sum() else float("nan")


def _hidden(cases: Cases, est: methods.Estimates) -> F64:
    return np.asarray((est.hourly * cases.scored).sum(axis=1))


def _coverage(cases: Cases, est: methods.Estimates) -> float:
    return float(metrics.case_scores(cases, est)["covered"].mean())


def tune_method3(
    hold: dict[str, Cases], pre: dict[str, dict[str, dict[float, method3.Pre3]]], version: str
) -> dict[str, Any]:
    """Grid on the Fit hold-out: (k, kappa) by mean WAPE over hold-out A and B; then c by mean
    coverage closest to 80%."""
    grid = []
    for k in K_GRID:
        for kappa in KAPPA_GRID:
            w = [
                _wape(cs, _hidden(cs, method3.estimate(cs, pre[n][version][k], kappa, 0.1)))
                for n, cs in hold.items()
            ]
            grid.append(
                {
                    "k": k,
                    "kappa": kappa,
                    "wape_A": w[0],
                    "wape_B": w[1],
                    "mean_wape": float(np.mean(w)),
                }
            )
    best = min(grid, key=lambda g: g["mean_wape"])
    cov = []
    for c in C_GRID:
        cv = [
            _coverage(cs, method3.estimate(cs, pre[n][version][best["k"]], best["kappa"], c))
            for n, cs in hold.items()
        ]
        cov.append({"c": c, "coverage_A": cv[0], "coverage_B": cv[1], "mean": float(np.mean(cv))})
    best_c = min(cov, key=lambda x: abs(x["mean"] - 0.80))
    return {
        "version": version,
        "k": best["k"],
        "kappa": best["kappa"],
        "c": best_c["c"],
        "alpha": best["kappa"] / best_c["c"],
        "grid": grid,
        "coverage_grid": cov,
    }


def _score(
    cube: Cube,
    cases: Cases,
    ests: dict[str, methods.Estimates],
    fit_days: list[int],
    with_groups: bool = True,
) -> dict[str, Any]:
    groups = _groups(cube, cases, fit_days) if with_groups else {}
    scores = {m: metrics.case_scores(cases, e) for m, e in ests.items()}
    out: dict[str, Any] = {"counts": cases.counts, "methods": {}, "pairs": {}}
    for m, e in ests.items():
        out["methods"][m] = {
            "name": METHOD_NAMES.get(m, m),
            "overall": metrics.summarise(cube, cases, scores[m]),
            "info": e.info,
            "by": {g: metrics.breakdown(cube, cases, scores[m], lab) for g, lab in groups.items()},
        }
    ms = list(ests)
    for i, a in enumerate(ms):
        for b in ms[i + 1 :]:
            out["pairs"][f"{b}-{a}"] = metrics.paired_wape_difference(
                cube, cases, scores[b], scores[a]
            )
    t_total = float((cases.true * cases.scored).sum())
    missed_total = float(cases.missed_in_runout.sum())
    out["missed_in_runout_hour"] = {
        "total": missed_total,
        "share_of_scored_hidden_demand": missed_total / t_total if t_total else None,
    }
    out["noise_floor_wape"] = noise.noise_floor((cases.true * cases.scored).sum(axis=1))
    return out


def _missed(cube: Cube, cases: Cases, ests: dict[str, methods.Estimates]) -> dict[str, Any]:
    """Separate scoring of the missed-demand estimate for the last in-stock hour (Test A)."""
    truth = cases.missed_in_runout
    store = cube.store[cases.series]
    uniq, inv = np.unique(store, return_inverse=True)
    out: dict[str, Any] = {"true_total": float(truth.sum())}
    s_t = np.bincount(inv, weights=truth, minlength=len(uniq)).astype(np.float64)
    for m, e in ests.items():
        est = methods.missed_estimate(cases, e)
        s_abs = np.bincount(inv, weights=np.abs(est - truth), minlength=len(uniq)).astype(
            np.float64
        )
        s_err = np.bincount(inv, weights=est - truth, minlength=len(uniq)).astype(np.float64)
        out[m] = {
            "estimated_total": float(est.sum()),
            "wape": cluster_ratio(s_abs, s_t, "store").as_dict(),
            "bias": cluster_ratio(s_err, s_t, "store").as_dict(),
        }
    return out


def _all_estimates(
    cube: Cube,
    hist: Any,
    cases: Cases,
    name: str,
    pas: engine.PassOutput,
    m3: dict[str, Any],
    m3f: dict[str, Any],
    model: lgbm.TrainedModel | None,
    wanted: tuple[str, ...],
) -> dict[str, methods.Estimates]:
    ests: dict[str, methods.Estimates] = {}
    if "1" in wanted:
        ests["1"] = methods.method_1(cases)
    if "2" in wanted:
        ests["2"] = methods.method_2(cube, hist, cases)
    if "3" in wanted:
        pre = pas.pre3[name]
        ests["3"] = method3.estimate(cases, pre["visible_share"][m3["k"]], m3["kappa"], m3["c"])
        ests["3f"] = method3.estimate(
            cases, pre["full_days"][m3f["k"]], m3f["kappa"], m3f["c"], "3_profile_full_days"
        )
    if "4" in wanted and model is not None:
        ests["4"] = lgbm.estimate(model, cases, pas.rows[name])
    return ests


def _sellout(cube: Cube, s: dict[str, Any]) -> dict[str, Any]:
    store = cube.store[s["series"]]
    uniq, inv = np.unique(store, return_inverse=True)
    sold = s["sold_out"]

    def sums(mask: Any, v: Any) -> F64:
        return np.bincount(inv[mask], weights=v[mask], minlength=len(uniq)).astype(np.float64)

    arrays = {
        "act_sold": sums(sold, s["actual_total"]),
        "exp_sold": sums(sold, s["expected_total"]),
        "act_not": sums(~sold, s["actual_total"]),
        "exp_not": sums(~sold, s["expected_total"]),
    }
    every = np.ones(len(sold), dtype=bool)
    ratio = cluster_bootstrap(
        arrays, ratio_of_ratios("act_sold", "exp_sold", "act_not", "exp_not"), "store"
    )
    all_ratio = cluster_ratio(
        sums(every, s["actual_total"]), sums(every, s["expected_total"]), "store"
    )
    return {
        "days_sold_out": int(sold.sum()),
        "days_not_sold_out": int((~sold).sum()),
        "actual_over_expected_all_fully_in_stock_days": all_ratio.as_dict(),
        "actual_over_expected_sold_out": float(arrays["act_sold"].sum() / arrays["exp_sold"].sum()),
        "actual_over_expected_not_sold_out": float(
            arrays["act_not"].sum() / arrays["exp_not"].sum()
        ),
        "ratio_sold_out_vs_not": ratio.as_dict(),
    }


def _cap_training(cases: Cases, cap: int, seed: int) -> Cases:
    rows = cases.unavailable.sum(axis=1)
    if rows.sum() <= cap:
        return cases
    order = np.random.default_rng(seed).permutation(len(rows))
    keep = np.sort(order[np.cumsum(rows[order]) <= cap])
    return engine.subset(cases, keep)


def run_evaluation(  # noqa: PLR0915  (orchestration: one step per stage)
    settings: Settings,
    window: str = "tune",
    wanted: tuple[str, ...] = AVAILABLE_METHODS,
    series_sample: int | None = None,
    final: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    if final or window == "test":
        raise TestWindowError("Test window and --final are not available yet (Tune only).")
    unknown = [m for m in wanted if m not in AVAILABLE_METHODS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; available: {AVAILABLE_METHODS}")
    started = time.perf_counter()
    timings: dict[str, float] = {}
    with peak_rss() as get_peak:
        db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
        try:
            series = sample_series(db, series_sample)
            flag_timing = db.rows("rec_flag_timing")
            cube = load_cube(db, series)
        finally:
            db.close()
        timings["load"] = time.perf_counter() - started
        dates = cube.dates
        fit_days = window_days("fit", dates)
        target = window_days(window, dates)
        holdout = fit_days[-HOLDOUT_DAYS:]
        fit_train = fit_days[:-HOLDOUT_DAYS]
        train_days = [d for d in fit_train if d >= MIN_HISTORY_DAYS]
        hist = history_means(cube, keep_days=set(range(max(target) + 1)))

        # Test A calibration (Fit only) and the sensitivity variants
        calib_days = [d for d in fit_days if d >= MIN_HISTORY_DAYS]
        real_fit = fake.real_start_counts(cube, fit_days)
        rfit = fake.fit_r(cube, hist.expected_day, calib_days, real_fit)
        z = fake.draw_z(cube.series_ids, len(dates))
        r30 = fake.shift_for_runout_share(cube, hist.expected_day, calib_days, rfit, 0.30)
        r45 = fake.shift_for_runout_share(cube, hist.expected_day, calib_days, rfit, 0.45)
        e28 = fake.trailing_expected(cube, 28)
        r28 = fake.fit_r(cube, e28, calib_days, real_fit)

        test_a, sell = fake.build_test_a(cube, hist.expected_day, z, rfit, target)
        test_b = fake.build_test_b(cube, target, fit_days)
        check_c = fake.build_check_c(cube, target)
        a30, _ = fake.build_test_a(cube, hist.expected_day, z, r30, target)
        a45, _ = fake.build_test_a(cube, hist.expected_day, z, r45, target)
        a28, _ = fake.build_test_a(cube, e28, z, r28, target)
        hold_a, _ = fake.build_test_a(cube, hist.expected_day, z, rfit, holdout)
        hold_b = fake.build_test_b(cube, holdout, fit_train)
        train_cases: Cases | None = None
        if "4" in wanted:
            tr_a, _ = fake.build_test_a(cube, hist.expected_day, z, rfit, train_days)
            tr_b = fake.build_test_b(cube, train_days, fit_train, seed=fake.SEED + 7)
            half = TRAIN_ROW_CAP // 2
            train_cases = engine.concat_cases(
                "train", [_cap_training(tr_a, half, 11), _cap_training(tr_b, half, 12)]
            )
        sets = {
            "A": test_a,
            "B": test_b,
            "C": check_c,
            "A30": a30,
            "A45": a45,
            "A28": a28,
            "HA": hold_a,
            "HB": hold_b,
        }
        timings["cases"] = time.perf_counter() - started - timings["load"]

        pas = engine.run_pass(cube, hist, sets, train_cases, K_GRID, M4_K)
        timings["pass"] = pas.seconds
        hold = {"A": hold_a, "B": hold_b}
        hold_pre = {"A": pas.pre3["HA"], "B": pas.pre3["HB"]}
        m3 = tune_method3(hold, hold_pre, "visible_share") if "3" in wanted else {}
        m3f = tune_method3(hold, hold_pre, "full_days") if "3" in wanted else {}

        model = None
        m4_info: dict[str, Any] = {}
        if "4" in wanted and pas.train_rows is not None and pas.train_y is not None:
            hold_all = engine.concat_cases("hold", [hold_a, hold_b])
            ha, hb = pas.rows["HA"], pas.rows["HB"]
            both = lgbm.concat([ha, hb])
            case_idx = np.concatenate([ha.case, hb.case + len(hold_a.series)])
            keep = ~both.probe
            hidden_rows = lgbm.Rows(both.X[keep], case_idx[keep], both.hour[keep], both.probe[keep])
            y_hold = hold_all.true[hidden_rows.case, hidden_rows.hour]
            t_hold = (hold_all.true * hold_all.scored).sum(axis=1)

            def hold_wape(pred: F64) -> float:
                tot = np.bincount(
                    hidden_rows.case, weights=np.maximum(pred, 0), minlength=len(t_hold)
                )
                return float(np.abs(tot - t_hold).sum() / t_hold.sum())

            t0 = time.perf_counter()
            with peak_rss() as get_train_peak:
                model = lgbm.train(pas.train_rows, pas.train_y, hidden_rows, y_hold, hold_wape)
                train_peak = get_train_peak()
            timings["lightgbm_all_objectives"] = time.perf_counter() - t0
            _, hidden_pred = lgbm.predict_hourly(model, hold_all, hidden_rows)
            lgbm.fit_conformal(model, hidden_pred, t_hold)
            m4_info = {
                "objective": model.objective,
                "best_iteration": model.best_iteration,
                "holdout_wape_by_objective": model.holdout_wape,
                "train_seconds_chosen": model.train_seconds,
                "train_rows": model.train_rows,
                "peak_rss_mb_during_training": round(train_peak),
                "top_features": sorted(model.feature_gain.items(), key=lambda kv: -kv[1])[:10],
                "features": list(lgbm.FEATURES),
            }

        results: dict[str, Any] = {}
        all_ests: dict[str, dict[str, methods.Estimates]] = {}
        for name in ("A", "B", "C", "A30", "A45", "A28"):
            cs = sets[name]
            ests = _all_estimates(cube, hist, cs, name, pas, m3, m3f, model, wanted)
            if name == "C":
                ests.pop("1", None)
            all_ests[name] = ests
            results[name] = _score(cube, cs, ests, fit_days, with_groups=name in ("A", "B", "C"))
        results["A"]["missed_estimate"] = _missed(cube, test_a, all_ests["A"])
        results["B"]["missed_estimate_false_add"] = {
            m: float(methods.missed_estimate(test_b, e).sum()) for m, e in all_ests["B"].items()
        }

        summary: dict[str, dict[str, Any]] = {}
        for m in [x for x in select.ORDER if x in all_ests["A"]]:
            summary[m] = {
                "A": results["A"]["methods"][m]["overall"],
                "B": results["B"]["methods"][m]["overall"],
                "diff_vs_2": {t: results[t]["pairs"].get(f"{m}-2") for t in ("A", "B")},
            }
        pairs_a = dict(results["A"]["pairs"])
        for key, v in list(pairs_a.items()):
            a, b = key.split("-")
            pairs_a.setdefault(
                f"{b}-{a}",
                {"value": -v["value"], "ci95_lo": -v["ci95_hi"], "ci95_hi": -v["ci95_lo"]},
            )
        selection = select.select(summary, pairs_a)
        ranks = {}
        for name in ("A", "A30", "A45", "A28"):
            w = {
                m: results[name]["methods"][m]["overall"]["wape"]["value"]
                for m in results[name]["methods"]
                if m in select.ORDER
            }
            ranks[name] = sorted(w, key=lambda m: w[m])
        diagnostics = {
            "variance_check": noise.variance_check(cube, fit_days),
            "sales_step_by_category": noise.sales_step_by_category(cube, fit_days),
            "flag_timing_real": flag_timing,
        }
        peak = get_peak()
    fake_counts = np.bincount(test_a.start_index, minlength=N_HOURS)[1:].astype(float)
    real_target = fake.real_start_counts(cube, target)
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "stage": "Methods 1-4, Tune window only (settings tuned on the Fit hold-out)",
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
            "sensitivity_fits": {
                "A30": {"r_median": float(np.exp(r30.mu)), "sigma": r30.sigma},
                "A45": {"r_median": float(np.exp(r45.mu)), "sigma": r45.sigma},
                "A28": {
                    "r_median": float(np.exp(r28.mu)),
                    "sigma": r28.sigma,
                    "ks_expected_on_fit": r28.ks_expected,
                },
            },
        },
        "method3": {"visible_share": m3, "full_days": m3f},
        "method4": m4_info,
        "results": results,
        "summary": summary,
        "selection": selection,
        "sensitivity_ranking": ranks,
        "sellout_vs_not": _sellout(cube, sell),
        "diagnostics": diagnostics,
        "runtime_seconds": {k: round(v, 1) for k, v in timings.items()}
        | {"total": round(time.perf_counter() - started, 1)},
        "peak_rss_mb": round(peak),
    }
