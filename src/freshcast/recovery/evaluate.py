"""`freshcast evaluate-recovery`: fake-stockout tests and scoring (TRAIN split only, Tune window).

Settings for methods 3, 4 and 4b are tuned on the Fit HOLD-OUT (last 14 Fit days) only; the 4b
stockout hazard is fit on Fit-train days. Nothing is learned from Test A, B or C results. The Test
window is refused. Selection follows ADR 0003 (the first rule's result is kept as the record).
"""

from __future__ import annotations

import gc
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
from freshcast.recovery import engine, fake, hazard, lgbm, method3, methods, metrics, noise, select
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
# Widened once (ADR 0003): k below 100 and kappa above 2.0 added. Fit hold-out only.
K_GRID = (10.0, 30.0, 50.0, 100.0, 300.0, 1000.0, 3000.0)
KAPPA_GRID = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0)
C_GRID = (0.05, 0.1, 0.2, 0.3)
M4_K = 300.0
TRAIN_ROW_CAP = 4_500_000
METHOD_NAMES = {
    "1": "1 no recovery",
    "2": "2 cell average",
    "3": "3 profile x day factor",
    "3f": "3 (full-days history, comparison)",
    "4": "4 LightGBM (fully in-stock days, comparison)",
    "4b": "4b LightGBM, all days, weighted",
    "4bu": "4b unweighted (comparison)",
}
AVAILABLE_METHODS = ("1", "2", "3", "4", "4b")
SCORED_METHODS = ("1", "2", "3", "4", "4b", "4bu")
# Simulated C on each Test A version; the rule uses the ~30% run-out version (ADR 0003).
SIM_C = {"SC": "A", "SC30": "A30", "SC45": "A45"}
SIM_C_RULE = "SC30"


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
                _wape(
                    cs,
                    _hidden(
                        cs, method3.estimate(cs, pre[n][version][k], kappa, 0.1, intervals=False)
                    ),
                )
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
    edges = []
    if best["k"] in (K_GRID[0], K_GRID[-1]):
        edges.append(f"k = {best['k']} is on the grid edge")
    if best["kappa"] in (KAPPA_GRID[0], KAPPA_GRID[-1]):
        edges.append(f"kappa = {best['kappa']} is on the grid edge")
    return {
        "version": version,
        "k": best["k"],
        "kappa": best["kappa"],
        "c": best_c["c"],
        "alpha": best["kappa"] / best_c["c"],
        "grid_edges_hit": edges,
        "k_grid": list(K_GRID),
        "kappa_grid": list(KAPPA_GRID),
        "grid": grid,
        "coverage_grid": cov,
    }


def _score(
    cube: Cube,
    cases: Cases,
    ests: dict[str, methods.Estimates],
    fit_days: list[int],
    with_groups: bool = True,
    with_pairs: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, F64]]]:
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
    if with_pairs:
        for i, a in enumerate(ms):
            for b in ms[i + 1 :]:
                out["pairs"][f"{b}-{a}"] = metrics.paired_wape_difference(
                    cube, cases, scores[b], scores[a]
                )
    out["noise_floor_wape"] = noise.noise_floor((cases.true * cases.scored).sum(axis=1))
    return out, scores


def _all_estimates(
    cube: Cube,
    hist: Any,
    cases: Cases,
    name: str,
    pas: engine.PassOutput,
    m3: dict[str, Any],
    m3f: dict[str, Any],
    models: dict[str, lgbm.TrainedModel],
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
    for m, model in models.items():
        ests[m] = lgbm.estimate(model, cases, pas.rows[name], METHOD_NAMES[m])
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
    """Random whole cases until `cap` target rows (method 4: target = every hidden hour)."""
    rows = cases.scored.sum(axis=1)
    if rows.sum() <= cap:
        return cases
    order = np.random.default_rng(seed).permutation(len(rows))
    keep = np.sort(order[np.cumsum(rows[order]) <= cap])
    return engine.subset(cases, keep)


def _training_cases(
    cube: Cube,
    expected_day: F64,
    z: F64,
    rfit: fake.RFit,
    train_days: list[int],
    donor_days: list[int],
    all_days: bool,
) -> Cases:
    """Half A-style, half B-style training cases, capped (same settings for 4 and 4b)."""
    half = TRAIN_ROW_CAP // 2
    tr_a, _ = fake.build_test_a(cube, expected_day, z, rfit, train_days, all_days=all_days)
    a = _cap_training(tr_a, half, 11)
    del tr_a
    tr_b = fake.build_test_b(cube, train_days, donor_days, seed=fake.SEED + 7, all_days=all_days)
    b = _cap_training(tr_b, half, 12)
    counts = {"A": a.counts, "B": tr_b.counts}
    del tr_b
    out = engine.concat_cases("train_all_days" if all_days else "train", [a, b])
    out.counts = {"A_cases_kept": len(a.series), "B_cases_kept": len(b.series), **counts}
    return out


def _fit_lgbm(
    train_rows: lgbm.Rows,
    train_y: F64,
    hold_cases: Cases,
    hold_rows: lgbm.Rows,
    w_train: F64 | None,
    w_hold_rows: F64 | None,
    case_w: F64 | None,
) -> tuple[lgbm.TrainedModel, dict[str, Any]]:
    """Train, pick the objective on hold-out case WAPE (complete cases, optionally weighted),
    fit conformal intervals on the same cases."""
    y_hold = hold_cases.true[hold_rows.case, hold_rows.hour]
    t_hold = (hold_cases.true * hold_cases.scored).sum(axis=1)
    complete = (hold_cases.scored == hold_cases.unavailable).all(axis=1)
    cw = np.ones(len(t_hold)) if case_w is None else case_w
    use = complete & np.isfinite(cw)
    cw_u, t_u = cw[use], t_hold[use]

    def hold_wape(pred: F64) -> float:
        tot = np.bincount(hold_rows.case, weights=np.maximum(pred, 0), minlength=len(t_hold))
        return float((cw_u * np.abs(tot[use] - t_u)).sum() / (cw_u * t_u).sum())

    with peak_rss() as get_peak:
        model = lgbm.train(train_rows, train_y, hold_rows, y_hold, hold_wape, w_train, w_hold_rows)
        peak = get_peak()
    _, hidden_pred = lgbm.predict_hourly(model, hold_cases, hold_rows)
    lgbm.fit_conformal(model, hidden_pred[use], t_u, None if case_w is None else cw_u)
    info = {
        "objective": model.objective,
        "best_iteration": model.best_iteration,
        "holdout_wape_by_objective": model.holdout_wape,
        "train_seconds_chosen": model.train_seconds,
        "train_rows": model.train_rows,
        "holdout_rows": len(y_hold),
        "holdout_complete_cases": int(use.sum()),
        "peak_rss_mb_during_training": round(peak),
        "top_features": sorted(model.feature_gain.items(), key=lambda kv: -kv[1])[:10],
        "features": list(lgbm.FEATURES),
    }
    return model, info


def _pairs_both_ways(pairs: dict[str, Any]) -> dict[str, Any]:
    out = dict(pairs)
    for key, v in pairs.items():
        a, b = key.split("-")
        out.setdefault(
            f"{b}-{a}", {"value": -v["value"], "ci95_lo": -v["ci95_hi"], "ci95_hi": -v["ci95_lo"]}
        )
    return out


def run_evaluation(  # noqa: PLR0912, PLR0915  (orchestration: one step per stage)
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

    def lap(key: str, t0: float) -> float:
        t1 = time.perf_counter()
        timings[key] = round(t1 - t0, 1)
        log.info("evaluate_recovery.stage", stage=key, seconds=timings[key])
        return t1

    with peak_rss() as get_peak:
        db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
        try:
            series = sample_series(db, series_sample)
            flag_timing = db.rows("rec_flag_timing")
            cube = load_cube(db, series)
        finally:
            db.close()
        t = lap("load", started)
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
        sets: dict[str, Cases] = {
            "A": test_a,
            "B": fake.build_test_b(cube, target, fit_days),
            "C": fake.build_check_c(cube, target),
            "A30": fake.build_test_a(cube, hist.expected_day, z, r30, target)[0],
            "A45": fake.build_test_a(cube, hist.expected_day, z, r45, target)[0],
            "A28": fake.build_test_a(cube, e28, z, r28, target)[0],
            "HA": fake.build_test_a(cube, hist.expected_day, z, rfit, holdout)[0],
            "HB": fake.build_test_b(cube, holdout, fit_train),
        }
        for sc, a_name in SIM_C.items():
            sets[sc] = fake.simulated_check_c(sets[a_name])
        train_sets: dict[str, Cases] = {}
        if "4" in wanted:
            train_sets["4"] = _training_cases(
                cube, hist.expected_day, z, rfit, train_days, fit_train, all_days=False
            )
        t = lap("cases", t)

        # Method 4b: hazard, weights and the checks BEFORE any 4b training (ADR 0003)
        hz_info: dict[str, Any] = {}
        wchecks: dict[str, Any] = {}
        weights: dict[str, Any] = {}
        hold_4b: Cases | None = None
        if "4b" in wanted:
            tau = fake.first_stockout(cube)
            hz = hazard.fit(cube, hist, tau, train_days, seed=fake.SEED)
            hz_info = hz.info
            cl = hazard.cum_log_survival(hz, cube, hist, tau, train_days + holdout)
            train_4b = _training_cases(
                cube, hist.expected_day, z, rfit, train_days, fit_train, all_days=True
            )
            hold_4b = engine.concat_cases(
                "hold_all_days",
                [
                    fake.build_test_a(cube, hist.expected_day, z, rfit, holdout, all_days=True)[0],
                    fake.build_test_b(cube, holdout, fit_train, all_days=True),
                ],
            )
            w_train_m = hazard.target_weights(train_4b, cl)
            w_hold_m = hazard.target_weights(hold_4b, cl)
            cap = hazard.cap_value(w_train_m)
            wchecks = hazard.checks(cube, hist, tau, cl, holdout, cap, w_train_m, w_hold_m)
            del cl, tau
            weights = {
                "train": w_train_m,
                "hold": w_hold_m,
                "cap": cap,
                "hold_case": np.minimum(hazard.complete_case_weight(hold_4b, w_hold_m), cap),
            }
            wchecks["train_cases"] = train_4b.counts
            wchecks["hold_cases"] = len(hold_4b.series)
            if wchecks["passed"]:
                train_sets["4b"] = train_4b
                train_sets["H4b"] = hold_4b
            else:
                log.warning(
                    "evaluate_recovery.weight_checks_failed",
                    worse=wchecks["covariates_worse_after_weighting"],
                )
            gc.collect()
            t = lap("hazard_and_weight_checks", t)

        hold = {"A": sets["HA"], "B": sets["HB"]}

        def tuner(pre: engine.Pre3Sets) -> dict[str, dict[str, Any]]:
            hp = {"A": pre["HA"], "B": pre["HB"]}
            return {v: tune_method3(hold, hp, v) for v in engine.VERSIONS}

        pas = engine.run_pass(
            cube,
            hist,
            sets,
            train_sets,
            K_GRID,
            M4_K,
            tune=tuner if "3" in wanted else None,
            tune_sets=("HA", "HB") if "3" in wanted else (),
        )
        timings["pass"] = round(pas.seconds, 1)
        t = time.perf_counter()
        m3 = pas.tuned.get("visible_share", {})
        m3f = pas.tuned.get("full_days", {})

        models: dict[str, lgbm.TrainedModel] = {}
        m4_info: dict[str, Any] = {}
        if "4" in wanted and "4" in pas.train_rows:
            hold_all = engine.concat_cases("hold", [sets["HA"], sets["HB"]])
            ha, hb = pas.rows["HA"], pas.rows["HB"]
            both = lgbm.concat([ha, hb])
            hold_rows = lgbm.Rows(
                both.X, np.concatenate([ha.case, hb.case + len(sets["HA"].series)]), both.hour
            )
            models["4"], m4_info["4"] = _fit_lgbm(
                pas.train_rows.pop("4"), pas.train_y.pop("4"), hold_all, hold_rows, None, None, None
            )
            t = lap("lightgbm_4", t)
        if "4b" in pas.train_rows and hold_4b is not None:
            tr, ty = pas.train_rows.pop("4b"), pas.train_y.pop("4b")
            hr = pas.train_rows.pop("H4b")
            pas.train_y.pop("H4b")
            cap = weights["cap"]
            w_tr = np.minimum(weights["train"][tr.case, tr.hour], cap)
            w_hr = np.minimum(weights["hold"][hr.case, hr.hour], cap)
            models["4b"], m4_info["4b"] = _fit_lgbm(
                tr, ty, hold_4b, hr, w_tr, w_hr, weights["hold_case"]
            )
            t = lap("lightgbm_4b", t)
            models["4bu"], m4_info["4bu"] = _fit_lgbm(tr, ty, hold_4b, hr, None, None, None)
            t = lap("lightgbm_4b_unweighted", t)
            del tr, ty, hr
        weights.clear()
        gc.collect()

        results: dict[str, Any] = {}
        scores: dict[str, dict[str, dict[str, F64]]] = {}
        for name in ("A", "B", "C", "A30", "A45", "A28", *SIM_C):
            cs = sets[name]
            ests = _all_estimates(cube, hist, cs, name, pas, m3, m3f, models, wanted)
            if name == "C" or name in SIM_C:
                ests.pop("1", None)
            results[name], scores[name] = _score(
                cube,
                cs,
                ests,
                fit_days,
                with_groups=name in ("A", "B", "C"),
                with_pairs=name in ("A", "B"),
            )
        t = lap("scoring", t)

        sim_c: dict[str, Any] = {}
        for sc, a_name in SIM_C.items():
            gaps = {}
            for m in results["C"]["methods"]:
                if m in scores[sc]:
                    gaps[m] = metrics.bias_gap(
                        cube, sets["C"], scores["C"][m], sets[sc], scores[sc][m]
                    )
            sim_c[sc] = {"from": a_name, "counts": sets[sc].counts, "c_gap": gaps}

        summary: dict[str, dict[str, Any]] = {}
        for m in [x for x in SCORED_METHODS if x in results["A"]["methods"]]:
            summary[m] = {
                "A": results["A"]["methods"][m]["overall"],
                "B": results["B"]["methods"][m]["overall"],
                "diff_vs_2": {tt: results[tt]["pairs"].get(f"{m}-2") for tt in ("A", "B")},
            }
        pairs_a = _pairs_both_ways(results["A"]["pairs"])
        first = select.select({m: summary[m] for m in select.ORDER if m in summary}, pairs_a)
        by_version: dict[str, Any] = {}
        for sc in SIM_C:
            gap = {m: g["value"] for m, g in sim_c[sc]["c_gap"].items()}
            if "4b" in wanted and "4b" not in summary:
                by_version[sc] = {
                    "selected": None,
                    "path": "stop_weight_checks_failed",
                    "log": ["weighting made the mix worse: 4b not trained (ADR 0003)"],
                    "checks": {},
                    "c_gap": gap,
                }
            else:
                by_version[sc] = select.select_v2(summary, pairs_a, gap)
        selection = dict(by_version[SIM_C_RULE])
        selection["sim_c_version"] = SIM_C_RULE
        selection["targets"] = select.targets(summary)
        picks = {sc: v["selected"] for sc, v in by_version.items()}
        selection["selected_by_version"] = picks
        selection["changes_between_versions"] = len(set(picks.values())) > 1
        ranks = {}
        for name in ("A", "A30", "A45", "A28"):
            w = {
                m: results[name]["methods"][m]["overall"]["wape"]["value"]
                for m in results[name]["methods"]
                if m in SCORED_METHODS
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
        "stage": "Methods 1-4 and 4b, Tune window only (settings tuned on the Fit hold-out)",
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
        "lightgbm": m4_info,
        "hazard": hz_info,
        "weight_checks": wchecks,
        "results": results,
        "sim_c": sim_c,
        "summary": summary,
        "selection": selection,
        "selection_by_sim_c_version": by_version,
        "selection_first_rule": first,
        "sensitivity_ranking": ranks,
        "sellout_vs_not": _sellout(cube, sell),
        "diagnostics": diagnostics,
        "runtime_seconds": timings | {"total": round(time.perf_counter() - started, 1)},
        "peak_rss_mb": round(peak),
    }
