"""`evaluate-recovery --window test --final`: the ONE Test run (ADR 0003). TRAIN split only.

Method 3 was selected on Tune and its settings are frozen; Test results cannot change it.
Refit on Fit + Tune = every pre-Test window moves forward 14 days:
  - methods 2 and 3 use as-of history (days < d), so they see Fit + Tune automatically;
  - method 4 (comparison only) keeps its Tune settings (objective, trees), is trained on fully
    in-stock pre-Test days except the last 14 (= Tune), and its conformal intervals are
    calibrated on Test A/B cases built on Tune;
  - Test A's stock calibration uses pre-Test days; Test B's donors are pre-Test days.
Reported: Tests A and B, raw Check C with interval coverage, breakdowns and the original
targets. No hazard model, 3f or simulated C. A second run is refused.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.logconfig import get_logger
from freshcast.marts.build import peak_rss
from freshcast.recovery import engine, fake, lgbm, method3, methods, select
from freshcast.recovery.cube import load_cube
from freshcast.recovery.evaluate import (
    M4_K,
    _pairs_both_ways,
    _score,
    _training_cases,
    sample_series,
)
from freshcast.recovery.history import history_means
from freshcast.recovery.windows import MIN_HISTORY_DAYS, N_HOURS, window_days
from freshcast.validation.runner import code_version

log = get_logger(__name__)

FINAL_METHODS = ("1", "2", "3", "4")
# Frozen on Tune (reports/demand_recovery.json, code e64f5b2; ADR 0003).
M3_FROZEN: dict[str, Any] = {"k": 100.0, "kappa": 3.0, "c": 0.1, "version": "visible_share"}
M4_FROZEN: dict[str, Any] = {"objective": "tweedie_1.5", "trees": 333}
FINAL_JSON = "demand_recovery_final.json"
FINAL_MD = "demand_recovery_final.md"
TUNE_JSON = "demand_recovery.json"


class FinalAlreadyRunError(RuntimeError):
    """The Test window is used once; a final report already exists."""


def record_path(settings: Settings) -> Path:
    """Committed run-once record: makes the guard work in a fresh clone (reports/ is not
    committed)."""
    return settings.results_dir / "module3" / "final_run.json"


def run_record(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "what": "evaluate-recovery --window test --final (the Test window is used once)",
        "commit": payload["code"]["commit"],
        "dirty": payload["code"].get("dirty"),
        "run_at_utc": payload["run_at_utc"],
        "dataset_revision": payload["dataset_revision"],
        "selected": payload["selected"],
        "gate": payload["gate"],
    }


def model_path(settings: Settings) -> Path:
    return settings.data_dir / "models" / settings.hf_revision / "method4_final.txt"


def _tune_reference(settings: Settings) -> dict[str, Any] | None:
    path = settings.reports_dir / TUNE_JSON
    if not path.exists():
        return None
    p = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"code": p["code"], "run_at_utc": p["run_at_utc"], "methods": {}}
    for m in FINAL_METHODS:
        out["methods"][m] = {
            t: p["results"][t]["methods"].get(m, {}).get("overall")
            for t in ("A", "B", "C")
            if m in p["results"][t]["methods"]
        }
    out["targets"] = {m: p["selection"]["targets"].get(m) for m in FINAL_METHODS}
    return out


def run_final(  # noqa: PLR0915  (orchestration: one step per stage)
    settings: Settings,
    wanted: tuple[str, ...] = FINAL_METHODS,
    series_sample: int | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    for done in (record_path(settings), settings.reports_dir / FINAL_JSON):
        if done.exists():
            raise FinalAlreadyRunError(f"{done} exists: the Test window is used once")
    unknown = [m for m in wanted if m not in FINAL_METHODS]
    if unknown or "3" not in wanted or "2" not in wanted:
        raise ValueError(f"final run needs methods 2 and 3 (available {FINAL_METHODS})")
    started = time.perf_counter()
    timings: dict[str, float] = {}
    with peak_rss() as get_peak:
        db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
        try:
            cube = load_cube(db, sample_series(db, series_sample))
        finally:
            db.close()
        timings["load"] = round(time.perf_counter() - started, 1)
        dates = cube.dates
        fit, tune = window_days("fit", dates), window_days("tune", dates)
        pre = fit + tune
        target = window_days("test", dates, final=True)
        hist = history_means(cube, keep_days=set(range(max(target) + 1)))
        calib_days = [d for d in pre if d >= MIN_HISTORY_DAYS]
        real_pre = fake.real_start_counts(cube, pre)
        rfit = fake.fit_r(cube, hist.expected_day, calib_days, real_pre)
        z = fake.draw_z(cube.series_ids, len(dates))
        test_a, _ = fake.build_test_a(cube, hist.expected_day, z, rfit, target)
        sets = {
            "A": test_a,
            "B": fake.build_test_b(cube, target, pre),
            "C": fake.build_check_c(cube, target),
        }
        train_sets = {}
        if "4" in wanted:
            sets["CA"] = fake.build_test_a(cube, hist.expected_day, z, rfit, tune)[0]
            sets["CB"] = fake.build_test_b(cube, tune, fit)
            train_days = [d for d in fit if d >= MIN_HISTORY_DAYS]
            train_sets["4"] = _training_cases(
                cube, hist.expected_day, z, rfit, train_days, fit, all_days=False
            )
        timings["cases"] = round(time.perf_counter() - started - timings["load"], 1)

        pas = engine.run_pass(cube, hist, sets, train_sets, (M3_FROZEN["k"],), M4_K)
        timings["pass"] = round(pas.seconds, 1)
        model = None
        m4_info: dict[str, Any] = {}
        if "4" in wanted:
            t0 = time.perf_counter()
            with peak_rss() as get_train_peak:
                model = lgbm.train_fixed(
                    pas.train_rows.pop("4"),
                    pas.train_y.pop("4"),
                    str(M4_FROZEN["objective"]),
                    int(M4_FROZEN["trees"]),
                )
                train_peak = get_train_peak()
            cal = engine.concat_cases("cal", [sets["CA"], sets["CB"]])
            ra, rb = pas.rows["CA"], pas.rows["CB"]
            both = lgbm.concat([ra, rb])
            cal_rows = lgbm.Rows(
                both.X, np.concatenate([ra.case, rb.case + len(sets["CA"].series)]), both.hour
            )
            _, hidden_pred = lgbm.predict_hourly(model, cal, cal_rows)
            lgbm.fit_conformal(model, hidden_pred, (cal.true * cal.scored).sum(axis=1))
            lgbm.save(model, model_path(settings))
            timings["lightgbm_4_refit"] = round(time.perf_counter() - t0, 1)
            m4_info = {
                **M4_FROZEN,
                "train_rows": model.train_rows,
                "train_seconds": round(model.train_seconds, 1),
                "calibration_cases": len(cal.series),
                "peak_rss_mb_during_training": round(train_peak),
                "saved_to": model_path(settings).as_posix(),
                "top_features": sorted(model.feature_gain.items(), key=lambda kv: -kv[1])[:10],
            }

        results: dict[str, Any] = {}
        t0 = time.perf_counter()
        for name in ("A", "B", "C"):
            cs = sets[name]
            pre3 = pas.pre3[name][str(M3_FROZEN["version"])][float(M3_FROZEN["k"])]
            ests: dict[str, methods.Estimates] = {}
            if "1" in wanted and name != "C":
                ests["1"] = methods.method_1(cs)
            ests["2"] = methods.method_2(cube, hist, cs)
            ests["3"] = method3.estimate(cs, pre3, float(M3_FROZEN["kappa"]), float(M3_FROZEN["c"]))
            if model is not None:
                ests["4"] = lgbm.estimate(model, cs, pas.rows[name])
            results[name], _ = _score(
                cube, cs, ests, pre, with_groups=True, with_pairs=name in ("A", "B")
            )
        timings["scoring"] = round(time.perf_counter() - t0, 1)

        summary = {
            m: {
                "A": results["A"]["methods"][m]["overall"],
                "B": results["B"]["methods"][m]["overall"],
                "diff_vs_2": {t: results[t]["pairs"].get(f"{m}-2") for t in ("A", "B")},
            }
            for m in wanted
            if m in results["A"]["methods"]
        }
        pairs_a = _pairs_both_ways(results["A"]["pairs"])
        beats = {
            t: bool(results[t]["pairs"].get("3-2") and results[t]["pairs"]["3-2"]["ci95_hi"] < 0)
            for t in ("A", "B")
        }
        peak = get_peak()
    fake_counts = np.bincount(test_a.start_index, minlength=N_HOURS)[1:].astype(float)
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "stage": "FINAL Test run (once), methods 1-4; method 3 selected on Tune (ADR 0003)",
        "window": "test",
        "n_series": len(cube.series_ids),
        "series_sample": series_sample,
        "selected": "3",
        "method3_settings": M3_FROZEN,
        "method4": m4_info,
        "calibration": {
            "r_median": float(np.exp(rfit.mu)),
            "r_sigma": rfit.sigma,
            "ks_expected_on_pre_test": rfit.ks_expected,
            "ks_fake_test_vs_real_pre_test": fake.ks(fake_counts, real_pre),
        },
        "results": results,
        "summary": summary,
        "pairs_a": pairs_a,
        "targets": select.targets(summary),
        "gate": {
            "method3_beats_method2": beats,
            "passed": beats["A"] and beats["B"],
            "rule": "method 3 must beat method 2 on WAPE in Test A and Test B (CI excludes 0); "
            "otherwise recovery is not run (ADR 0003)",
        },
        "tune_reference": _tune_reference(settings),
        "runtime_seconds": timings | {"total": round(time.perf_counter() - started, 1)},
        "peak_rss_mb": round(peak),
    }
