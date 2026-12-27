"""`freshcast recover`: hidden demand on REAL train stockouts with the selected method (3).

Runs only after the final Test run passed its gate (method 3 beat method 2 in Test A and B).
One running pass over days: on day d the estimates use as-of history (days < d) and day d's
in-stock hours only. Methods 2 and 4 (the saved final refit) are computed on the same cases for
the range only. Rules (checked and reported): in-stock hours are never changed; recovered demand
in a flagged hour is never below its observed sales. Reads train-only `ana_*` views; eval is
never read. "Possibly not on sale" days are not recovered (modelling rule 6); a label marks
low-confidence series-days (labels.py) and removes nothing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.logconfig import get_logger
from freshcast.marts.build import peak_rss
from freshcast.recovery import lgbm, method3
from freshcast.recovery.cube import Cube, load_cube
from freshcast.recovery.evaluate import M4_K, sample_series
from freshcast.recovery.fake import Cases
from freshcast.recovery.final import M3_FROZEN, model_path, record_path
from freshcast.recovery.history import history_means
from freshcast.recovery.labels import LABELS, LOW_CONFIDENCE_CATEGORIES, low_confidence
from freshcast.recovery.method3 import Pre3
from freshcast.recovery.state import HistoryState
from freshcast.recovery.windows import FIRST_HOUR, TEST
from freshcast.storage.files import tmp_sibling
from freshcast.validation.runner import code_version

log = get_logger(__name__)
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
RANGE_METHODS = ("2", "3", "4")


class RecoveryNotAllowedError(RuntimeError):
    """The final Test run is missing or its gate failed."""


def out_dir(settings: Settings) -> Path:
    return settings.data_dir / "recovered" / settings.hf_revision


def _check_gate(settings: Settings) -> dict[str, Any]:
    path = record_path(settings)  # committed, so this also works in a fresh clone
    if not path.exists():
        raise RecoveryNotAllowedError("run `evaluate-recovery --window test --final` first")
    final = json.loads(path.read_text(encoding="utf-8"))
    if not final["gate"]["passed"]:
        raise RecoveryNotAllowedError("method 3 did not beat method 2 in both tests: not run")
    return {"commit": final["commit"], "run_at_utc": final["run_at_utc"], "gate": final["gate"]}


def _day_cases(cube: Cube, d: int, s: I64) -> Cases:
    sales = cube.sales[s, d, :]
    flagged = cube.stockout[s, d, :]
    return Cases(
        name="real",
        series=s,
        day=np.full(len(s), d, dtype=np.int64),
        true=sales,
        observed=sales,  # flagged hours keep their real (lower-bound) sales
        unavailable=flagged,
        scored=flagged.copy(),
    )


def _write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_sibling(path)
    pq.write_table(table, tmp)
    tmp.replace(path)


class _Totals:
    """Sums of observed and unmet demand by method and group, filled day by day."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, dict[str, float]]] = {}

    def add(self, group: str, keys: npt.NDArray[Any], values: dict[str, F64]) -> None:
        g = self.data.setdefault(group, {})
        uniq, inv = np.unique(keys, return_inverse=True)
        for name, v in values.items():
            sums = np.bincount(inv, weights=v, minlength=len(uniq))
            for k, x in zip(uniq.tolist(), sums.tolist(), strict=True):
                g.setdefault(str(k), {}).setdefault(name, 0.0)
                g[str(k)][name] += float(x)


def run_recover(  # noqa: PLR0915  (one pass with checks and totals)
    settings: Settings,
    series_sample: int | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    gate = _check_gate(settings)
    started = time.perf_counter()
    with peak_rss() as get_peak:
        db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
        try:
            cube = load_cube(db, sample_series(db, series_sample))
        finally:
            db.close()
        if max(cube.dates) > TEST[1]:
            raise ValueError(f"dates after the train end {TEST[1]}: eval must never be read")
        n_s, n_d, _ = cube.sales.shape
        hist = history_means(cube, keep_days=set(range(n_d)))
        mpath = model_path(settings)
        model = lgbm.load(mpath) if mpath.exists() else None
        k, kappa, c = float(M3_FROZEN["k"]), float(M3_FROZEN["kappa"]), float(M3_FROZEN["c"])

        totals = _Totals()
        checks = {"instock_hours_changed": 0, "below_observed": 0, "hours_checked": 0}
        not_recovered = {"possibly_not_on_sale": 0, "no_history": 0}
        daily: dict[str, list[Any]] = {
            k_: []
            for k_ in (
                "series_id",
                "dt",
                "category",
                "flagged_hours",
                "first_hidden_hour",
                "observed_total",
                "observed_flagged",
                "recovered_total",
                "lo80",
                "hi80",
                "unmet_m2",
                "unmet_m3",
                "unmet_m4",
                "recovered",
                "reason",
                *(f"low_conf_{x}" for x in (*LABELS, "any")),
            )
        }
        hourly: dict[str, list[Any]] = {x: [] for x in ("series_id", "dt", "hour", "obs", "rec")}
        state = HistoryState(cube)
        stockout_days = 0
        for d in range(n_d):
            flagged_any = cube.stockout[:, d, :].any(axis=1)
            nos = cube.nos[:, d]
            stockout_days += int(flagged_any.sum())
            not_recovered["possibly_not_on_sale"] += int((flagged_any & nos).sum())
            s = np.nonzero(flagged_any & ~nos)[0].astype(np.int64)
            if len(s):
                cases = _day_cases(cube, d, s)
                st = state.day_stats(d, k, str(M3_FROZEN["version"]))
                pre = Pre3(level=st.level[s], profile=st.profile[s].astype(np.float32))
                est = method3.estimate(cases, pre, kappa, c)
                u, obs = cases.unavailable, cases.observed
                checks["instock_hours_changed"] += int((est.hourly[~u] != obs[~u]).sum())
                checks["below_observed"] += int((est.hourly < obs - 1e-12).sum())
                checks["hours_checked"] += int(u.size)
                unmet3 = ((est.hourly - obs) * u).sum(axis=1)
                raw2 = hist.hourly[d][s]
                unmet2 = ((np.maximum(obs, raw2) - obs) * u).sum(axis=1)
                unmet4 = np.full(len(s), np.nan)
                if model is not None:
                    st4 = state.day_stats(d, M4_K, "visible_share")
                    rows = lgbm.build_rows(
                        cube,
                        cases,
                        np.arange(len(s)),
                        d,
                        st4,
                        hist.hourly[d],
                        state.trailing_mean(d, 7),
                        state.trailing_mean(d, 28),
                    )
                    expected, _ = lgbm.predict_hourly(model, cases, rows)
                    unmet4 = ((np.maximum(obs, expected) - obs) * u).sum(axis=1)
                no_hist = st.level[s] <= 0
                not_recovered["no_history"] += int(no_hist.sum())
                first = u.argmax(axis=1).astype(np.int64)
                cat = cube.category[s]
                lab = low_confidence(cat, first, np.full(len(s), d, dtype=np.int64))
                obs_flag = (obs * u).sum(axis=1)
                ok = ~no_hist
                vals = {
                    "observed_flagged": obs_flag[ok],
                    "unmet_m2": unmet2[ok],
                    "unmet_m3": unmet3[ok],
                    "unmet_m4": np.nan_to_num(unmet4[ok]),
                    "series_days": np.ones(int(ok.sum())),
                }
                totals.add("category", cat[ok], vals)
                totals.add(
                    "label",
                    np.array(
                        ["low_confidence" if x else "normal" for x in lab["any"][ok]], dtype=object
                    ),
                    vals,
                )
                for name in LABELS:
                    totals.add(f"label_{name}", lab[name][ok], vals)
                hi_, hh = np.nonzero(u[ok])
                rows_ok = np.nonzero(ok)[0][hi_]
                totals.add(
                    "hour",
                    FIRST_HOUR + hh,
                    {
                        "observed_flagged": obs[rows_ok, hh],
                        "unmet_m3": est.hourly[rows_ok, hh] - obs[rows_ok, hh],
                        "flagged_hours": np.ones(len(hh)),
                    },
                )
                hourly["series_id"].append(cube.series_ids[s[rows_ok]])
                hourly["dt"].append(np.full(len(hh), cube.dates[d]))
                hourly["hour"].append((FIRST_HOUR + hh).astype(np.int8))
                hourly["obs"].append(obs[rows_ok, hh])
                hourly["rec"].append(est.hourly[rows_ok, hh])
                cols = {
                    "series_id": cube.series_ids[s],
                    "dt": np.full(len(s), cube.dates[d]),
                    "category": cat,
                    "flagged_hours": u.sum(axis=1),
                    "first_hidden_hour": FIRST_HOUR + first,
                    "observed_total": obs.sum(axis=1),
                    "observed_flagged": obs_flag,
                    "recovered_total": est.point,
                    "lo80": est.lo,
                    "hi80": est.hi,
                    "unmet_m2": unmet2,
                    "unmet_m3": unmet3,
                    "unmet_m4": unmet4,
                    "recovered": ok,
                    "reason": np.where(ok, "", "no_history"),
                    **{f"low_conf_{x}": lab[x] for x in (*LABELS, "any")},
                }
                for key, v in cols.items():
                    daily[key].append(v)
            state.advance(d)

        all_obs = float(cube.sales.sum())
        all_obs_non_nos = float((cube.sales * ~cube.nos[:, :, None]).sum())
        g = totals.data
        overall = {m: sum(v[f"unmet_m{m}"] for v in g["category"].values()) for m in RANGE_METHODS}
        obs_flag_total = sum(v["observed_flagged"] for v in g["category"].values())
        recovered_days = int(sum(v["series_days"] for v in g["category"].values()))
        stockout_obs = float(
            sum(float(np.sum(x)) for x in daily["observed_total"])
        )  # observed sales on all non-NOS stockout series-days
        out = out_dir(settings)
        _write_parquet(
            pa.table({k_: np.concatenate(v) for k_, v in hourly.items()}),
            out / "recovered_hourly.parquet",
        )
        _write_parquet(
            pa.table({k_: np.concatenate(v) for k_, v in daily.items()}),
            out / "recovered_daily.parquet",
        )
        peak = get_peak()
    pct = {
        m: {
            "of_all_observed_sales": overall[m] / all_obs if all_obs else None,
            "of_observed_sales_on_stockout_days": overall[m] / stockout_obs
            if stockout_obs
            else None,
        }
        for m in RANGE_METHODS
    }
    have = [m for m in RANGE_METHODS if m != "4" or model is not None]
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "method": "3",
        "method3_settings": M3_FROZEN,
        "final_gate": gate,
        "method4_model": mpath.as_posix() if model is not None else None,
        "n_series": n_s,
        "days": [str(cube.dates[0]), str(cube.dates[-1])],
        "observed_sales": {
            "all_modelled_hours": all_obs,
            "all_modelled_hours_non_nos": all_obs_non_nos,
            "stockout_series_days_non_nos": stockout_obs,
            "flagged_hours_recovered": obs_flag_total,
        },
        "unmet": {
            "total": overall,
            "pct": pct,
            "range_pct_of_all_observed": [
                min(overall[m] for m in have) / all_obs,
                max(overall[m] for m in have) / all_obs,
            ],
            "methods_in_range": have,
        },
        "series_days": {
            "with_any_flagged_modelled_hour": stockout_days,
            "recovered": recovered_days,
            "not_recovered": not_recovered,
        },
        "by": {grp: g[grp] for grp in g},
        "low_confidence_categories": sorted(LOW_CONFIDENCE_CATEGORIES),
        "checks": checks
        | {
            "passed": checks["instock_hours_changed"] == 0 and checks["below_observed"] == 0,
            "eval_read": False,
            "eval_note": "cube built from train-only ana_* views (rec_* SQL); dates end "
            f"{cube.dates[-1]} <= train end {TEST[1]}; a poisoned-eval test requires identical "
            "output",
        },
        "outputs": [
            (out / "recovered_hourly.parquet").as_posix(),
            (out / "recovered_daily.parquet").as_posix(),
        ],
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(peak),
    }
