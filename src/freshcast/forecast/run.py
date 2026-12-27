"""`freshcast build-panel`: Module 4 M4.1 (TRAIN only). Writes the daily panel and the trend check.

Needs Module 3's recovered output (`freshcast recover`). Reads train-only `ana_*` views; never
eval. Outputs: data/forecast/<rev>/daily_panel.parquet, reports/forecast_panel.{md,json}.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from freshcast.analysis import fmt
from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.forecast.panel import B_RULES, LOW_CONF_COLUMNS, MIN_SHARE, build_arrays, summary
from freshcast.forecast.trend import weekly_trend
from freshcast.marts.build import peak_rss
from freshcast.recovery.cube import load_cube
from freshcast.recovery.evaluate import sample_series
from freshcast.recovery.recover import out_dir as recovered_dir
from freshcast.recovery.windows import TEST
from freshcast.storage.files import atomic_write_text, tmp_sibling
from freshcast.validation.runner import code_version


def panel_path(settings: Settings) -> Path:
    return settings.data_dir / "forecast" / settings.hf_revision / "daily_panel.parquet"


def _read_recovered(settings: Settings, series_ids: np.ndarray, dates: list[Any]) -> dict[str, Any]:
    path = recovered_dir(settings) / "recovered_daily.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `freshcast recover` first")
    cols = ["series_id", "dt", "recovered_total", "recovered", *LOW_CONF_COLUMNS]
    t = pq.read_table(path, columns=cols)
    sid = t.column("series_id").to_numpy()
    keep = np.isin(sid, series_ids)
    day_of = {d: i for i, d in enumerate(dates)}
    dts = t.column("dt").to_pylist()
    out: dict[str, Any] = {
        "series_index": np.searchsorted(series_ids, sid[keep]),
        "day": np.array([day_of[d] for d, k in zip(dts, keep, strict=True) if k], dtype=np.int64),
    }
    for c in cols[2:]:
        out[c] = t.column(c).to_numpy(zero_copy_only=False)[keep]
    return out


def run_panel(
    settings: Settings,
    series_sample: int | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    started = time.perf_counter()
    with peak_rss() as get_peak:
        db = AnalysisDB(settings.marts_db, settings.duckdb_memory_limit, settings.duckdb_threads)
        try:
            cube = load_cube(db, sample_series(db, series_sample))
        finally:
            db.close()
        if max(cube.dates) > TEST[1]:
            raise ValueError(f"dates after the train end {TEST[1]}: eval must never be read")
        rec = _read_recovered(settings, cube.series_ids, cube.dates)
        p = build_arrays(cube, rec)
        n_s, n_d = p.share.shape
        flat = {
            "series_id": np.repeat(cube.series_ids, n_d),
            "store_id": np.repeat(cube.store, n_d),
            "category": np.repeat(cube.category, n_d),
            "dt": np.tile(np.array(cube.dates, dtype="datetime64[D]"), n_s),
            "holiday": np.tile(cube.day_type, n_s),
            "discount_code": cube.discount.ravel(),
            "activity": cube.activity.ravel(),
            "nos": p.nos.ravel(),
            "fully_in_stock": p.fully_in_stock.ravel(),
            "n_instock_hours": p.n_instock.ravel().astype(np.int8),
            "observed": p.observed.ravel(),
            "instock_sales": p.instock_sales.ravel(),
            "share_asof": p.share.ravel(),
            "level_asof": p.level.ravel(),
            "target_a": p.target_a.ravel(),
            "target_b": p.target_b.ravel(),
            "target_c": p.target_c.ravel(),
            "b_rule": np.array(B_RULES)[p.b_rule.ravel()],
            "recovered": p.recovered.ravel(),
            **{c: m.ravel() for c, m in p.low_conf.items()},
        }
        path = panel_path(settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tmp_sibling(path)
        pq.write_table(pa.table(flat), tmp)
        tmp.replace(path)
        del flat
        trend = weekly_trend(p, cube.dates, cube.store, cube.day_type.tolist())
        peak = get_peak()
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "n_series": n_s,
        "days": [str(cube.dates[0]), str(cube.dates[-1])],
        "min_share": MIN_SHARE,
        "panel": summary(p),
        "trend": trend,
        "output": path.as_posix(),
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(peak),
    }


def _ix(d: dict[str, Any]) -> str:
    return fmt.est(d, digits=3)


def render(p: dict[str, Any]) -> str:
    s, t = p["panel"], p["trend"]
    tot, ratio, ch = s["target_totals"], s["ratio_to_raw"], s["checks"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    tot_rows = [
        [g, f"{v['a']:,.1f}", f"{v['b']:,.1f}", f"{v['c']:,.1f}",
         fmt.num(ratio[g]["b"], 3), fmt.num(ratio[g]["c"], 3)]
        for g, v in tot.items()
    ]  # fmt: skip
    week_rows = [
        [w["week_start"], w["days"], f"{w['series_days']:,}", fmt.pct(w["holiday_share"], 0),
         fmt.pct(w["stockout_day_share"], 1), _ix(w["implied_index"]),
         _ix(w["fully_in_stock_index"])]
        for w in t["weeks"]
    ]  # fmt: skip
    jm = t["june_vs_may"]
    return "\n".join(
        [
            "# Module 4 M4.1: daily panel and June trend check (TRAIN only)",
            "",
            f"Code `{p['code']['commit'][:7]}`{dirty}. Series {p['n_series']:,}, days "
            f"{p['days'][0]} to {p['days'][1]}. Rules: ADR 0004. Sales are normalised.",
            "",
            "## Panel",
            "",
            f"- Series-days {s['series_days']:,}; NOS (no target) {s['nos_series_days']:,}; "
            f"fully in stock {s['fully_in_stock_series_days']:,}; partial "
            f"{s['partial_series_days']:,}; recovered by Module 3 {s['recovered_series_days']:,} "
            f"(low confidence {s['low_conf_series_days']:,}).",
            f"- Target b rule used (min share {p['min_share']}): "
            + ", ".join(f"{k} {v:,}" for k, v in s["b_rule_counts"].items())
            + ".",
            "",
            *fmt.table(
                [
                    "rows",
                    "target a (raw)",
                    "target b (simple fix)",
                    "target c (recovered)",
                    "b / a",
                    "c / a",
                ],
                tot_rows,
            ),
            "",
            f"Checks: b below observed {ch['b_below_observed']:,}; c below observed "
            f"{ch['c_below_observed']:,}; fully in-stock days where b differs from a "
            f"{ch['fully_in_stock_b_differs_from_a']:,}, where c differs from a "
            f"{ch['fully_in_stock_c_differs_from_a']:,} (all must be 0).",
            "",
            "## Did demand rise in June? (in-stock hours only)",
            "",
            "Implied demand = in-stock sales / expected in-stock share (as-of profile). Index = "
            f"week vs the base week {t['base_week']} (95% CI, store bootstrap); rows with share "
            f">= {t['min_share']} and day >= 14 ({t['rows']:,} series-days).",
            "",
            f"**June vs May, implied demand: {_ix(jm['implied'])}**; fully in-stock days only: "
            f"{_ix(jm['fully_in_stock_only'])} (June = {jm['june_days']}).",
            "",
            *fmt.table(
                [
                    "week of",
                    "days",
                    "series-days",
                    "holiday share",
                    "days with a stockout",
                    "implied index",
                    "fully in-stock index",
                ],
                week_rows,
            ),
            "",
            "Limits: the as-of profile is built from earlier days and the holiday mix differs "
            "by week; fully in-stock days are quieter days, so their index is a check only.",
            "",
            f"Output: {p['output']}. Run time {p['runtime_seconds']} s; peak RSS "
            f"{p['peak_rss_mb']:,} MB.",
            "",
        ]
    )


def write(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    js, md = reports_dir / "forecast_panel.json", reports_dir / "forecast_panel.md"
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(md, render(payload))
    return [md, js]
