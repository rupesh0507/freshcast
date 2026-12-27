"""`freshcast backtest-baselines`: Module 4 M4.2 (TRAIN only; ADR 0004). Baselines on all three
targets, scored on in-stock hours per fold and pooled, the best baseline, and the scoring-bias
test. Writes reports/forecast_baselines.{md,json}."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import fmt
from freshcast.analysis.db import AnalysisDB
from freshcast.config import Settings
from freshcast.forecast import backtest as bt
from freshcast.forecast.panel import B_RULES, build_arrays
from freshcast.forecast.run import _read_recovered
from freshcast.marts.build import peak_rss
from freshcast.recovery.cube import load_cube
from freshcast.recovery.evaluate import sample_series
from freshcast.recovery.windows import TEST
from freshcast.storage.files import atomic_write_text
from freshcast.validation.runner import code_version

BIAS_TEST_BASELINE = "ma7"  # fixed before results (ADR 0004 additions)


def arm_comparison(store: Any, fully: Any, x: dict[str, Any], y: dict[str, Any]) -> dict[str, Any]:
    """Pinball(x) - pinball(y) on the same rows: overall, fully in-stock and partial days.
    'clear' only if fully in-stock and partial days agree in direction (ADR 0004 additions)."""
    out: dict[str, Any] = {}
    for g, m in bt.group_masks(fully).items():
        out[g] = bt.paired_pinball_diff(
            store[m], {k: v[m] for k, v in x.items()}, {k: v[m] for k, v in y.items()}
        )
    same = np.sign(out["fully_in_stock"]["value"]) == np.sign(out["partial"]["value"])
    out["wording"] = "clear" if same else "inconclusive"
    return out


def model_names() -> list[str]:
    return [f"{k}_{a}" for k in bt.BASELINES for a in bt.ARMS]


def run_baselines(  # noqa: PLR0915  (orchestration: one step per stage)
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
        panel = build_arrays(cube, _read_recovered(settings, cube.series_ids, cube.dates))
        targets = {"a": panel.target_a, "b": panel.target_b, "c": panel.target_c}
        day_of = {d: i for i, d in enumerate(cube.dates)}
        origins = {day_of[o]: role for o, role in bt.ORIGINS.items() if o in day_of}
        profiles = bt.origin_profiles(cube, list(origins))
        folds = [bt.make_fold(cube, panel, o, profiles[o], r) for o, r in sorted(origins.items())]
        compare = [f for f in folds if f.role == "compare"]

        scores: dict[str, list[dict[str, Any]]] = {}
        per_fold: dict[str, list[dict[str, Any]]] = {}
        for name in model_names():
            kind, arm = name.rsplit("_", 1)
            scores[name] = []
            per_fold[name] = []
            for fold in folds:
                q = bt.forecast_rows(fold, targets[arm], kind)
                sc = bt.row_scores(fold.truth, q, fold.share)
                scores[name].append(sc)
                per_fold[name].append(
                    {
                        "origin": str(fold.origin_date),
                        "role": fold.role,
                        **{
                            g: bt.summarise(fold.store, sc, m)
                            for g, m in bt.group_masks(fold.fully).items()
                        },
                    }
                )

        c_idx = [i for i, f in enumerate(folds) if f.role == "compare"]
        store_p = np.concatenate([folds[i].store for i in c_idx])
        fully_p = np.concatenate([folds[i].fully for i in c_idx])
        rule_p = np.concatenate([folds[i].b_rule for i in c_idx])

        def pooled_sc(name: str) -> dict[str, Any]:
            return {k: np.concatenate([scores[name][i][k] for i in c_idx]) for k in scores[name][0]}

        pooled: dict[str, Any] = {}
        for name in model_names():
            sc = pooled_sc(name)
            pooled[name] = {
                g: bt.summarise(store_p, sc, m) for g, m in bt.group_masks(fully_p).items()
            }
            pooled[name]["partial_by_b_rule"] = {
                B_RULES[r]: bt.summarise(store_p, sc, ~fully_p & (rule_p == r), with_ci=False)
                for r in range(3)
            }
        best = min(model_names(), key=lambda n: pooled[n]["overall"]["pinball"]["value"])
        best_sc = pooled_sc(best)
        vs_best: dict[str, Any] = {}
        for name in model_names():
            if name == best:
                continue
            fold_wins = 0
            for i in c_idx:
                a = per_fold[name][i]["overall"]["pinball"]["value"]
                b = per_fold[best][i]["overall"]["pinball"]["value"]
                fold_wins += int(a < b)
            vs_best[name] = {
                "pooled_pinball_minus_best": bt.paired_pinball_diff(
                    store_p, pooled_sc(name), best_sc
                ),
                "folds_better_than_best": fold_wins,
            }
        arm_cmp: dict[str, Any] = {}
        for kind in bt.BASELINES:
            c_sc = pooled_sc(f"{kind}_c")
            arm_cmp[kind] = {
                f"c_vs_{o}": arm_comparison(store_p, fully_p, c_sc, pooled_sc(f"{kind}_{o}"))
                for o in ("a", "b")
            }
        bias = bt.bias_test(cube, compare, profiles, targets, BIAS_TEST_BASELINE)
        same_rows = {
            str(f.origin_date): {"rows": f.meta["rows"], "share_sum": float(f.share.sum())}
            for f in folds
        }
        peak = get_peak()
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "n_series": len(cube.series_ids),
        "folds": [
            {
                "origin": str(f.origin_date),
                "role": f.role,
                "forecast_days": (
                    f"{cube.dates[f.origin + 1]} to {cube.dates[f.origin + f.meta['days']]}"
                ),
                "rows": f.meta["rows"],
                "fully_in_stock_rows": int(f.fully.sum()),
                "partial_rows": int((~f.fully).sum()),
            }
            for f in folds
        ],
        "models": model_names(),
        "per_fold": per_fold,
        "pooled_compare": pooled,
        "best_baseline": best,
        "arm_comparisons": arm_cmp,
        "vs_best": vs_best,
        "bias_test": bias,
        "scored_rows_and_shares": same_rows,
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "peak_rss_mb": round(peak),
    }


def _e(d: dict[str, Any] | None, pct: bool = True) -> str:
    if not d or d.get("value") is None:
        return "n/a"
    return (
        fmt.est(d, as_pct=pct)
        if "ci95_lo" in d
        else (fmt.pct(d["value"]) if pct else fmt.num(d["value"], 4))
    )


def _v(d: dict[str, Any] | None) -> str:
    return fmt.pct(d["value"], 2) if d and d.get("value") is not None else "n/a"


def render(p: dict[str, Any]) -> str:
    pc, best = p["pooled_compare"], p["best_baseline"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    order = sorted(p["models"], key=lambda n: pc[n]["overall"]["pinball"]["value"])
    pooled_rows = [
        [
            n + (" **(best)**" if n == best else ""),
            _e(pc[n]["overall"]["pinball"]),
            _v(pc[n]["fully_in_stock"]["pinball"]),
            _v(pc[n]["partial"]["pinball"]),
            _e(pc[n]["overall"]["wape"]),
            _e(pc[n]["overall"]["bias"]),
            _e(pc[n]["fully_in_stock"]["coverage80"]),
            _v(pc[n]["partial"]["coverage80"]),
        ]
        for n in order
    ]
    fold_rows = []
    for n in order:
        for f in p["per_fold"][n]:
            fold_rows.append(
                [
                    n,
                    f["origin"] + (" (tuning)" if f["role"] == "tune" else ""),
                    _v(f["overall"]["pinball"]),
                    _v(f["fully_in_stock"]["pinball"]),
                    _v(f["partial"]["pinball"]),
                    _v(f["overall"]["wape"]),
                    _v(f["overall"]["bias"]),
                    _v(f["fully_in_stock"]["coverage80"]),
                    _v(f["partial"]["coverage80"]),
                ]
            )
    vb = [
        [
            n,
            _e(p["vs_best"][n]["pooled_pinball_minus_best"]),
            f"{p['vs_best'][n]['folds_better_than_best']} of 3",
        ]
        for n in order
        if n != best
    ]
    rule_rows = [
        [
            n,
            r,
            f"{pc[n]['partial_by_b_rule'][r]['rows']:,}",
            _v(pc[n]["partial_by_b_rule"][r].get("pinball")),
            _v(pc[n]["partial_by_b_rule"][r].get("bias")),
        ]
        for n in order
        for r in ("share", "level", "observed")
    ]
    arm_rows = [
        [
            k,
            f"c vs {o}",
            _e(p["arm_comparisons"][k][f"c_vs_{o}"]["overall"]),
            _e(p["arm_comparisons"][k][f"c_vs_{o}"]["fully_in_stock"]),
            _e(p["arm_comparisons"][k][f"c_vs_{o}"]["partial"]),
            p["arm_comparisons"][k][f"c_vs_{o}"]["wording"],
        ]
        for k in ("ma7", "ma28", "snaive")
        for o in ("a", "b")
    ]
    bias_rows = [[n, _v(pc[n]["overall"]["bias_p50"]), _v(pc[n]["overall"]["bias"])] for n in order]
    b = p["bias_test"]
    fold_info = [
        [
            f["origin"],
            f["role"],
            f["forecast_days"],
            f"{f['rows']:,}",
            f"{f['fully_in_stock_rows']:,}",
            f"{f['partial_rows']:,}",
        ]
        for f in p["folds"]
    ]
    return "\n".join(
        [
            "# Module 4 M4.2: baselines on all three targets (TRAIN only)",
            "",
            f"Code `{p['code']['commit'][:7]}`{dirty}. Series {p['n_series']:,}. Rules: ADR 0004. "
            "Truth = observed sales in in-stock hours; forecasts scaled by the in-stock share "
            "known at the origin. Pinball = quantile loss over 10/50/90 / (3 x truth). "
            "Arms: a raw, b simple fix, c recovered. Eval was not read.",
            "",
            *fmt.table(
                ["origin", "role", "forecast days", "rows", "fully in stock", "partial"], fold_info
            ),
            "",
            f"## Pooled over the comparison folds (4, 11, 18 June); best baseline: **{best}**",
            "",
            "The 28 May tuning fold is not pooled. Coverage rule (75-85%) applies to fully "
            "in-stock days only; partial-day coverage is reported, and scaled quantiles are too "
            "narrow there.",
            "",
            *fmt.table(
                [
                    "baseline",
                    "pinball overall",
                    "pinball fully",
                    "pinball partial",
                    "WAPE (P50)",
                    "bias (mean)",
                    "80% cov. fully in stock",
                    "80% cov. partial",
                ],
                pooled_rows,
            ),
            "",
            "Pooled pinball difference vs the best baseline (paired, stores resampled):",
            "",
            *fmt.table(["baseline", "pinball minus best", "folds better than best"], vb),
            "",
            "## Every fold",
            "",
            *fmt.table(
                [
                    "baseline",
                    "origin",
                    "pinball",
                    "pinball fully",
                    "pinball partial",
                    "WAPE",
                    "bias",
                    "cov. fully",
                    "cov. partial",
                ],
                fold_rows,
            ),
            "",
            "## Partial days by arm b's rule on the scored day (pooled, reporting only)",
            "",
            *fmt.table(["baseline", "b rule", "rows", "pinball", "bias"], rule_rows),
            "",
            "## Arms compared within each baseline (pooled, paired, stores resampled)",
            "",
            "Pinball(c) - pinball(other) on the same rows; below 0 favours c. A result is "
            "'clear' only if fully in-stock and partial days agree in direction, otherwise "
            "'inconclusive' (ADR 0004). Fully in-stock days are quieter than average, which "
            "favours a lower forecast (raw sales, arm a); partial days favour arm b, which is "
            "built with the same in-stock share used in scoring.",
            "",
            *fmt.table(
                ["baseline", "comparison", "overall", "fully in stock", "partial", "wording"],
                arm_rows,
            ),
            "",
            "Bias uses the mean forecast (ADR 0004). For these baselines the mean forecast is "
            "their point forecast, which is also their P50, so bias is unchanged: old (P50) vs "
            "new (mean) below.",
            "",
            *fmt.table(["baseline", "bias old (P50)", "bias new (mean)"], bias_rows),
            "",
            f"## Scoring-bias test ({b['baseline']}, {b['rows']:,} fully in-stock rows with a real "
            "stockout pattern copied on)",
            "",
            "Shift = pinball on the masked in-stock hours - pinball on the full-day truth. The "
            "claim 'remaining bias favours arm a' holds vs an arm if shift(a) - shift(arm) has a "
            "CI below 0.",
            "",
            *fmt.table(["arm", "shift"], [[a, _e(b["shift"][a])] for a in ("a", "b", "c")]),
            "",
            *fmt.table(
                ["comparison", "shift(a) - shift(other)", "claim holds"],
                [
                    [
                        f"a vs {o}",
                        _e(b[f"a_minus_{o}"]),
                        "yes" if b[f"a_minus_{o}"]["claim_holds"] else "no (assumption)",
                    ]
                    for o in ("b", "c")
                ],
            ),
            "",
            "Limit: this test uses fully in-stock (quieter) days.",
            "",
            f"Run time {p['runtime_seconds']} s; peak RSS {p['peak_rss_mb']:,} MB.",
            "",
        ]
    )


def write(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    js, md = reports_dir / "forecast_baselines.json", reports_dir / "forecast_baselines.md"
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(md, render(payload))
    return [md, js]
