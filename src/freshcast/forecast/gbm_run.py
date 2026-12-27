"""`freshcast backtest-lgbm`: Module 4 M4.3 (TRAIN only; ADR 0004). LightGBM on arms a, b, c,
the secondary arm (c with recovered lags) and the discount/activity sensitivity run, compared
with the best baseline ma7_c. Writes reports/forecast_lgbm.{md,json}."""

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
from freshcast.forecast import gbm
from freshcast.forecast.baselines import arm_comparison
from freshcast.forecast.panel import B_RULES, build_arrays
from freshcast.forecast.run import _read_recovered
from freshcast.marts.build import peak_rss
from freshcast.recovery.cube import load_cube
from freshcast.recovery.evaluate import sample_series
from freshcast.recovery.windows import TEST
from freshcast.storage.files import atomic_write_text
from freshcast.validation.runner import code_version

BEST_BASELINE = "ma7_c"  # M4.2, accepted
BIAS_MAX = 0.05
COVERAGE = (0.75, 0.85)
ARMS = ("a", "b", "c")
CONFIGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "lgbm_a": ("a", gbm.FEATURES),
    "lgbm_b": ("b", gbm.FEATURES),
    "lgbm_c": ("c", gbm.FEATURES),
    "lgbm_c_reclags": ("c", gbm.FEATURES + gbm.RECOVERED_FEATURES),  # secondary, not a candidate
    "lgbm_c_no_disc": ("c", tuple(f for f in gbm.FEATURES if f not in gbm.SENSITIVITY_DROP)),
}
LEVEL_RULE = B_RULES.index("level")


def _train_rows(inp: gbm.Inputs, targets: dict[str, Any], o: int, names: tuple[str, ...]) -> Any:
    """X shared by every arm, plus one label per arm; rows kept only where all arms have a
    label (NOS label days are dropped for every arm alike)."""
    xs: list[Any] = []
    ys: dict[str, list[Any]] = {a: [] for a in targets}
    lds: list[Any] = []
    n_s = inp.raw.shape[0]
    for lag in gbm.PSEUDO_LAGS:
        op = o - lag
        Xo, level = gbm.features_at(inp, op, names)
        f = op + np.tile(np.arange(1, gbm.HORIZON + 1), n_s)
        s = np.repeat(np.arange(n_s), gbm.HORIZON)
        lab = {a: t[s, f] / level[s] for a, t in targets.items()}
        ok = np.logical_and.reduce([np.isfinite(v) for v in lab.values()])
        xs.append(Xo[ok])
        lds.append(f[ok])
        for a in targets:
            ys[a].append(lab[a][ok])
    return np.concatenate(xs), {a: np.concatenate(v) for a, v in ys.items()}, np.concatenate(lds)


def _flat_rows(fold: bt.Fold) -> Any:
    return fold.series * gbm.HORIZON + (fold.day - fold.origin - 1)


def _pinball(fold: bt.Fold, q: Any) -> float:
    sc = bt.row_scores(fold.truth, q, fold.share)
    return float(sc["pin"].sum() / sc["y3"].sum())


def run_lgbm(  # noqa: PLR0912, PLR0915  (orchestration: one step per stage)
    settings: Settings,
    series_sample: int | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    started = time.perf_counter()
    timings: dict[str, float] = {}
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
        inp = gbm.inputs(cube, panel)
        day_of = {d: i for i, d in enumerate(cube.dates)}
        origins = {day_of[o]: r for o, r in bt.ORIGINS.items() if o in day_of}
        profiles = bt.origin_profiles(cube, list(origins))
        folds = [bt.make_fold(cube, panel, o, profiles[o], r) for o, r in sorted(origins.items())]
        tune_fold = next(f for f in folds if f.role == "tune")
        compare = [f for f in folds if f.role == "compare"]

        # ---- search on the 28 May fold only (12 settings) ----
        t0 = time.perf_counter()
        X, ys, label_days = _train_rows(inp, targets, tune_fold.origin, gbm.FEATURES)
        label_check = {str(tune_fold.origin_date): int(label_days.max()) <= tune_fold.origin}
        Xp, lv = gbm.features_at(inp, tune_fold.origin, gbm.FEATURES)
        rows = _flat_rows(tune_fold)
        search: list[dict[str, Any]] = []
        for leaves, min_leaf in gbm.GRID:
            per_trees: dict[int, list[float]] = {t: [] for t in gbm.TREES}
            for arm in ARMS:
                m = gbm.fit_arm(X, ys[arm], gbm.FEATURES, leaves, min_leaf, max(gbm.TREES), False)
                for t in gbm.TREES:
                    q, _, _ = gbm.predict(m, Xp, lv, rows, t)
                    per_trees[t].append(_pinball(tune_fold, q))
            for t, v in per_trees.items():
                search.append(
                    {"num_leaves": leaves, "min_data_in_leaf": min_leaf, "trees": t,
                     "pinball_by_arm": dict(zip(ARMS, v, strict=True)),
                     "mean_pinball": float(np.mean(v))}
                )  # fmt: skip
        chosen = min(search, key=lambda s: s["mean_pinball"])
        timings["search"] = round(time.perf_counter() - t0, 1)
        del X, ys

        # ---- comparison folds ----
        t0 = time.perf_counter()
        scores: dict[str, list[dict[str, Any]]] = {n: [] for n in [*CONFIGS, BEST_BASELINE]}
        crossed: dict[str, int] = dict.fromkeys(CONFIGS, 0)
        gains: dict[str, list[float]] = {}
        train_sec: dict[str, float] = dict.fromkeys(CONFIGS, 0.0)
        for fold in compare:
            rows = _flat_rows(fold)
            scores[BEST_BASELINE].append(
                bt.row_scores(fold.truth, bt.forecast_rows(fold, panel.target_c, "ma7"), fold.share)
            )
            by_names: dict[tuple[str, ...], Any] = {}
            for name, (arm, names) in CONFIGS.items():
                if names not in by_names:
                    X, ys, label_days = _train_rows(inp, targets, fold.origin, names)
                    label_check[str(fold.origin_date)] = int(label_days.max()) <= fold.origin
                    by_names = {names: (X, ys, *gbm.features_at(inp, fold.origin, names))}
                X, ys, Xp, lv = by_names[names]
                m = gbm.fit_arm(X, ys[arm], names, chosen["num_leaves"],
                                chosen["min_data_in_leaf"], chosen["trees"])  # fmt: skip
                train_sec[name] += m.seconds
                q, mean, n_cross = gbm.predict(m, Xp, lv, rows)
                crossed[name] += n_cross
                scores[name].append(bt.row_scores(fold.truth, q, fold.share, mean))
                if name == "lgbm_c":
                    for feat, gv in m.gain.items():
                        gains.setdefault(feat, []).append(gv)
            by_names = {}
        timings["compare_folds"] = round(time.perf_counter() - t0, 1)

        # ---- summaries ----
        store_p = np.concatenate([f.store for f in compare])
        fully_p = np.concatenate([f.fully for f in compare])
        rule_p = np.concatenate([f.b_rule for f in compare])
        hol_p = np.concatenate([cube.day_type[f.day] for f in compare]).astype(int)

        def pooled_sc(n: str) -> dict[str, Any]:
            return {k: np.concatenate([s[k] for s in scores[n]]) for k in scores[n][0]}

        models = [*CONFIGS, BEST_BASELINE]
        per_fold: dict[str, list[dict[str, Any]]] = {
            n: [
                {"origin": str(f.origin_date), **{g: bt.summarise(f.store, scores[n][i], m)
                 for g, m in bt.group_masks(f.fully).items()}}
                for i, f in enumerate(compare)
            ]
            for n in models
        }  # fmt: skip
        pooled = {}
        for n in models:
            sc = pooled_sc(n)
            pooled[n] = {
                g: bt.summarise(store_p, sc, m) for g, m in bt.group_masks(fully_p).items()
            }
            pooled[n]["level_rule_partial"] = bt.summarise(
                store_p, sc, ~fully_p & (rule_p == LEVEL_RULE), with_ci=False
            )

        def fold_wins(x: str, y: str) -> int:
            return sum(
                per_fold[x][i]["overall"]["pinball"]["value"]
                < per_fold[y][i]["overall"]["pinball"]["value"]
                for i in range(len(compare))
            )

        def compare_pair(x: str, y: str) -> dict[str, Any]:
            sx, sy = pooled_sc(x), pooled_sc(y)
            out = arm_comparison(store_p, fully_p, sx, sy)
            out["per_fold"] = [
                bt.paired_pinball_diff(f.store, scores[x][i], scores[y][i])
                for i, f in enumerate(compare)
            ]
            out["per_day_type"] = {
                str(t): bt.paired_pinball_diff(
                    store_p[hol_p == t],
                    {k: v[hol_p == t] for k, v in sx.items()},
                    {k: v[hol_p == t] for k, v in sy.items()},
                )
                for t in (0, 1)
                if (hol_p == t).any()
            }
            out["folds_better"] = fold_wins(x, y)
            out["win"] = bool(out["overall"]["ci95_hi"] < 0 and out["folds_better"] >= 2)
            return out

        vs_best = {n: compare_pair(n, BEST_BASELINE) for n in CONFIGS}
        arms_cmp = {
            "c_vs_a": compare_pair("lgbm_c", "lgbm_a"),
            "c_vs_b": compare_pair("lgbm_c", "lgbm_b"),
            "b_vs_a": compare_pair("lgbm_b", "lgbm_a"),
            "reclags_vs_c": compare_pair("lgbm_c_reclags", "lgbm_c"),
            "no_disc_vs_c": compare_pair("lgbm_c_no_disc", "lgbm_c"),
        }
        win = {"c>a": arms_cmp["c_vs_a"]["win"], "c>b": arms_cmp["c_vs_b"]["win"],
               "b>a": arms_cmp["b_vs_a"]["win"]}  # fmt: skip
        if not (win["b>a"] or win["c>a"]):
            target = "a"
        elif not win["c>b"]:
            target = "b"
        else:
            target = "c"
        cand = f"lgbm_{target}"
        checks = {
            "wins_vs_best_baseline": vs_best[cand]["win"],
            "bias_within_5pct": abs(pooled[cand]["overall"]["bias"]["value"]) <= BIAS_MAX,
            "coverage_fully_75_85": COVERAGE[0]
            <= pooled[cand]["fully_in_stock"]["coverage80"]["value"]
            <= COVERAGE[1],
        }
        if all(checks.values()):
            status = f"LightGBM on arm {target} passes every rule (TiDE still to come in M4.4)"
            provisional = cand
        elif checks["wins_vs_best_baseline"]:
            status = (f"LightGBM on arm {target} wins against {BEST_BASELINE} but misses "
                      f"{[k for k, v in checks.items() if not v]}: fallback keeps it")  # fmt: skip
            provisional = cand
        else:
            status = f"nothing beats {BEST_BASELINE}: fallback uses the best baseline"
            provisional = BEST_BASELINE
        peak = get_peak()
    top = sorted(((k, float(np.mean(v))) for k, v in gains.items()), key=lambda kv: -kv[1])
    return {
        "run_at_utc": now().isoformat(),
        "code": code_version().model_dump(),
        "dataset_revision": settings.hf_revision,
        "n_series": len(cube.series_ids),
        "search": search,
        "chosen_setting": chosen,
        "tuning_fold_pinball_chosen": chosen["pinball_by_arm"],
        "label_days_end_on_or_before_origin": label_check,
        "per_fold": per_fold,
        "pooled_compare": pooled,
        "vs_best_baseline": vs_best,
        "arm_comparisons": arms_cmp,
        "target_wins": win,
        "chosen_target": target,
        "candidate": cand,
        "candidate_checks": checks,
        "status": status,
        "provisional_selection": provisional,
        "quantile_crossings_fixed": crossed,
        "scored_rows": len(store_p),
        "top_features_lgbm_c_p50": top[:12],
        "train_seconds": {k: round(v, 1) for k, v in train_sec.items()},
        "runtime_seconds": timings | {"total": round(time.perf_counter() - started, 1)},
        "peak_rss_mb": round(peak),
    }


def _e(d: dict[str, Any] | None) -> str:
    if not d or d.get("value") is None:
        return "n/a"
    return fmt.est(d, as_pct=True) if "ci95_lo" in d else fmt.pct(d["value"])


def _v(d: dict[str, Any] | None) -> str:
    return fmt.pct(d["value"], 2) if d and d.get("value") is not None else "n/a"


def render(p: dict[str, Any]) -> str:
    pc = p["pooled_compare"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    order = [*CONFIGS, BEST_BASELINE]
    main_rows = [
        [n, _e(pc[n]["overall"]["pinball"]), _v(pc[n]["fully_in_stock"]["pinball"]),
         _v(pc[n]["partial"]["pinball"]), _e(pc[n]["overall"]["wape"]),
         _e(pc[n]["overall"]["bias"]), _e(pc[n]["fully_in_stock"]["coverage80"]),
         _v(pc[n]["partial"]["coverage80"])]
        for n in order
    ]  # fmt: skip
    vb = p["vs_best_baseline"]
    vb_rows = [
        [n, _e(vb[n]["overall"]), *(_e(x) for x in vb[n]["per_fold"]),
         _e(vb[n]["per_day_type"].get("0")), _e(vb[n]["per_day_type"].get("1")),
         f"{vb[n]['folds_better']} of 3", "yes" if vb[n]["win"] else "no"]
        for n in CONFIGS
    ]  # fmt: skip
    ac = p["arm_comparisons"]
    ac_rows = [
        [k, _e(v["overall"]), _e(v["fully_in_stock"]), _e(v["partial"]), v["wording"],
         f"{v['folds_better']} of 3", "yes" if v["win"] else "no"]
        for k, v in ac.items()
    ]  # fmt: skip
    fold_rows = [
        [n, f["origin"], _v(f["overall"]["pinball"]), _v(f["fully_in_stock"]["pinball"]),
         _v(f["partial"]["pinball"]), _v(f["overall"]["wape"]), _v(f["overall"]["bias"]),
         _v(f["fully_in_stock"]["coverage80"]), _v(f["partial"]["coverage80"])]
        for n in order
        for f in p["per_fold"][n]
    ]  # fmt: skip
    lvl_rows = [
        [n, f"{pc[n]['level_rule_partial']['rows']:,}",
         _v(pc[n]["level_rule_partial"].get("pinball")),
         _v(pc[n]["level_rule_partial"].get("bias"))]
        for n in order
    ]  # fmt: skip
    search_rows = [
        [s["num_leaves"], s["min_data_in_leaf"], s["trees"],
         *(fmt.pct(s["pinball_by_arm"][a], 2) for a in ARMS), fmt.pct(s["mean_pinball"], 2)]
        for s in p["search"]
    ]  # fmt: skip
    ch = p["chosen_setting"]
    return "\n".join(
        [
            "# Module 4 M4.3: LightGBM on arms a, b, c (TRAIN only)",
            "",
            f"Code `{p['code']['commit'][:7]}`{dirty}. Series {p['n_series']:,}; "
            f"{p['scored_rows']:,} scored rows pooled over 4, 11, 18 June. Rules: ADR 0004. "
            "Truth = observed sales in in-stock hours; forecasts scaled by the in-stock share "
            "known at the origin. WAPE uses P50; bias uses the mean forecast. Eval was not read.",
            "",
            f"**{p['status']}.** Target rule picks arm **{p['chosen_target']}** "
            f"(wins: {p['target_wins']}). Provisional selection: **{p['provisional_selection']}**. "
            f"Candidate checks: {p['candidate_checks']}.",
            "",
            "## Pooled over the comparison folds",
            "",
            *fmt.table(
                [
                    "model",
                    "pinball overall",
                    "pinball fully",
                    "pinball partial",
                    "WAPE (P50)",
                    "bias (mean)",
                    "80% cov. fully",
                    "80% cov. partial",
                ],
                main_rows,
            ),
            "",
            f"## Each LightGBM arm vs {BEST_BASELINE} "
            "(pinball difference, paired; below 0 = better)",
            "",
            *fmt.table(
                [
                    "model",
                    "pooled",
                    "4 Jun",
                    "11 Jun",
                    "18 Jun",
                    "workdays",
                    "holidays",
                    "folds better",
                    "win",
                ],
                vb_rows,
            ),
            "",
            "## Arms compared (LightGBM; 'clear' only if fully in-stock and partial days agree)",
            "",
            "Fully in-stock days are quieter, which favours a lower forecast (arm a); partial "
            "days favour arm b (built with the same in-stock share used in scoring).",
            "",
            *fmt.table(
                [
                    "comparison",
                    "overall",
                    "fully in stock",
                    "partial",
                    "wording",
                    "folds better",
                    "win",
                ],
                ac_rows,
            ),
            "",
            "Secondary arm (c with recovered lags) and the discount/activity sensitivity run are "
            "reported only; they are not candidates.",
            "",
            "## Every fold",
            "",
            *fmt.table(
                [
                    "model",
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
            "## Partial days whose arm b rule was 'level' (reporting only; not tuned for)",
            "",
            *fmt.table(["model", "rows", "pinball", "bias"], lvl_rows),
            "",
            "## Search (28 May fold only; 12 settings fixed in ADR 0004)",
            "",
            f"Chosen: num_leaves {ch['num_leaves']}, min_data_in_leaf {ch['min_data_in_leaf']}, "
            f"{ch['trees']} trees (mean pinball {fmt.pct(ch['mean_pinball'], 2)}).",
            "",
            *fmt.table(
                [
                    "num_leaves",
                    "min_data_in_leaf",
                    "trees",
                    "pinball a",
                    "pinball b",
                    "pinball c",
                    "mean",
                ],
                search_rows,
            ),
            "",
            "## Checks and resources",
            "",
            "- Label days end on or before each origin: "
            f"{p['label_days_end_on_or_before_origin']}.",
            f"- Quantile rows put back in order: {p['quantile_crossings_fixed']} (of "
            f"{p['scored_rows']:,} rows per model).",
            "- Top features (lgbm_c P50 gain): "
            + ", ".join(f"{k} {v:.1%}" for k, v in p["top_features_lgbm_c_p50"])
            + ".",
            f"- Training seconds per model set: {p['train_seconds']}.",
            f"- Run time (s): {p['runtime_seconds']}; peak RSS {p['peak_rss_mb']:,} MB.",
            "",
        ]
    )


def write(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    js, md = reports_dir / "forecast_lgbm.json", reports_dir / "forecast_lgbm.md"
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(md, render(payload))
    return [md, js]
