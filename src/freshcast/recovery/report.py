"""Markdown + JSON for the demand-recovery evaluation (Tune)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from freshcast.analysis import fmt
from freshcast.storage.files import atomic_write_text

NAMES = {
    "1": "1 no recovery",
    "2": "2 cell average",
    "3": "3 profile x day factor",
    "3f": "3f full-days history (comparison)",
    "4": "4 LightGBM",
}


def _e(d: dict[str, Any] | None, pct: bool = True) -> str:
    if not d or "value" not in d or d["value"] is None:
        return "n/a"
    if "ci95_lo" not in d:
        return fmt.pct(d["value"]) if pct else fmt.num(d["value"], 3)
    return fmt.est(d, as_pct=pct)


def _v(d: dict[str, Any] | None) -> str:
    return fmt.pct(d["value"], 1) if d and d.get("value") is not None else "n/a"


def _status(m: str, t: dict[str, Any] | None) -> str:
    if m == "3f":
        return "comparison only"
    if not t:
        return ""
    return "all met" if t["all_met"] else "missed: " + ", ".join(t["missed"])


def _comparison(p: dict[str, Any]) -> list[str]:
    res, sel = p["results"], p["selection"]
    rows = []
    for m in ("1", "2", "3", "3f", "4"):
        if m not in res["A"]["methods"]:
            continue
        a, b = res["A"]["methods"][m]["overall"], res["B"]["methods"][m]["overall"]
        label = f"**{NAMES[m]} (selected)**" if m == sel["selected"] else NAMES[m]
        rows.append(
            [
                label,
                _e(a.get("wape")),
                _e(a.get("bias")),
                _e(a.get("coverage80")),
                _e(res["A"]["pairs"].get(f"{m}-2")),
                _e(b.get("wape")),
                _e(b.get("bias")),
                _e(b.get("coverage80")),
                _e(res["B"]["pairs"].get(f"{m}-2")),
                _status(m, sel["targets"].get(m)),
            ]
        )
    hdr = [
        "method",
        "A WAPE",
        "A bias",
        "A 80% coverage",
        "A WAPE minus method 2",
        "B WAPE",
        "B bias",
        "B 80% coverage",
        "B WAPE minus method 2",
        "targets",
    ]
    return fmt.table(hdr, rows)


def _by(p: dict[str, Any], test: str, group: str, methods: tuple[str, ...]) -> list[str]:
    res = p["results"][test]["methods"]
    groups = sorted(
        {g for m in methods if m in res for g in res[m]["by"].get(group, {})},
        key=lambda x: (len(x), x),
    )
    rows = []
    for g in groups:
        cells: list[Any] = []
        n = None
        for m in methods:
            s = res.get(m, {}).get("by", {}).get(group, {}).get(g, {})
            n = n or s.get("n_cases")
            cells += [_v(s.get("wape")), _v(s.get("bias"))]
        rows.append([g, f"{n or 0:,}", *cells])
    hdr = ["group", "cases"] + [f"{h} {m}" for m in methods for h in ("WAPE", "bias")]
    return fmt.table(hdr, rows)


def _sensitivity(p: dict[str, Any]) -> list[str]:
    res = p["results"]
    rows = []
    variants = (
        ("A", "main"),
        ("A30", "tighter stock ~30%"),
        ("A45", "tighter stock ~45%"),
        ("A28", "stock from trailing 28-day average"),
    )
    for name, label in variants:
        cnt = res[name]["counts"]
        share = (
            1 - cnt["never_ran_out"] / cnt["candidate_days"] if cnt.get("candidate_days") else None
        )
        row: list[Any] = [label, fmt.pct(share, 1), f"{cnt.get('test_cases', 0):,}"]
        for m in ("2", "3", "4"):
            o = res[name]["methods"].get(m, {}).get("overall", {})
            row += [_v(o.get("wape")), _v(o.get("bias"))]
        row.append(" > ".join(p["sensitivity_ranking"][name]))
        rows.append(row)
    hdr = [
        "variant",
        "run-out days (Tune)",
        "cases",
        "WAPE 2",
        "bias 2",
        "WAPE 3",
        "bias 3",
        "WAPE 4",
        "bias 4",
        "WAPE ranking (best first)",
    ]
    same = all(r == p["sensitivity_ranking"]["A"] for r in p["sensitivity_ranking"].values())
    return [
        *fmt.table(hdr, rows),
        "",
        f"Ranking {'is unchanged' if same else 'CHANGES'} across the Test A variants.",
    ]


def _runout(p: dict[str, Any]) -> list[str]:
    res = p["results"]
    ft = {r["grp"]: r for r in p["diagnostics"]["flag_timing_real"]}
    mis = res["A"]["missed_estimate"]
    flag_rows = [
        [
            k,
            f"{v['n_hours']:,}",
            fmt.pct(v["share_with_sale"], 1),
            fmt.num(v["mean_sale"], 4),
            fmt.num(v["ratio_to_series_hour_mean"], 3),
        ]
        for k, v in ft.items()
    ]
    est_rows = [
        [
            NAMES[m],
            f"{mis[m]['estimated_total']:,.1f}",
            _e(mis[m]["wape"]),
            _e(mis[m]["bias"]),
            f"{res['B']['missed_estimate_false_add'].get(m, 0):,.1f}",
        ]
        for m in ("1", "2", "3", "4")
        if m in mis
    ]
    return [
        "Real data (train): when does the flag switch on?",
        "",
        *fmt.table(
            ["hours", "count", "share with a sale", "mean sale", "vs series-hour mean"], flag_rows
        ),
        "",
        "Separate estimate of demand missed in the last in-stock hour, Test A (true total "
        f"{mis['true_total']:,.1f}; never mixed into the main metrics or in-stock sales):",
        "",
        *fmt.table(
            ["method", "estimated total", "WAPE", "bias", "Test B false add (truth 0)"], est_rows
        ),
    ]


def _method3(p: dict[str, Any]) -> list[str]:
    res = p["results"]
    vc = p["diagnostics"]["variance_check"]
    step = p["diagnostics"]["sales_step_by_category"]
    rows = [
        [
            x.get("version"),
            x.get("k"),
            x.get("kappa"),
            x.get("c"),
            fmt.num(x.get("alpha"), 2),
            fmt.pct(min(g["mean_wape"] for g in x["grid"]), 1),
        ]
        for x in (p["method3"].get("visible_share"), p["method3"].get("full_days"))
        if x
    ]

    def w(t: str, m: str) -> str:
        return _v(res[t]["methods"].get(m, {}).get("overall", {}).get("wape"))

    return [
        *fmt.table(
            ["history", "k (profile shrink)", "kappa", "c", "alpha", "hold-out mean WAPE"], rows
        ),
        "",
        f"- Variance check on fully in-stock Fit days ({vc['series_used']:,} series, 20 bins): "
        f"Var = c*mean + mean^2/alpha gives c = {fmt.num(vc['c_hat'], 3)}, alpha = "
        f"{fmt.num(vc['alpha_hat'], 2)}, R^2 on bins = {fmt.num(vc['r2_on_bins'], 3)}.",
        f"- Sales step: share of daily totals that are multiples of 0.1 ranges "
        f"{fmt.pct(step['min_share'], 1)} to {fmt.pct(step['max_share'], 1)} across categories "
        "(a hint about the normalisation step, not a fact).",
        f"- Visible-share vs full-days history on Tune: Test A WAPE {w('A', '3')} vs "
        f"{w('A', '3f')}; Test B {w('B', '3')} vs {w('B', '3f')}.",
    ]


def _method4(p: dict[str, Any]) -> list[str]:
    m4 = p["method4"]
    if not m4:
        return ["Method 4 was not run."]
    objs = ", ".join(f"{k} {fmt.pct(v, 1)}" for k, v in m4["holdout_wape_by_objective"].items())
    feats = ", ".join(f"{k} {v:.1%}" for k, v in m4["top_features"])
    all_obj = p["runtime_seconds"].get("lightgbm_all_objectives", 0)
    return [
        f"- Objective {m4['objective']} (hold-out WAPE by objective: {objs}); "
        f"{m4['best_iteration']} trees; {m4['train_rows']:,} training rows from Fit-train days.",
        f"- Training time (chosen objective) {m4['train_seconds_chosen']:.0f} s; all three "
        f"objectives {all_obj:.0f} s; peak RSS during training "
        f"{m4['peak_rss_mb_during_training']:,} MB.",
        f"- Top features (share of gain): {feats}.",
        "- Leakage check: features use only days < d and the same day's available hours; tests "
        "corrupt the hidden truth and every later day and require identical predictions.",
    ]


def render(p: dict[str, Any]) -> str:
    c, res, sel = p["calibration"], p["results"], p["selection"]
    so = p["sellout_vs_not"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    floor_rows = [
        [k, fmt.pct(v, 1), fmt.pct(res["B"]["noise_floor_wape"][k], 1)]
        for k, v in res["A"]["noise_floor_wape"].items()
    ]
    lines = [
        "# FreshCast demand recovery evaluation (Tune)",
        "",
        f"**{p['stage']}.** Series: {p['n_series']:,}. Code `{p['code']['commit'][:7]}`{dirty}. "
        "Train split only; eval and the Test window were not read. Fully in-stock days may "
        "differ from real stockout days, so results on fake stockouts may not transfer exactly.",
        "",
        "## All methods, Tune (95% CI, store bootstrap)",
        "",
        *_comparison(p),
        "",
        "Targets (unchanged, both tests): beat method 2 on WAPE with the paired-difference CI "
        "below zero; bias within +/-5%; 80% coverage 75-85%.",
        "",
        f"**Selected: {NAMES[sel['selected']]}** via `{sel['path']}`.",
        "",
        *[f"- {x}" for x in sel["log"]],
        "",
        "## Noise floor (estimate, depends on the count assumption)",
        "",
        "WAPE a perfect method would get if it knew each case's true demand rate, with demand "
        "Poisson in notional items of c sales units. Real demand is likely over-dispersed, so "
        "the true floor is probably higher.",
        "",
        *fmt.table(["c", "Test A floor", "Test B floor"], floor_rows),
        "",
        "## Test B explanation: quieter days are selected",
        "",
        "Actual / expected day demand across ALL fully in-stock Tune days: "
        f"**{_e(so['actual_over_expected_all_fully_in_stock_days'], pct=False)}** (store "
        f"bootstrap); {so['actual_over_expected_sold_out']:.3f} on days that ran out in Test A "
        f"vs {so['actual_over_expected_not_sold_out']:.3f} on days that did not.",
        "",
        "Test B bias by visibility:",
        "",
        *_by(p, "B", "visibility", ("2", "3", "4")),
        "",
        "## Sensitivity of Test A (main Test A unchanged)",
        "",
        *_sensitivity(p),
        "",
        "## Run-out hour",
        "",
        *_runout(p),
        "",
        "## Method 3 details",
        "",
        *_method3(p),
        "",
        "## Method 4 details",
        "",
        *_method4(p),
        "",
        "## Breakdowns",
        "",
        "Test A by first hidden hour:",
        "",
        *_by(p, "A", "start_hour", ("2", "3", "4")),
        "",
        "Test B by pattern:",
        "",
        *_by(p, "B", "pattern", ("2", "3", "4")),
        "",
    ]
    for g in ("demand_type", "discount_zero_segment"):
        for t in ("A", "B"):
            lines += [f"Test {t} by {g.replace('_', ' ')}:", "", *_by(p, t, g, ("2", "3", "4")), ""]
    cc = res["C"]["methods"]
    check_rows = [
        [
            NAMES[m],
            f"{cc[m]['overall']['n_cases']:,}",
            _e(cc[m]["overall"].get("wape")),
            _e(cc[m]["overall"].get("bias")),
        ]
        for m in ("2", "3", "3f", "4")
        if m in cc
    ]
    lines += [
        "## Check C (diagnostic only, no target)",
        "",
        "In-stock hours ending >= 3 h before the first real stockout, hidden and recovered. "
        "Selection affects this too: these days were chosen because they ran out.",
        "",
        *fmt.table(["method", "cases", "WAPE", "bias"], check_rows),
        "",
        "## Calibration and resources",
        "",
        f"- Test A start hours: KS {c['ks_expected_on_fit']:.3f} expected on Fit; realised Tune "
        f"fake vs real Fit {c['ks_fake_window_vs_real_fit']:.3f} (target <= 0.10).",
        f"- Run time (s): {p['runtime_seconds']}; peak RSS {p['peak_rss_mb']:,} MB.",
        "",
    ]
    return "\n".join(lines)


def write(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    js, md = reports_dir / "demand_recovery.json", reports_dir / "demand_recovery.md"
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(md, render(payload))
    return [md, js]
