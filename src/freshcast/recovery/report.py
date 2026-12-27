"""Markdown + JSON for the demand-recovery evaluation (Tune)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from freshcast.analysis import fmt
from freshcast.recovery.windows import FIRST_HOUR
from freshcast.storage.files import atomic_write_text

NAMES = {
    "1": "1 no recovery",
    "2": "2 cell average",
    "3": "3 profile x day factor",
    "3f": "3f full-days history (comparison)",
    "4": "4 LightGBM, fully in-stock days (comparison)",
    "4b": "4b LightGBM, all days, weighted",
    "4bu": "4b unweighted (comparison)",
}
MAIN = ("2", "3", "4", "4b", "3f", "4bu")
BY = ("2", "3", "4", "4b")
SIM_LABELS = {"SC": "15.8% (main Test A)", "SC30": "~30% (rule)", "SC45": "~45%"}
COMPARISON = {"3f", "4", "4bu"}
# The removed run-out-hour estimate, quoted from the archived run (ADR 0003, known limit).
RUNOUT_ARCHIVE: dict[str, Any] = {
    "source": "reports/archive/demand_recovery_2b18e05.json (code 2b18e05, Tune)",
    "true_total": 6670.4,
    "estimated": {"2": 1297.7, "3": 1236.6, "4": 1288.7},
    "bias": {"2": -0.8055, "3": -0.8146, "4": -0.8068},
    "false_add_test_b": {"2": 10044.5, "3": 9030.2, "4": 8922.7},
}


def _e(d: dict[str, Any] | None, pct: bool = True) -> str:
    if not d or "value" not in d or d["value"] is None:
        return "n/a"
    if "ci95_lo" not in d:
        return fmt.pct(d["value"]) if pct else fmt.num(d["value"], 3)
    return fmt.est(d, as_pct=pct)


def _v(d: dict[str, Any] | None) -> str:
    return fmt.pct(d["value"], 1) if d and d.get("value") is not None else "n/a"


def _pts(d: dict[str, Any] | None, ci: bool = True) -> str:
    if not d or d.get("value") is None:
        return "n/a"
    v = f"{100 * d['value']:+.1f} pts"
    if ci and "ci95_lo" in d:
        v += f" (CI {100 * d['ci95_lo']:+.1f} to {100 * d['ci95_hi']:+.1f})"
    return v


def _status(m: str, t: dict[str, Any] | None) -> str:
    if not t:
        return ""
    return "all met" if t["all_met"] else "missed: " + ", ".join(t["missed"])


def _main_table(p: dict[str, Any]) -> list[str]:
    res, sel, sim = p["results"], p["selection"], p["sim_c"]
    rows = []
    for m in MAIN:
        if m not in res["A"]["methods"]:
            continue
        a, b = res["A"]["methods"][m]["overall"], res["B"]["methods"][m]["overall"]
        c = res["C"]["methods"].get(m, {}).get("overall", {})
        sc = res["SC30"]["methods"].get(m, {}).get("overall", {})
        label = NAMES[m] + (" **(selected)**" if m == sel["selected"] else "")
        role = "comparison" if m in COMPARISON else ("baseline" if m == "2" else "candidate")
        rows.append(
            [
                label,
                role,
                _e(a.get("wape")),
                _e(a.get("bias")),
                _v(a.get("coverage80")),
                _e(res["A"]["pairs"].get(f"{m}-2")),
                _e(b.get("wape")),
                _e(b.get("bias")),
                _v(b.get("coverage80")),
                _e(res["B"]["pairs"].get(f"{m}-2")),
                _e(c.get("bias")),
                _e(sc.get("bias")),
                _pts(sim["SC30"]["c_gap"].get(m)),
                _status(m, sel["targets"].get(m)),
            ]
        )
    hdr = [
        "method",
        "role",
        "A WAPE",
        "A bias",
        "A cov80",
        "A WAPE minus 2",
        "B WAPE",
        "B bias",
        "B cov80",
        "B WAPE minus 2",
        "Check C bias",
        "simulated C bias (~30%)",
        "C gap",
        "original targets",
    ]
    return fmt.table(hdr, rows)


def _selection(p: dict[str, Any]) -> list[str]:
    sel, first = p["selection"], p["selection_first_rule"]
    chosen = NAMES[sel["selected"]] if sel["selected"] else "NONE (STOP)"
    rows = [
        [
            NAMES[m],
            *("pass" if v else "fail" for v in c.values()),
            _pts({"value": sel["c_gap"].get(m)}, ci=False),
        ]
        for m, c in sel["checks"].items()
    ]
    out = [
        f"**Selected: {chosen}** via `{sel['path']}` (simulated C version: "
        f"{SIM_LABELS[sel['sim_c_version']]}).",
        "",
        *[f"- {x}" for x in sel["log"]],
        "",
    ]
    if rows:
        out += [
            *fmt.table(
                [
                    "candidate",
                    "a) beats 2 in A and B",
                    "b) A bias within 5%",
                    "c) C gap within 5 pts",
                    "C gap",
                ],
                rows,
            ),
            "",
        ]
    picks = ", ".join(
        f"{SIM_LABELS[k]}: {NAMES[v] if v else 'none'}"
        for k, v in sel["selected_by_version"].items()
    )
    flag = (
        "**The selected method CHANGES between simulated C versions.**"
        if sel["changes_between_versions"]
        else "The selected method is the same in every simulated C version."
    )
    out += [
        f"Selection by simulated C version: {picks}. {flag}",
        "",
        f"First rule (record, ADR 0003): it would select **{NAMES[first['selected']]}** via "
        f"`{first['path']}`. It was overridden on Tune results because method 4 has a large "
        "negative bias on Check C, which Tests A and B cannot detect.",
    ]
    return out


def _sim_c(p: dict[str, Any]) -> list[str]:
    res, sim = p["results"], p["sim_c"]
    rows = []
    for m in MAIN:
        if m not in res["C"]["methods"]:
            continue
        row = [NAMES[m], _e(res["C"]["methods"][m]["overall"].get("bias"))]
        for sc in sim:
            row += [
                _v(res[sc]["methods"].get(m, {}).get("overall", {}).get("bias")),
                _pts(sim[sc]["c_gap"].get(m)),
            ]
        rows.append(row)
    hdr = ["method", "real Check C bias"]
    for sc in sim:
        hdr += [f"sim C bias {SIM_LABELS[sc]}", f"C gap {SIM_LABELS[sc]}"]
    cases = ", ".join(f"{SIM_LABELS[sc]}: {sim[sc]['counts']['test_cases']:,}" for sc in sim)
    return [
        "Simulated C hides Test A in-stock hours ending >= 3 h before the fake stockout, as Check "
        "C does on real days. C gap = real Check C bias - simulated C bias (paired store "
        f"bootstrap). Cases: real C {res['C']['counts']['test_cases']:,}; {cases}.",
        "",
        *fmt.table(hdr, rows),
    ]


def _weights(p: dict[str, Any]) -> list[str]:
    w, hz = p.get("weight_checks") or {}, p.get("hazard") or {}
    if not w:
        return ["Method 4b was not run."]
    status = (
        "PASSED: weighting improves (or does not worsen) every covariate's balance."
        if w["passed"]
        else "**FAILED: weighting made the mix worse for "
        + ", ".join(w["covariates_worse_after_weighting"])
        + ". 4b was NOT trained (STOP, ADR 0003).**"
    )
    q = w["train_weight_quantiles"]
    feats = sorted(hz.get("feature_gain", {}).items(), key=lambda kv: -kv[1])[:6]
    out = [
        f"- Hazard model: LightGBM binary, {hz['trees']} trees, {hz['series_days_used']:,} of "
        f"{hz['series_days_available']:,} Fit-train series-days, {hz['at_risk_rows']:,} at-risk "
        f"hours, {hz['events']:,} stockout starts; validation log loss "
        f"{hz['valid_logloss']:.4f}; {hz['fit_seconds']:.0f} s. Top features (gain): "
        + ", ".join(f"{k} {v:.1%}" for k, v in feats)
        + ".",
        f"- Weight cap: **{w['cap']:.3f}** (the {w['cap_quantile']:.0%} quantile of training-row "
        f"weights). Share capped: training {fmt.pct(w['train_share_capped'])}, hold-out "
        f"{fmt.pct(w['hold_share_capped'])}. Largest raw training weight "
        f"{w['train_max_raw_weight']:.2f}. Median {q['0.5']:.3f}, 90% {q['0.9']:.3f}, "
        f"99% {q['0.99']:.3f}.",
        f"- Training rows {w['train_rows']:,} (ESS {w['train_ess_total']:,.0f}); hold-out rows "
        f"{w['hold_rows']:,} (ESS {w['hold_ess_total']:,.0f}). Hold-out series-days checked: "
        f"{w['holdout_series_days']:,}.",
        f"- **Balance check: {status}**",
        "",
        "Calibration on the Fit hold-out, by hour (at-risk hours; stockout-start rate):",
        "",
    ]
    out += fmt.table(
        [
            "hour",
            "at risk",
            "predicted rate",
            "actual rate",
            "predicted still in stock",
            "actual still in stock",
        ],
        [
            [
                FIRST_HOUR + r["hour_index"],
                f"{r['at_risk']:,}",
                fmt.pct(r["predicted_rate"]),
                fmt.pct(r["actual_rate"]),
                fmt.pct(r["predicted_still_in_stock"], 1),
                fmt.pct(r["actual_still_in_stock"], 1),
            ]
            for r in w["calibration_by_hour"]
        ],
    )
    out += ["", "Calibration by decile of predicted probability:", ""]
    out += fmt.table(
        ["decile", "rows", "predicted rate", "actual rate"],
        [
            [r["decile"], f"{r['rows']:,}", fmt.pct(r["predicted_rate"]), fmt.pct(r["actual_rate"])]
            for r in w["calibration_by_decile"]
        ],
    )
    out += [
        "",
        "Balance: days still in stock at each hour vs ALL hold-out days. Unweighted vs weighted "
        "by 1 / P(in stock 0..h). log expected demand = standardised mean difference; category = "
        "total variation distance; holiday = share difference.",
        "",
    ]
    out += fmt.table(
        [
            "hour",
            "days in stock",
            "log E SMD unw",
            "log E SMD w",
            "category TVD unw",
            "category TVD w",
            "holiday diff unw",
            "holiday diff w",
        ],
        [
            [
                FIRST_HOUR + r["hour_index"],
                f"{r['days_in_stock']:,} of {r['days_all']:,}",
                fmt.num(r["unweighted"]["log_expected_day_smd"], 3),
                fmt.num(r["weighted"]["log_expected_day_smd"], 3),
                fmt.num(r["unweighted"]["category_tvd"], 3),
                fmt.num(r["weighted"]["category_tvd"], 3),
                fmt.pct(r["unweighted"]["holiday_share_diff"]),
                fmt.pct(r["weighted"]["holiday_share_diff"]),
            ]
            for r in w["balance_by_hour"]
        ],
    )
    ma = w["balance_mean_abs"]
    out += [
        "",
        "Mean absolute imbalance over hours (STOP rule input): "
        + "; ".join(
            f"{cv}: unweighted {ma['unweighted'][cv]:.4f}, weighted {ma['weighted'][cv]:.4f}"
            for cv in ma["unweighted"]
        )
        + ".",
        "",
        "Effective sample size by target hour (capped weights):",
        "",
    ]

    def ess(r: dict[str, Any]) -> list[str]:
        return [
            f"{r['rows']:,}",
            f"{r['ess']:,.0f}",
            fmt.pct(r["ess_share"], 1),
            fmt.pct(r["share_capped"], 2),
        ]

    out += fmt.table(
        [
            "hour",
            "train rows",
            "train ESS",
            "train ESS share",
            "train capped",
            "hold rows",
            "hold ESS",
            "hold ESS share",
            "hold capped",
        ],
        [
            [FIRST_HOUR + a["hour_index"], *ess(a), *ess(b)]
            for a, b in zip(w["train_ess_by_hour"], w["hold_ess_by_hour"], strict=True)
        ],
    )
    return out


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
        for m in BY:
            o = res[name]["methods"].get(m, {}).get("overall", {})
            row += [_v(o.get("wape")), _v(o.get("bias"))]
        row.append(" > ".join(p["sensitivity_ranking"][name]))
        rows.append(row)
    hdr = ["variant", "run-out days (Tune)", "cases"]
    hdr += [f"{h} {m}" for m in BY for h in ("WAPE", "bias")]
    hdr.append("WAPE ranking (best first)")
    same = all(r == p["sensitivity_ranking"]["A"] for r in p["sensitivity_ranking"].values())
    return [
        *fmt.table(hdr, rows),
        "",
        f"Ranking {'is unchanged' if same else 'CHANGES'} across the Test A variants.",
    ]


def _method3(p: dict[str, Any]) -> list[str]:
    res = p["results"]
    vc = p["diagnostics"]["variance_check"]
    step = p["diagnostics"]["sales_step_by_category"]
    m3 = [x for x in (p["method3"].get("visible_share"), p["method3"].get("full_days")) if x]
    rows = [
        [
            x.get("version"),
            x.get("k"),
            x.get("kappa"),
            x.get("c"),
            fmt.num(x.get("alpha"), 2),
            fmt.pct(min(g["mean_wape"] for g in x["grid"]), 1),
            "; ".join(x.get("grid_edges_hit", [])) or "no",
        ]
        for x in m3
    ]

    def w(t: str, m: str) -> str:
        return _v(res[t]["methods"].get(m, {}).get("overall", {}).get("wape"))

    grid = (
        f"k {m3[0]['k_grid']}, kappa {m3[0]['kappa_grid']} (widened once: k below 100 and kappa "
        "above 2.0 added; Fit hold-out only)."
        if m3
        else ""
    )
    return [
        f"Grid: {grid}",
        "",
        *fmt.table(
            [
                "history",
                "k (profile shrink)",
                "kappa",
                "c",
                "alpha",
                "hold-out mean WAPE",
                "on grid edge",
            ],
            rows,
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


def _lightgbm(p: dict[str, Any]) -> list[str]:
    out = []
    for m, info in p.get("lightgbm", {}).items():
        objs = ", ".join(
            f"{k} {fmt.pct(v, 1)}" for k, v in info["holdout_wape_by_objective"].items()
        )
        feats = ", ".join(f"{k} {v:.1%}" for k, v in info["top_features"])
        out += [
            f"**{NAMES[m]}**: objective {info['objective']} (hold-out WAPE by objective: {objs}); "
            f"{info['best_iteration']} trees; {info['train_rows']:,} training rows; hold-out "
            f"{info['holdout_rows']:,} rows, {info['holdout_complete_cases']:,} complete cases; "
            f"training {info['train_seconds_chosen']:.0f} s (chosen objective), peak RSS "
            f"{info['peak_rss_mb_during_training']:,} MB. Top features: {feats}.",
            "",
        ]
    out.append(
        "Leakage check: features use only days < d and the same day's available hours; tests "
        "corrupt the hidden truth and every later day and require identical predictions. 4b "
        "cases show only the fake gap as unavailable (never real flags), so a later sell-out is "
        "not visible to the model; flagged hours are never targets."
    )
    return out


def _known_limits(p: dict[str, Any]) -> list[str]:
    ft = {r["grp"]: r for r in p["diagnostics"]["flag_timing_real"]}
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
    ra = RUNOUT_ARCHIVE
    est = "; ".join(
        f"method {m}: {ra['estimated'][m]:,.1f} (bias {fmt.pct(ra['bias'][m], 1)}), "
        f"{ra['false_add_test_b'][m]:,.1f} added on Test B where the truth is 0"
        for m in ra["estimated"]
    )
    return [
        "**Run-out hour (estimate removed from the outputs).** Real data: the last in-stock hour "
        "before a stockout sells more than the series' usual for that hour, so part of the "
        "hour's demand is likely missed after the item runs out.",
        "",
        *fmt.table(
            ["hours", "count", "share with a sale", "mean sale", "vs series-hour mean"], flag_rows
        ),
        "",
        f"The separate estimate of that missed demand FAILED ({ra['source']}): true Test A total "
        f"{ra['true_total']:,.1f}; {est}. Recovered totals therefore do not include demand lost "
        "inside the run-out hour.",
        "",
        "**Weights see only what the hazard sees.** They correct for earlier same-day sales, "
        "history, calendar, category, discount and yesterday's stock state. Unseen causes of "
        "selling out (for example a store ordering less on some days) are not corrected; the C "
        "gap is the check on what remains.",
        "",
        "**Simulated C mismatch.** On real days flagged hours can still show small sales and "
        "flags can switch off and on; after a fake run-out sales are zero and stay hidden.",
        "",
        "**Fake stockouts** are built on real days; results may not transfer exactly to real "
        "stockout days, which is why Check C and the C gap are reported.",
    ]


def render(p: dict[str, Any]) -> str:
    c, res = p["calibration"], p["results"]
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
        "Train split only; eval and the Test window were not read. Selection rule: ADR 0003.",
        "",
        "## Methods 2, 3, 4 and 4b, Tune (95% CI, store bootstrap)",
        "",
        *_main_table(p),
        "",
        "Original targets (unchanged, both tests): beat method 2 on WAPE with the paired "
        "difference "
        "CI below zero; bias within +/-5%; 80% coverage 75-85%. C gap = Check C bias - simulated "
        "C bias on the ~30% run-out Test A.",
        "",
        "## Selection (ADR 0003)",
        "",
        *_selection(p),
        "",
        "## Check C and simulated C",
        "",
        *_sim_c(p),
        "",
        "## Method 4b training weights (checked before training)",
        "",
        *_weights(p),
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
        *_by(p, "B", "visibility", BY),
        "",
        "## Sensitivity of Test A (main Test A unchanged)",
        "",
        *_sensitivity(p),
        "",
        "## Method 3 details",
        "",
        *_method3(p),
        "",
        "## LightGBM details (4, 4b, 4b unweighted)",
        "",
        *_lightgbm(p),
        "",
        "## Breakdowns",
        "",
        "Test A by first hidden hour:",
        "",
        *_by(p, "A", "start_hour", BY),
        "",
        "Test B by pattern:",
        "",
        *_by(p, "B", "pattern", BY),
        "",
    ]
    for g in ("demand_type", "discount_zero_segment"):
        for t in ("A", "B"):
            lines += [f"Test {t} by {g.replace('_', ' ')}:", "", *_by(p, t, g, BY), ""]
    lines += [
        "## Known limits",
        "",
        *_known_limits(p),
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


# ---------- final Test run ----------

FINAL_NAMES = {
    "1": "1 no recovery",
    "2": "2 cell average",
    "3": "3 profile x day factor",
    "4": "4 LightGBM (comparison)",
}
TEST_LABELS = {"A": "Test A", "B": "Test B", "C": "Check C (real days)"}


def _ov(block: dict[str, Any] | None, test: str, key: str) -> dict[str, Any] | None:
    got = ((block or {}).get(test) or {}).get(key)
    return got if isinstance(got, dict) else None


def _tune_vs_test(p: dict[str, Any]) -> list[str]:
    res, ref = p["results"], (p.get("tune_reference") or {}).get("methods", {})
    rows = []
    for m in ("2", "3", "4", "1"):
        if m not in res["A"]["methods"]:
            continue
        label = FINAL_NAMES[m] + (" **(selected)**" if m == p["selected"] else "")
        for t in ("A", "B", "C"):
            if m not in res[t]["methods"]:
                continue
            o = res[t]["methods"][m]["overall"]
            r = ref.get(m, {})
            rows.append(
                [
                    label,
                    TEST_LABELS[t],
                    _v(_ov(r, t, "wape")),
                    _e(o.get("wape")),
                    _v(_ov(r, t, "bias")),
                    _e(o.get("bias")),
                    _v(_ov(r, t, "coverage80")),
                    _e(o.get("coverage80")),
                    _e(res[t]["pairs"].get(f"{m}-2")) if t != "C" else "",
                ]
            )
    hdr = [
        "method",
        "test",
        "WAPE Tune",
        "WAPE Test",
        "bias Tune",
        "bias Test",
        "80% coverage Tune",
        "80% coverage Test",
        "Test WAPE minus method 2",
    ]
    return fmt.table(hdr, rows)


def _missed(t: dict[str, Any] | None) -> str:
    if not t:
        return "n/a"
    return "all met" if t["all_met"] else ", ".join(t["missed"])


def _final_targets(p: dict[str, Any]) -> list[str]:
    ref = (p.get("tune_reference") or {}).get("targets", {})
    rows = [[FINAL_NAMES[m], _missed(ref.get(m)), _missed(t)] for m, t in p["targets"].items()]
    return fmt.table(["method", "Tune: missed", "Test: missed"], rows)


def render_final(p: dict[str, Any]) -> str:
    gate, res = p["gate"], p["results"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    ref = p.get("tune_reference")
    ref_line = (
        f"Tune values from `reports/demand_recovery.json` (code `{ref['code']['commit'][:7]}`)."
        if ref
        else "Tune reference not found."
    )
    c_rows = [
        [
            FINAL_NAMES[m],
            _e(s["overall"].get("wape")),
            _e(s["overall"].get("bias")),
            _e(s["overall"].get("coverage80")),
        ]
        for m, s in res["C"]["methods"].items()
    ]
    lines = [
        "# FreshCast demand recovery: FINAL Test run",
        "",
        f"**{p['stage']}.** Series: {p['n_series']:,}. Code `{p['code']['commit'][:7]}`{dirty}. "
        "Train split only (Test = the last 14 train days); eval was not read. Run once.",
        "",
        "Method 3 was selected on Tune (ADR 0003) with frozen settings "
        f"{p['method3_settings']}; these results cannot change the selection.",
        "",
        "## Tune vs Test (95% CI on Test, store bootstrap)",
        "",
        ref_line,
        "",
        *_tune_vs_test(p),
        "",
        "**Gate (method 3 beats method 2 on WAPE in both tests): "
        f"{'PASSED' if gate['passed'] else 'FAILED'}** "
        f"(A: {gate['method3_beats_method2']['A']}, B: {gate['method3_beats_method2']['B']}).",
        "",
        "## Original targets (met or missed)",
        "",
        "Beat method 2 on WAPE (CI below 0); bias within +/-5%; 80% coverage 75-85%, in Test A "
        "and Test B.",
        "",
        *_final_targets(p),
        "",
        "## Check C on real stockout days (raw)",
        "",
        f"Cases: {res['C']['counts']['test_cases']:,} (in-stock hours ending >= 3 h before the "
        "first real stockout, hidden and recovered). Coverage = the 80% range for the day "
        "contains observed sales plus the hidden hours' real sales.",
        "",
        *fmt.table(["method", "WAPE", "bias", "80% coverage"], c_rows),
        "",
        "## Breakdowns (Test)",
        "",
    ]
    meths = tuple(m for m in ("2", "3", "4") if m in res["A"]["methods"])
    for t, g, title in (
        ("A", "start_hour", "Test A by first hidden hour"),
        ("B", "pattern", "Test B by pattern"),
        ("A", "demand_type", "Test A by demand type"),
        ("B", "demand_type", "Test B by demand type"),
        ("A", "category", "Test A by category"),
        ("C", "category", "Check C by category"),
        ("A", "discount_zero_segment", "Test A by discount zero segment"),
        ("B", "data_tier", "Test B by data tier"),
    ):
        lines += [f"{title}:", "", *_by(p, t, g, meths), ""]
    m4 = p.get("method4") or {}
    m4_line = (
        f"- Frozen objective {m4.get('objective')}, {m4.get('trees')} trees, "
        f"{m4.get('train_rows', 0):,} training rows (fully in-stock pre-Test days except "
        f"Tune); conformal calibrated on {m4.get('calibration_cases', 0):,} Tune cases."
        if m4
        else "- Method 4 was not run."
    )
    cal = p["calibration"]
    lines += [
        "## Method 4 refit (comparison only)",
        "",
        m4_line,
        "",
        "## Calibration and resources",
        "",
        f"- Test A start hours: KS {cal['ks_expected_on_pre_test']:.3f} expected on pre-Test "
        f"days; realised Test fake vs real pre-Test {cal['ks_fake_test_vs_real_pre_test']:.3f}.",
        f"- Run time (s): {p['runtime_seconds']}; peak RSS {p['peak_rss_mb']:,} MB.",
        "",
    ]
    return "\n".join(lines)


def write_final(payload: dict[str, Any], reports_dir: Path, record: Path) -> list[Path]:
    """Report files (reports/, not committed) plus the committed run-once record."""
    from freshcast.recovery.final import run_record

    js = reports_dir / "demand_recovery_final.json"
    md = reports_dir / "demand_recovery_final.md"
    for done in (js, record):
        if done.exists():
            raise FileExistsError(f"{done} exists: the Test window is used once")
    atomic_write_text(md, render_final(payload))
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(record, json.dumps(run_record(payload), indent=2, default=str) + "\n")
    return [md, js, record]


# ---------- recovery on real stockouts ----------


def _grp_rows(g: dict[str, dict[str, float]], keys: list[str]) -> list[list[Any]]:
    rows = []
    for k in keys:
        v = g[k]
        count = v.get("series_days", v.get("flagged_hours", 0.0))
        row: list[Any] = [
            k,
            f"{int(count):,}",
            f"{v.get('observed_flagged', 0.0):,.1f}",
            f"{v['unmet_m3']:,.1f}",
        ]
        row += [f"{v[f'unmet_m{m}']:,.1f}" for m in ("2", "4") if f"unmet_m{m}" in v]
        rows.append(row)
    return rows


def _label_rows(by: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name in ("category", "late_stockout", "short_history"):
        g = by.get(f"label_{name}", {})
        keys = sorted(g)
        for k, r in zip(keys, _grp_rows(g, keys), strict=True):
            rows.append([f"{name} = {k}", *r[1:]])
    return rows


def render_recovery(p: dict[str, Any]) -> str:
    u, sd, ch, ob = p["unmet"], p["series_days"], p["checks"], p["observed_sales"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    rng = u["range_pct_of_all_observed"]
    pct_rows = [
        [
            NAMES.get(m, m) + (" **(used)**" if m == "3" else " (range only)"),
            f"{u['total'][m]:,.1f}",
            fmt.pct(u["pct"][m]["of_all_observed_sales"]),
            fmt.pct(u["pct"][m]["of_observed_sales_on_stockout_days"]),
        ]
        for m in u["methods_in_range"]
    ]
    by = p["by"]
    cats = sorted(by.get("category", {}), key=lambda k: -by["category"][k]["unmet_m3"])
    hours = sorted(by.get("hour", {}), key=int)
    hdr_g = ["group", "series-days", "observed (flagged hours)", "unmet m3", "unmet m2", "unmet m4"]
    nr = sd["not_recovered"]
    lines = [
        "# FreshCast hidden demand recovery on real train stockouts",
        "",
        f"Method **3** (frozen settings {p['method3_settings']}). Code "
        f"`{p['code']['commit'][:7]}`{dirty}. Series {p['n_series']:,}, days {p['days'][0]} to "
        f"{p['days'][1]} (train only). Final Test gate: passed (run "
        f"{p['final_gate']['run_at_utc'][:19]}).",
        "",
        "## Estimated unmet demand",
        "",
        "Unmet demand = recovered minus observed sales in flagged hours 05:00-22:59. Method 3: "
        f"**{fmt.pct(u['pct']['3']['of_all_observed_sales'])} of all observed train sales** "
        f"(modelled hours); range across methods {', '.join(u['methods_in_range'])}: "
        f"{fmt.pct(rng[0])} to {fmt.pct(rng[1])}. Sales are normalised, not units or money.",
        "",
        *fmt.table(
            ["method", "unmet total", "% of all observed sales", "% of observed on stockout days"],
            pct_rows,
        ),
        "",
        f"Observed sales: all modelled hours {ob['all_modelled_hours']:,.1f}; on stockout "
        f"series-days (non-NOS) {ob['stockout_series_days_non_nos']:,.1f}; in the flagged "
        f"hours of recovered series-days {ob['flagged_hours_recovered']:,.1f}.",
        "",
        "## Series-days",
        "",
        f"- With any flagged modelled hour: {sd['with_any_flagged_modelled_hour']:,}.",
        f"- Recovered: {sd['recovered']:,}.",
        f"- Not recovered: {nr['possibly_not_on_sale']:,} 'possibly not on sale' (modelling "
        "rule 6: the item may not have been offered); "
        f"{nr['no_history']:,} with no as-of in-stock history for the series (method 3 has no "
        "level to scale, so the estimate equals observed sales).",
        "",
        "## By confidence label",
        "",
        f"Low confidence = category in {p['low_confidence_categories']}, or first hidden hour "
        "20:00 or later, or one of the first 14 train days (ADR 0003). A label only.",
        "",
        *fmt.table(hdr_g, _grp_rows(by.get("label", {}), sorted(by.get("label", {})))),
        "",
        *fmt.table(["reason", *hdr_g[1:]], _label_rows(by)),
        "",
        "## By category (largest unmet first)",
        "",
        *fmt.table(hdr_g, _grp_rows(by.get("category", {}), cats)),
        "",
        "## By hour (method 3; counts are flagged hours)",
        "",
        *fmt.table(
            ["hour", "flagged hours", "observed", "unmet m3"],
            _grp_rows(by.get("hour", {}), hours),
        ),
        "",
        "## Checks",
        "",
        f"- In-stock hours changed: {ch['instock_hours_changed']:,} (must be 0).",
        f"- Estimates below observed sales: {ch['below_observed']:,} (must be 0).",
        f"- Hours checked: {ch['hours_checked']:,}. **{'PASSED' if ch['passed'] else 'FAILED'}**.",
        f"- Eval read: {ch['eval_read']} ({ch['eval_note']}).",
        "",
        "## Limits",
        "",
        "- Real 80% ranges covered about 66% on Tune Check C (method 3: 65.7%), not 80%: "
        "treat the ranges as too narrow on real stockout days.",
        "- Demand lost inside the run-out hour is not included (its estimate failed; ADR 0003).",
        "- Shoppers may buy substitutes, so unmet demand for one item is not all lost sales.",
        "",
        f"Outputs: {', '.join(p['outputs'])}. Run time {p['runtime_seconds']} s; peak RSS "
        f"{p['peak_rss_mb']:,} MB.",
        "",
    ]
    return "\n".join(lines)


def write_recovery(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    js, md = reports_dir / "recovery.json", reports_dir / "recovery.md"
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(md, render_recovery(payload))
    return [md, js]
