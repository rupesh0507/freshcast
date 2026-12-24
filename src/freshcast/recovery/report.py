"""Markdown + JSON for the demand-recovery evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from freshcast.analysis import fmt
from freshcast.storage.files import atomic_write_text

METHOD_NAMES = {"1": "1 no recovery", "2": "2 cell average"}


def _e(d: dict[str, Any] | None, pct: bool = True) -> str:
    if not d or "value" not in d:
        return "n/a"
    if "ci95_lo" not in d:
        return fmt.pct(d["value"]) if pct else fmt.num(d["value"], 3)
    return fmt.est(d, as_pct=pct)


def _results_rows(test: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for m, r in test["methods"].items():
        o = r["overall"]
        rows.append(
            [
                METHOD_NAMES.get(m, m),
                f"{o['n_cases']:,}",
                _e(o.get("wape")),
                _e(o.get("bias")),
                _e(o.get("hourly_wape")),
                _e(o.get("coverage80")),
            ]
        )
    return rows


def _by_rows(test: dict[str, Any], method: str, group: str) -> list[list[Any]]:
    by = test["methods"][method]["by"].get(group, {})
    return [
        [g, f"{s['n_cases']:,}", _e(s.get("wape")), _e(s.get("bias")), _e(s.get("coverage80"))]
        for g, s in by.items()
        if s.get("n_cases")
    ]


def render(p: dict[str, Any]) -> str:
    c = p["calibration"]
    a, b, cc, so = p["test_a"], p["test_b"], p["check_c"], p["sellout_vs_not"]

    def tot(xs: list[float]) -> float:
        return sum(xs) or 1.0

    start_rows = [
        [
            h,
            fmt.pct(rf / tot(c["real_fit_start_counts"]), 1),
            fmt.pct(fw / tot(c["fake_window_start_counts"]), 1),
            fmt.pct(rw / tot(c["real_window_start_counts"]), 1),
        ]
        for h, rf, fw, rw in zip(
            c["start_hours"],
            c["real_fit_start_counts"],
            c["fake_window_start_counts"],
            c["real_window_start_counts"],
            strict=True,
        )
    ]
    ac = a["counts"]
    dirty = " (uncommitted changes)" if p["code"].get("dirty") else ""
    missed_share = a["missed_in_runout_hour"]["share_of_scored_hidden_demand"]
    lines = [
        "# FreshCast demand recovery evaluation",
        "",
        f"**{p['stage']}.** Window: `{p['window']}`. Series: {p['n_series']:,}. "
        f"Code `{p['code']['commit'][:7]}`{dirty}. "
        "Train split only; eval and the Test window were not read.",
        "",
        "Fully in-stock days may differ from real stockout days (Module 2, Q5): every result here "
        "measures recovery on fake stockouts and may not transfer exactly to real ones.",
        "",
        "## Test A calibration: start hours, real vs fake",
        "",
        f"R ~ lognormal, median {c['r_median']:.3f}, sigma {c['r_sigma']:.3f}, fitted on Fit only "
        f"({c['calibration_days']:,} days). KS distance: expected on Fit "
        f"**{c['ks_expected_on_fit']:.3f}**; realised Tune fake vs real Fit "
        f"**{c['ks_fake_window_vs_real_fit']:.3f}**; realised Tune fake vs real Tune "
        f"**{c['ks_fake_window_vs_real_window']:.3f}** (target <= 0.10).",
        "",
        *fmt.table(["start hour", "real (Fit)", "fake (Tune)", "real (Tune)"], start_rows),
        "",
        "## Test A: depletion test days",
        "",
        *fmt.table(["measure", "days"], [[k.replace("_", " "), f"{v:,}"] for k, v in ac.items()]),
        "",
        "## Demand on sell-out days vs other days (Test A, Tune)",
        "",
        f"Actual / expected day demand: **{so['actual_over_expected_sold_out']:.3f}** on days that "
        f"ran out vs **{so['actual_over_expected_not_sold_out']:.3f}** on days that did not; ratio "
        f"{_e(so['ratio_sold_out_vs_not'], pct=False)} (store bootstrap). Mean actual day demand "
        f"{fmt.num(so['mean_actual_sold_out'], 3)} vs {fmt.num(so['mean_actual_not_sold_out'], 3)} "
        f"({so['days_sold_out']:,} vs {so['days_not_sold_out']:,} days). Busier-than-expected days "
        "run out by construction, so Test A cases are busier than average days.",
        "",
        "## Results (Tune)",
        "",
        "Test A (depletion; scored hours after the run-out hour only):",
        "",
        *fmt.table(
            ["method", "cases", "WAPE", "bias", "hourly WAPE", "80% coverage"], _results_rows(a)
        ),
        "",
        f"- WAPE(2) - WAPE(1): {_e(a.get('wape_2_minus_1'))} (paired store bootstrap).",
        f"- Demand missed inside the run-out hour (not scored, never shown to methods as partial): "
        f"{fmt.num(a['missed_in_runout_hour']['total'], 1)} = "
        f"{fmt.pct(missed_share)} of scored hidden demand.",
        "",
        "Test B (real stockout patterns copied onto fully in-stock days):",
        "",
        *fmt.table(
            ["method", "cases", "WAPE", "bias", "hourly WAPE", "80% coverage"], _results_rows(b)
        ),
        "",
        f"- WAPE(2) - WAPE(1): {_e(b.get('wape_2_minus_1'))} (paired store bootstrap). "
        f"Days without a donor pattern: {b['counts'].get('no_donor', 0):,}.",
        "",
        "Test B by pattern (method 2):",
        "",
        *fmt.table(
            ["pattern", "cases", "WAPE", "bias", "80% coverage"], _by_rows(b, "2", "pattern")
        ),
        "",
        "Method 2 by first hidden hour, Test A:",
        "",
        *fmt.table(
            ["start hour", "cases", "WAPE", "bias", "80% coverage"], _by_rows(a, "2", "start_hour")
        ),
        "",
    ]
    for group in ("data_tier", "demand_type", "discount_zero_segment"):
        lines += [f"Method 2 by {group.replace('_', ' ')}, Test A / Test B:", ""]
        lines += fmt.table(
            ["group (A)", "cases", "WAPE", "bias", "80% coverage"], _by_rows(a, "2", group)
        )
        lines += [""]
        lines += fmt.table(
            ["group (B)", "cases", "WAPE", "bias", "80% coverage"], _by_rows(b, "2", group)
        )
        lines += [""]
    m2c = cc["methods"].get("2", {}).get("overall", {})
    lines += [
        "## Check C (diagnostic only, no target): real stockout days",
        "",
        "In-stock hours ending >= 3 h before the first real stockout were hidden and recovered "
        "with "
        f"method 2: bias {_e(m2c.get('bias'))}, WAPE {_e(m2c.get('wape'))} "
        f"({m2c.get('n_cases', 0):,} days of {cc['counts'].get('real_stockout_days', 0):,} real "
        "stockout days). Selection affects this too: these days were chosen because they ran out.",
        "",
        "## Run",
        "",
        f"- Run time {p['runtime_seconds']['total']} s (load {p['runtime_seconds']['load']} s); "
        f"peak RSS {p['peak_rss_mb']:,} MB.",
        f"- Method 2 history use (Test A): {a['methods'].get('2', {}).get('info', {})}.",
        "",
    ]
    return "\n".join(lines)


def write(payload: dict[str, Any], reports_dir: Path) -> list[Path]:
    js, md = reports_dir / "demand_recovery.json", reports_dir / "demand_recovery.md"
    atomic_write_text(js, json.dumps(payload, indent=2, default=str) + "\n")
    atomic_write_text(md, render(payload))
    return [md, js]
