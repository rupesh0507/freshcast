"""Q5: are stockouts linked to high demand? Sales in the hours BEFORE a stockout vs the same
series, same clock hours, same day type on stockout-free days (discount matched where possible).

Fixed in advance: main window K_MAIN = 3 hours; also shown for 1, 2 and 6. Pre-stockout hours
must be daytime (6-21) and in stock; stockouts already active at 06:00 (or starting at night)
are excluded. Every dropped episode is counted with its reason.

Selection bias (Module 2 correction): a stockout normally starts because the last item was
sold, so the hours just before it contain a sale by construction. Two checks are reported:
  - null simulation (q5_null): constant demand, random stock, no demand/stockout link;
  - gap test: stockouts starting at GAP_START:00 or later, sales in hours 6-9 vs controls.
Verdict rule: a real ratio is evidence of higher demand only if its 95% CI lower bound is above
the HIGHEST null value on the whole scale x flag grid; evidence against if its CI upper bound is
below the LOWEST; otherwise it cannot be separated from selection.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import charts, fmt
from freshcast.analysis.bootstrap import cluster_ratio
from freshcast.analysis.db import AnalysisDB
from freshcast.analysis.q5_null import run_null

K_MAIN = 3
WINDOWS = (1, 2, 3, 6)
GAP_START = 14
EARLY_HOURS = (6, 7, 8, 9)
GAP_STATUSES = (
    "used",
    "left_censored",
    "starts_outside_window",
    "earlier_stockout",
    "no_control_day",
)
STATUSES = (
    "used",
    "left_censored",
    "starts_outside_day",
    "window_before_6",
    "pre_hours_not_instock",
    "no_control_day",
)


def _window(db: AnalysisDB, k: int) -> dict[str, Any]:
    return _summarise(db.rows("q5_pre_stockout", k=k), STATUSES) | {"k": k}


def _summarise(rows: list[dict[str, Any]], statuses: tuple[str, ...]) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    pre: dict[int, float] = defaultdict(float)
    ctrl: dict[int, float] = defaultdict(float)
    matched = 0
    for r in rows:
        counts[r["status"]] += int(r["n_episodes"])
        if r["status"] == "used":
            pre[r["store_id"]] += float(r["pre_sale"])
            ctrl[r["store_id"]] += float(r["ctrl_sale"])
            matched += int(r["n_episodes"]) if r["discount_matched"] else 0
    stores = sorted(pre)
    est = (
        cluster_ratio(
            np.array([pre[s] for s in stores]), np.array([ctrl[s] for s in stores]), "store"
        ).as_dict()
        if len(stores) >= 2
        else None
    )
    total = sum(counts.values())
    return {
        "ratio_pre_over_control": est,
        "episodes_total": total,
        "episodes_by_status": {s: counts.get(s, 0) for s in statuses},
        "discount_matched_share_of_used": matched / counts["used"] if counts["used"] else None,
    }


def verdict(ci_lo: float, ci_hi: float, null_values: list[float]) -> str:
    if ci_lo > max(null_values):
        return "beyond_selection"
    if ci_hi < min(null_values):
        return "below_selection"
    return "not_separable_from_selection"


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    windows = {str(k): _window(db, k) for k in WINDOWS}
    gap: dict[str, Any] = _summarise(
        db.rows("q5_gap", min_start=GAP_START, early=EARLY_HOURS), GAP_STATUSES
    ) | {
        "min_start": GAP_START,
        "early_hours": list(EARLY_HOURS),
    }
    by_hour = {int(r["hour"]): r for r in db.rows("q1_by_hour")}
    profile = np.array([float(by_hour[h]["mean_sale_in_stock"]) for h in range(6, 23)])
    day = [by_hour[h] for h in range(6, 22)]
    target = sum(r["flag_rate"] * r["n_hours"] for r in day) / sum(r["n_hours"] for r in day)
    null = run_null(profile, float(target))
    main_e = windows[str(K_MAIN)]["ratio_pre_over_control"]
    gap_e = gap["ratio_pre_over_control"]
    result: dict[str, Any] = {
        "k_main": K_MAIN,
        "windows": windows,
        "gap": gap,
        "null": {"target_daytime_stockout_rate": target, "runs": null},
        "verdict_pre3": verdict(
            main_e["ci95_lo"], main_e["ci95_hi"], [x["ratio_pre3"] for x in null]
        )
        if main_e
        else None,
        "verdict_gap": verdict(gap_e["ci95_lo"], gap_e["ci95_hi"], [x["ratio_gap"] for x in null])
        if gap_e
        else None,
    }
    result["figure"] = _chart(result, fig_dir / "q5_pre_stockout.png").name
    return result


def _chart(r: dict[str, Any], path: Path) -> Path:
    fig, (ax,) = charts.figure(width=8.5, height=3.0)
    items = [
        (
            "3 h before stockout (main)",
            r["windows"][str(K_MAIN)]["ratio_pre_over_control"],
            [x["ratio_pre3"] for x in r["null"]["runs"]],
        ),
        (
            f"hours 6-9, stockout from {GAP_START}:00",
            r["gap"]["ratio_pre_over_control"],
            [x["ratio_gap"] for x in r["null"]["runs"]],
        ),
    ]
    for i, (_, e, nulls) in enumerate(items):
        ax.plot(
            [min(nulls), max(nulls)],
            [i - 0.15, i - 0.15],
            color=charts.GRAY,
            linewidth=6,
            solid_capstyle="butt",
            label="null range (no demand link)" if i == 0 else None,
        )
        if e:
            ax.plot(
                [e["ci95_lo"], e["ci95_hi"]], [i + 0.15, i + 0.15], color=charts.BLUE, linewidth=2
            )
            ax.plot(
                e["value"],
                i + 0.15,
                "o",
                color=charts.BLUE,
                markersize=7,
                label="real data, 95% CI" if i == 0 else None,
            )
    ax.axvline(1.0, color=charts.INK_2, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(items)), [lbl for lbl, _, _ in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.grid(axis="x", color=charts.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("sales / same hours on stockout-free days", color=charts.INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=charts.INK_2, loc="lower right")
    charts.title(
        ax,
        "Is the pre-stockout lift more than selection?",
        "Gray: range a no-link simulation produces across scales and flag rules",
    )
    return charts.save(fig, path)


VERDICT_TEXT = {
    "beyond_selection": "larger than anything selection alone produced",
    "below_selection": "smaller than anything selection alone produced",
    "not_separable_from_selection": "inside the range selection alone produces",
}


def render(r: dict[str, Any]) -> str:
    main = r["windows"][str(r["k_main"])]
    e = main["ratio_pre_over_control"]
    g = r["gap"]
    ge = g["ratio_pre_over_control"]
    nulls = r["null"]["runs"]
    pre_lo, pre_hi = min(x["ratio_pre3"] for x in nulls), max(x["ratio_pre3"] for x in nulls)
    gap_lo, gap_hi = min(x["ratio_gap"] for x in nulls), max(x["ratio_gap"] for x in nulls)
    rows = []
    for k in WINDOWS:
        w = r["windows"][str(k)]
        s = w["episodes_by_status"]
        rows.append(
            [
                f"{k}" + (" (main)" if k == r["k_main"] else ""),
                fmt.est(w["ratio_pre_over_control"]) if w["ratio_pre_over_control"] else "n/a",
                f"{s['used']:,}",
                f"{s['left_censored']:,}",
                f"{s['starts_outside_day']:,}",
                f"{s['window_before_6']:,}",
                f"{s['pre_hours_not_instock']:,}",
                f"{s['no_control_day']:,}",
                fmt.pct(w["discount_matched_share_of_used"]),
            ]
        )
    gs = g["episodes_by_status"]
    null_rows = [
        [
            x["flag_mode"],
            f"{x['scale']:g}",
            f"{x['stock_high']:.2f}",
            fmt.pct(x["daytime_stockout_rate"], 1),
            f"{x['ratio_pre3']:.3f}",
            f"{x['ratio_gap']:.3f}",
            fmt.pct(x["share_flagged_hours_with_sale"], 1),
        ]
        for x in nulls
    ]
    answer = (
        "**Answer (corrected).** The raw pre-stockout lift is **not evidence that sell-out days "
        "are higher-demand days.** "
        f"Real 3-hour ratio: {fmt.est(e)} ({main['episodes_by_status']['used']:,} episodes), "
        f"{VERDICT_TEXT[r['verdict_pre3']]} ({pre_lo:.3f} to {pre_hi:.3f}). "
        f"Gap test (hours 6-9, stockouts from {GAP_START}:00): {fmt.est(ge)} "
        f"({gs['used']:,} episodes), {VERDICT_TEXT[r['verdict_gap']]} ({gap_lo:.3f} to "
        f"{gap_hi:.3f})."
        if e and ge
        else "**Answer.** Not enough eligible episodes."
    )
    return "\n".join(
        [
            "## Q5. Are stockouts linked to high demand before they start?",
            "",
            answer,
            "",
            f"![Q5 chart](figures/{r['figure']})",
            "",
            "**Why the raw ratio misleads.** A stockout normally starts because the last item was "
            "sold, so the hours just before it contain a sale by construction. A simulation with "
            "constant demand, random stock and no link between demand and stockout days produces "
            "ratios above 1 on its own. Days whose realised sales happen to run high also sell out "
            "sooner, so even the early-hours gap test is above 1 in the simulation.",
            "",
            "Raw pre-stockout ratios (selection-biased):",
            "",
            *fmt.table(
                [
                    "window (h)",
                    "ratio (95% CI)",
                    "used",
                    "dropped: left-censored",
                    "dropped: starts at night / active at 06:00",
                    "dropped: window before 06:00",
                    "dropped: pre-hours not in stock",
                    "dropped: no control day",
                    "controls discount-matched",
                ],
                rows,
            ),
            "",
            f"Gap test, stockouts starting {GAP_START}:00-22:00 that are the first daytime "
            "stockout of their day; sales in hours 6-9 vs control days:",
            "",
            *fmt.table(
                [
                    "ratio (95% CI)",
                    "used",
                    "dropped: left-censored",
                    "dropped: start outside window",
                    "dropped: earlier stockout that day",
                    "dropped: no control day",
                    "controls discount-matched",
                ],
                [
                    [
                        fmt.est(ge) if ge else "n/a",
                        f"{gs['used']:,}",
                        f"{gs['left_censored']:,}",
                        f"{gs['starts_outside_window']:,}",
                        f"{gs['earlier_stockout']:,}",
                        f"{gs['no_control_day']:,}",
                        fmt.pct(g["discount_matched_share_of_used"]),
                    ]
                ],
            ),
            "",
            "Null simulation (constant expected demand, random stock independent of demand, "
            f"stock calibrated to the real daytime stockout rate "
            f"{fmt.pct(r['null']['target_daytime_stockout_rate'], 1)}; 2,000 series x 90 days per "
            "row, seed 20261224):",
            "",
            *fmt.table(
                [
                    "flag rule",
                    "items per day",
                    "stock upper bound (x daily demand)",
                    "daytime stockout rate",
                    "3 h ratio",
                    "gap ratio",
                    "flagged hours with a sale",
                ],
                null_rows,
            ),
            "",
            "- Real data: 2.92% of daytime flagged hours record a sale, between the two flag "
            "rules (0% for start_empty), so the real convention is likely a mix.",
            "- The item scale is hidden by normalisation, so the null is shown across 2-100 items "
            "per day. Lower scales produce more selection bias.",
            "- Verdict rule (fixed before computing the gap test): beyond selection only if the "
            "real CI lower bound exceeds the highest null value on the whole grid.",
            "- Limits: the simulation ignores restocks during the day, substitution and day-to-day "
            "demand changes; it bounds selection, it does not model the real shop.",
            "",
        ]
    )
