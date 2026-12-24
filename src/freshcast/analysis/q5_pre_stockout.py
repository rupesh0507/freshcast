"""Q5: are stockouts linked to high demand? Sales in the hours BEFORE a stockout vs the same
series, same clock hours, same day type on stockout-free days (discount matched where possible).

Fixed in advance: main window K_MAIN = 3 hours; also shown for 1, 2 and 6. Pre-stockout hours
must be daytime (6-21) and in stock; stockouts already active at 06:00 (or starting at night)
are excluded. Every dropped episode is counted with its reason.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import charts, fmt
from freshcast.analysis.bootstrap import cluster_ratio
from freshcast.analysis.db import AnalysisDB

K_MAIN = 3
WINDOWS = (1, 2, 3, 6)
STATUSES = (
    "used",
    "left_censored",
    "starts_outside_day",
    "window_before_6",
    "pre_hours_not_instock",
    "no_control_day",
)


def _window(db: AnalysisDB, k: int) -> dict[str, Any]:
    rows = db.rows("q5_pre_stockout", k=k)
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
        "k": k,
        "ratio_pre_over_control": est,
        "episodes_total": total,
        "episodes_by_status": {s: counts.get(s, 0) for s in STATUSES},
        "discount_matched_share_of_used": matched / counts["used"] if counts["used"] else None,
    }


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    windows = {str(k): _window(db, k) for k in WINDOWS}
    result = {"k_main": K_MAIN, "windows": windows}
    result["figure"] = _chart(windows, fig_dir / "q5_pre_stockout.png").name
    return result


def _chart(w: dict[str, Any], path: Path) -> Path:
    fig, (ax,) = charts.figure(width=8, height=3.0)
    ks = [k for k in WINDOWS if w[str(k)]["ratio_pre_over_control"]]
    for i, k in enumerate(ks):
        e = w[str(k)]["ratio_pre_over_control"]
        color = charts.BLUE if k == K_MAIN else charts.GRAY
        ax.plot([e["ci95_lo"], e["ci95_hi"]], [i, i], color=color, linewidth=2)
        ax.plot(e["value"], i, "o", color=color, markersize=8)
        ax.text(e["ci95_hi"], i + 0.2, f" {e['value']:.3f}", color=charts.INK, fontsize=9)
    ax.axvline(1.0, color=charts.INK_2, linewidth=1, linestyle="--")
    ax.set_yticks(
        range(len(ks)), [f"{k} h before" + (" (main)" if k == K_MAIN else "") for k in ks]
    )
    ax.set_ylim(-0.6, len(ks) - 0.4)
    ax.grid(axis="x", color=charts.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(
        "pre-stockout sales / same hours on stockout-free days", color=charts.INK_2, fontsize=9
    )
    charts.title(
        ax,
        "Do sales run high before a stockout starts?",
        "Ratio with 95% CI (store bootstrap); dashed line = no difference",
    )
    return charts.save(fig, path)


def render(r: dict[str, Any]) -> str:
    main = r["windows"][str(r["k_main"])]
    e = main["ratio_pre_over_control"]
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
    head = (
        f"**Answer.** In the {r['k_main']} hours before a stockout starts, the series sold "
        f"**{e['value']:.3f}x** what it sold in the same hours on stockout-free days of the same "
        f"day type (95% CI {e['ci95_lo']:.3f} to {e['ci95_hi']:.3f}, store bootstrap; "
        f"{main['episodes_by_status']['used']:,} episodes)."
        if e
        else "**Answer.** Not enough eligible episodes."
    )
    return "\n".join(
        [
            "## Q5. Are stockouts linked to high demand before they start?",
            "",
            head + " An association only: it does not show that high demand caused the stockout.",
            "",
            f"![Q5 chart](figures/{r['figure']})",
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
            "- Main window fixed at 3 hours before seeing results; 1, 2 and 6 shown for "
            "sensitivity. Pre-hours must be daytime (6-21) and in stock on the episode day.",
            "- Control days: same series, same day type (holiday_flag), no flagged hour in 6-22; "
            "matched on discount bucket (status + discount rounded to 0.05) when such a day "
            "exists.",
            "- Limits: control days are fully in-stock days, which may be lower-demand days, so "
            "the ratio can overstate the pre-stockout lift. Sales are normalised.",
            "",
        ]
    )
