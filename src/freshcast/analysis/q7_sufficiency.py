"""Q7: which series have too little in-stock data to recover demand reliably?

Tiers, committed before seeing results (no series is excluded in this module). A "slot" is one
modelled hour of day; its observations are the train days on which that hour was in stock.
    sufficient   : every modelled slot has >= T in-stock observations
    partial      : at least half of the slots have >= T
    insufficient : fewer than half of the slots have >= T
Main T = 10; sensitivity at T = 5 and 20. Fully in-stock days are reported as information only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import charts, fmt
from freshcast.analysis.db import AnalysisDB
from freshcast.analysis.decisions import MODELLED_HOURS

T_MAIN = 10
THRESHOLDS = (5, 10, 20)
TIERS = ("sufficient", "partial", "insufficient")


def tier(slot_obs: list[int], t: int, n_slots: int) -> str:
    good = sum(1 for v in slot_obs if v >= t)
    if good == n_slots:
        return "sufficient"
    if good * 2 >= n_slots:
        return "partial"
    return "insufficient"


def _tiers(db: AnalysisDB, exclude_nos: int) -> dict[str, dict[str, str]]:
    obs: dict[int, list[int]] = defaultdict(list)
    for r in db.rows("q7_slots", hours=MODELLED_HOURS, exclude_nos=exclude_nos):
        obs[int(r["series_id"])].append(int(r["instock_obs"]))
    n = len(MODELLED_HOURS)
    # A series with no rows left (fully labelled) has zero observations in every slot.
    return {
        str(t): {str(s): tier(v + [0] * (n - len(v)), t, n) for s, v in obs.items()}
        for t in THRESHOLDS
    }


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    profile = db.rows("q7_profile")
    all_ids = [str(p["series_id"]) for p in profile]
    has_nos = {str(p["series_id"]) for p in profile if p["has_nos"]}
    out: dict[str, Any] = {"n_series": len(all_ids), "n_slots": len(MODELLED_HOURS)}
    for key, excl in (("all_hours", 0), ("excluding_possibly_not_on_sale", 1)):
        t = _tiers(db, excl)
        counts = {th: dict.fromkeys(TIERS, 0) for th in t}
        for th, by in t.items():
            for sid in all_ids:
                counts[th][by.get(sid, "insufficient")] += 1
        cross = Counter(t[str(T_MAIN)].get(s, "insufficient") for s in has_nos)
        out[key] = {
            "tier_counts": counts,
            "nos_series_by_tier_at_main": {k: cross.get(k, 0) for k in TIERS},
        }
    full = np.array([p["n_full_instock_days"] for p in profile], dtype=float)
    dt = Counter(p["demand_type"] for p in profile)
    out["full_instock_days"] = {
        "p10": float(np.quantile(full, 0.1)),
        "median": float(np.median(full)),
        "p90": float(np.quantile(full, 0.9)),
        "share_zero": float(np.mean(full == 0)),
        "share_below_14": float(np.mean(full < 14)),
    }
    out["demand_type_counts"] = dict(sorted(dt.items()))
    out["insufficient_data"] = {
        "count": dt.get("insufficient_data", 0),
        "share": dt.get("insufficient_data", 0) / len(profile) if profile else None,
    }
    out["nos_series"] = len(has_nos)
    out["figure"] = _chart(
        out["all_hours"]["tier_counts"], len(all_ids), fig_dir / "q7_tiers.png"
    ).name
    return out


def _chart(counts: dict[str, dict[str, int]], n: int, path: Path) -> Path:
    fig, (ax,) = charts.figure(width=8, height=3.4)
    colors = {
        "sufficient": "#86b6ef",
        "partial": "#2a78d6",
        "insufficient": "#104281",
    }  # ordinal blues
    x = np.arange(len(THRESHOLDS))
    for i, tname in enumerate(TIERS):
        vals = [100 * counts[str(t)][tname] / n for t in THRESHOLDS]
        ax.bar(
            x + (i - 1) * 0.27,
            vals,
            width=0.25,
            color=colors[tname],
            label=tname,
            edgecolor=charts.SURFACE,
            linewidth=1,
        )
        for xi, v in zip(x + (i - 1) * 0.27, vals, strict=True):
            ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=7, color=charts.INK_2)
    ax.set_xticks(
        x, [f">= {t} obs per slot" + (" (main)" if t == T_MAIN else "") for t in THRESHOLDS]
    )
    ax.set_ylabel("% of series", color=charts.INK_2, fontsize=9)
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8, labelcolor=charts.INK_2, ncols=3, loc="upper right")
    charts.title(
        ax,
        "How many series have enough in-stock data?",
        f"Tier by in-stock observations in each of {len(MODELLED_HOURS)} modelled hour slots",
    )
    return charts.save(fig, path)


def render(r: dict[str, Any]) -> str:
    n = r["n_series"]
    main_a = r["all_hours"]["tier_counts"][str(T_MAIN)]
    rows = []
    for key, label in (
        ("all_hours", "all"),
        ("excluding_possibly_not_on_sale", 'excl. "possibly not on sale"'),
    ):
        for t in THRESHOLDS:
            c = r[key]["tier_counts"][str(t)]
            rows.append([label, t] + [f"{c[k]:,} ({fmt.pct(c[k] / n, 1)})" for k in TIERS])
    fi = r["full_instock_days"]
    cross = r["all_hours"]["nos_series_by_tier_at_main"]
    idata = r["insufficient_data"]

    def share(tier_name: str) -> str:
        return fmt.pct(main_a[tier_name] / n, 1)

    return "\n".join(
        [
            "## Q7. Which series have too little in-stock data to recover demand reliably?",
            "",
            f"**Answer.** At the main threshold (>= {T_MAIN} in-stock observations per modelled "
            f"hour slot): **{main_a['sufficient']:,} sufficient** ({share('sufficient')}), "
            f"**{main_a['partial']:,} partial** ({share('partial')}), "
            f"**{main_a['insufficient']:,} insufficient** ({share('insufficient')}) "
            f"of {n:,} series. No series is excluded in this module.",
            "",
            f"![Q7 chart](figures/{r['figure']})",
            "",
            *fmt.table(["variant", "threshold", *TIERS], rows),
            "",
            f'- Series carrying a "possibly not on sale" period ({r["nos_series"]:,}) by tier at '
            f"T = {T_MAIN}: sufficient {cross['sufficient']:,}, partial {cross['partial']:,}, "
            f"insufficient {cross['insufficient']:,}.",
            "- Excluding labelled periods cannot raise in-stock counts (those hours are all out of "
            "stock), so tiers with and without the label are expected to match; they are shown "
            "to confirm it.",
            f"- Fully in-stock days (information only): p10 {fi['p10']:.0f}, median "
            f"{fi['median']:.0f}, p90 {fi['p90']:.0f} of 90; {fmt.pct(fi['share_zero'], 1)} of "
            f"series have none; {fmt.pct(fi['share_below_14'], 1)} have fewer than 14.",
            f"- mart_series_profile demand_type = insufficient_data: **{idata['count']:,} series "
            f"({fmt.pct(idata['share'], 1)})** (rule: < 14 fully in-stock days or < 5 non-zero "
            f"days among them). All demand types: {r['demand_type_counts']}.",
            "- An item that sells out every evening keeps morning slots well observed and can "
            "still reach partial: it is not excluded.",
            "",
        ]
    )
