"""Q4: how much lower are observed sales in stockout hours than in comparable in-stock hours?

Matched groups (cells) = series x hour of day x day type (holiday_flag), modelled hours only.
Weighting: each cell is weighted by its number of stockout hours:
    ratio = sum_c (observed sales in stockout hours of c)
          / sum_c (n_stockout_c * mean in-stock sale_c)
This compares what was SOLD in stockout hours with what the same series sold, on average, in the
same hour and day type when in stock. It does NOT measure demand lost: stockout-hour sales are a
lower bound, and in-stock hours are not a perfect counterfactual.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import charts, fmt
from freshcast.analysis.bootstrap import cluster_ratio
from freshcast.analysis.db import AnalysisDB
from freshcast.analysis.decisions import MODELLED_HOURS


def _variant(db: AnalysisDB, exclude_nos: int) -> dict[str, Any]:
    s = db.columns("q4_store_sums", hours=MODELLED_HOURS, exclude_nos=exclude_nos)
    e = cluster_ratio(s["num"], s["den"], "store").as_dict()
    used = float(np.sum(s["oos_hours_used"]))
    unmatched = float(np.sum(s["oos_hours_no_instock_match"]))
    return {
        "ratio": e,
        "cells_used": int(np.sum(s["cells_used"])),
        "stockout_hours_used": int(used),
        "stockout_hours_without_instock_match": int(unmatched),
        "share_stockout_hours_matched": used / (used + unmatched) if used + unmatched else None,
    }


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "all_hours": _variant(db, 0),
        "excluding_possibly_not_on_sale": _variant(db, 1),
    }
    result["figure"] = _chart(result, fig_dir / "q4_censored.png").name
    return result


def _chart(r: dict[str, Any], path: Path) -> Path:
    fig, (ax,) = charts.figure(width=8, height=2.6)
    labels = ["all modelled hours", 'excluding "possibly not on sale"']
    for y, key in enumerate(["all_hours", "excluding_possibly_not_on_sale"]):
        e = r[key]["ratio"]
        ax.plot([e["ci95_lo"], e["ci95_hi"]], [y, y], color=charts.BLUE, linewidth=2)
        ax.plot(e["value"], y, "o", color=charts.BLUE, markersize=8)
        ax.text(e["ci95_hi"], y + 0.18, f" {e['value']:.3f}", color=charts.INK, fontsize=9)
    ax.set_yticks([0, 1], labels)
    ax.set_ylim(-0.6, 1.6)
    top = max(r[k]["ratio"]["ci95_hi"] for k in ("all_hours", "excluding_possibly_not_on_sale"))
    ax.set_xlim(0, max(top * 1.4, 0.05))
    ax.grid(axis="x", color=charts.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(
        "observed sales in stockout hours / matched in-stock sales", color=charts.INK_2, fontsize=9
    )
    charts.title(
        ax,
        "How much lower are observed sales in stockout hours?",
        "Ratio with 95% CI (store bootstrap); 1.0 would mean no difference",
    )
    return charts.save(fig, path)


def render(r: dict[str, Any]) -> str:
    a, b = r["all_hours"], r["excluding_possibly_not_on_sale"]
    rows = [
        [
            label,
            fmt.est(v["ratio"]),
            f"{v['cells_used']:,}",
            f"{v['stockout_hours_used']:,}",
            f"{v['stockout_hours_without_instock_match']:,}",
            fmt.pct(v["share_stockout_hours_matched"]),
        ]
        for label, v in (("all modelled hours", a), ('excluding "possibly not on sale"', b))
    ]
    return "\n".join(
        [
            "## Q4. How much lower are sales in stockout hours (same series, hour, day type)?",
            "",
            f"**Answer.** Observed sales in stockout hours are **{a['ratio']['value']:.3f}x** the "
            f"matched in-stock level (95% CI {a['ratio']['ci95_lo']:.3f} to "
            f"{a['ratio']['ci95_hi']:.3f}, store bootstrap), i.e. about "
            f'{fmt.pct(1 - a["ratio"]["value"], 1)} lower. Excluding "possibly not on sale" '
            f"periods: {b['ratio']['value']:.3f}x. **This ratio does not measure demand lost.**",
            "",
            f"![Q4 chart](figures/{r['figure']})",
            "",
            *fmt.table(
                [
                    "variant",
                    "ratio (95% CI)",
                    "matched cells",
                    "stockout hours used",
                    "stockout hours with no in-stock match",
                    "share matched",
                ],
                rows,
            ),
            "",
            "- Weighting: each series x hour x day-type cell is weighted by its number of stockout "
            "hours: ratio = sum(stockout-hour sales) / sum(n_stockout x cell's mean in-stock "
            "sale).",
            "- Day type = holiday_flag (see Q2 for what it does and does not match). Modelled "
            f"hours only ({fmt.hours(list(MODELLED_HOURS))}).",
            "- Assumptions and limits: in-stock hours of the same cell stand in for what the "
            "stockout hours would have sold; demand may differ on days that sell out (Q5), so "
            "this is a comparison of observed sales, not an estimate of lost demand.",
            "",
        ]
    )
