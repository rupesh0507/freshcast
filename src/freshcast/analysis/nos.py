"""Coverage of the "possibly not on sale" label (defined in dbt/models/analysis/ana_nos_day.sql
before any results: >= 7 consecutive days with all daytime hours 6..21 out of stock)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from freshcast.analysis import fmt
from freshcast.analysis.db import AnalysisDB
from freshcast.analysis.decisions import MODELLED_HOURS


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    return dict(db.rows("nos_summary", hours=MODELLED_HOURS)[0])


def render(r: dict[str, Any]) -> str:
    share_series = r["nos_series"] / r["all_series"] if r["all_series"] else None
    share_hours = (
        r["nos_flagged_hours"] / r["all_flagged_hours"] if r["all_flagged_hours"] else None
    )
    share_mod = (
        r["nos_flagged_modelled_hours"] / r["all_flagged_modelled_hours"]
        if r["all_flagged_modelled_hours"]
        else None
    )
    return "\n".join(
        [
            '## Label: "possibly not on sale"',
            "",
            "Defined before any results: 7 or more consecutive train days on which every daytime "
            "hour (6-21) is out of stock. All hours of those days carry the label. It is a label, "
            "not proof of delisting; no data is removed. Q4, Q6 and Q7 are shown with and "
            "without these periods.",
            "",
            *fmt.table(
                ["measure", "value"],
                [
                    [
                        "series with any labelled period",
                        f"{r['nos_series']:,} of {r['all_series']:,} ({fmt.pct(share_series)})",
                    ],
                    ["labelled series-days", f"{r['nos_days']:,}"],
                    ["longest labelled run", f"{r['longest_run_days']} days"],
                    [
                        "flagged hours inside labelled periods",
                        f"{r['nos_flagged_hours']:,} of {r['all_flagged_hours']:,} "
                        f"({fmt.pct(share_hours)})",
                    ],
                    [
                        "... within modelled hours",
                        f"{r['nos_flagged_modelled_hours']:,} of "
                        f"{r['all_flagged_modelled_hours']:,} ({fmt.pct(share_mod)})",
                    ],
                ],
            ),
            "",
        ]
    )
