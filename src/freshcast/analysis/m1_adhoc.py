"""Module 1 ad hoc figures, re-derived from tracked SQL over the train-only views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from freshcast.analysis import fmt
from freshcast.analysis.db import AnalysisDB

# Values recorded in docs/data_dictionary.md from Module 1's one-off queries (raw train file).
DICTIONARY: dict[str, float] = {
    "discount_zero_rows": 16039,
    "discount_zero_series": 239,
    "discount_zero_whole_series": 114,
    "mean_sale_discount_zero": 14.48,
    "mean_sale_discount_other": 0.95,
    "discount_above_one_rows": 34,
    "max_discount": 1.088,
    "oos_daytime_hours_with_sale": 417269,
    "oos_daytime_hours": 14311536,
    "share_daily_multiple_of_0_1": 0.9787,
    "min_positive_daily_sale": 0.06,
    "min_positive_hourly_sale": 0.04,
    "night_flag_share": 0.3490,
    "holiday_flag_mean": 0.344,
    "activity_flag_mean": 0.378,
}


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    return dict(db.rows("m1_adhoc")[0])


def render(r: dict[str, Any]) -> str:
    rows = []
    for k, documented in DICTIONARY.items():
        v = r.get(k)
        shown = f"{v:,}" if isinstance(v, int) else fmt.num(v, 4)
        rows.append([k, shown, f"{documented:,}" if float(documented).is_integer() else documented])
    return "\n".join(
        [
            "## Appendix: Module 1 ad hoc figures, now tracked",
            "",
            "The one-off queries behind docs/data_dictionary.md now live in "
            "`src/freshcast/analysis/sql/m1_adhoc.sql` and run on the train-only views:",
            "",
            *fmt.table(["figure", "re-derived", "data dictionary"], rows),
            "",
        ]
    )
