"""Low-confidence labels for recovered demand (ADR 0003, fixed from Tune before the Test).

A label only: no row is removed or changed. A recovered series-day is low confidence if:
  - category: its first-level category had >= 300 Tune Test A cases and method 3's absolute
    Tune Test A bias above 25% (reports/demand_recovery.json, code e64f5b2): categories
    5 (-30.0%), 7 (+25.6%), 15 (-60.4%), 16 (+26.3%), 22 (-25.05%), 23 (-27.7%);
  - late_stockout: the stockout's first hidden (flagged) hour is 20:00 or later;
  - short_history: one of the first 14 train days.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from freshcast.recovery.windows import FIRST_HOUR, MIN_HISTORY_DAYS

LOW_CONFIDENCE_CATEGORIES = frozenset({5, 7, 15, 16, 22, 23})
LATE_FIRST_HIDDEN_HOUR = 20
SHORT_HISTORY_DAYS = MIN_HISTORY_DAYS
LABELS = ("category", "late_stockout", "short_history")


def low_confidence(
    category: npt.NDArray[np.int64],
    first_hidden_index: npt.NDArray[np.int64],
    day_index: npt.NDArray[np.int64],
) -> dict[str, npt.NDArray[np.bool_]]:
    """Per series-day flags for each reason, plus 'any'."""
    out = {
        "category": np.isin(category, sorted(LOW_CONFIDENCE_CATEGORIES)),
        "late_stockout": FIRST_HOUR + first_hidden_index >= LATE_FIRST_HIDDEN_HOUR,
        "short_history": day_index < SHORT_HISTORY_DAYS,
    }
    out["any"] = out["category"] | out["late_stockout"] | out["short_history"]
    return out
