"""Time windows for demand recovery (TRAIN split only) and the Test-once guard.

Fit 28 Mar-28 May, Tune 29 May-11 Jun, Test 12 Jun-25 Jun. Methods are chosen on Tune; Test is
used once, at the end, and only with an explicit `final=True`.
as_of = end of day d: an estimate for day d may use day d's own in-stock hours and any earlier
day, never a later day.
"""

from __future__ import annotations

from datetime import date

from freshcast.analysis.decisions import MODELLED_HOURS

FIT = (date(2024, 3, 28), date(2024, 5, 28))
TUNE = (date(2024, 5, 29), date(2024, 6, 11))
TEST = (date(2024, 6, 12), date(2024, 6, 25))
WINDOWS = {"fit": FIT, "tune": TUNE, "test": TEST}

HOURS = tuple(MODELLED_HOURS)  # 5..22
FIRST_HOUR = HOURS[0]
N_HOURS = len(HOURS)
MIN_HISTORY_DAYS = 14  # calibration days need at least this much history


class TestWindowError(RuntimeError):
    """Raised when code tries to read the Test window without final=True."""


def window_days(window: str, dates: list[date], final: bool = False) -> list[int]:
    """Indices into `dates` that fall inside the window."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}")
    if window == "test" and not final:
        raise TestWindowError("the Test window is used once, at the end, with final=True")
    lo, hi = WINDOWS[window]
    return [i for i, d in enumerate(dates) if lo <= d <= hi]
