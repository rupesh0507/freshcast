"""Decisions taken from evidence, committed before the analyses that depend on them.

MODELLED_HOURS (Q1). Rule fixed before running (q1_hours.SALES_SHARE_THRESHOLD): model an hour
if it carries >= 1% of all train sales. Evidence from the full train run at commit 66d8508
(reports/stockout_analysis.json, question q1):
  - hours 5..22 each carry >= 1% of train sales; hours 23 and 0..4 carry 0.22%-0.85% each.
    Hours 5 (1.02%) and 22 (1.05%) clear the line narrowly; at 2% the set would be 6..20.
  - night hours (0-5, 22-23) carry 4.81% of sales (95% CI 4.72%-4.90%, store bootstrap);
    an in-stock night hour sells 0.102x an in-stock daytime hour (CI 0.100-0.103).
  - flags climb from 5% at 07:00 to 41% at 21:00 and stay high overnight; episodes most often
    start at 17:00 and end at 05:00, i.e. evening sell-outs carried through to the morning
    restock. 0 of 898 stores have nearly all series flagged at night, so no store pattern
    looks like "closed at night".
Q4-Q7 use these hours. Hours outside them stay in the data and are reported, not deleted.
"""

from __future__ import annotations

MODELLED_HOURS: tuple[int, ...] = tuple(range(5, 23))  # 05:00-22:59, 18 hours
DECIDED_AT_COMMIT = "66d8508"
