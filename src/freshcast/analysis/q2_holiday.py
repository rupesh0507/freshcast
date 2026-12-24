"""Q2: does holiday_flag equal weekends plus public holidays? Tested date by date (train).

Reference calendar: the official State Council notice, not the `holidays` package.
  国务院办公厅关于2024年部分节假日安排的通知 (2023-10-25),
  https://www.gov.cn/zhengce/content/202310/content_6911527.htm
ASSUMPTION: the dataset card never names the country; Dingdong is a Chinese grocer, so the
China calendar is used. The rule is not adjusted to force a match.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from freshcast.analysis import charts, fmt
from freshcast.analysis.db import AnalysisDB

SOURCE = "https://www.gov.cn/zhengce/content/202310/content_6911527.htm"


def _span(a: date, b: date) -> set[date]:
    return {a + timedelta(days=i) for i in range((b - a).days + 1)}


# Official 2024 days off and make-up working days (all of 2024, from the notice).
OFFICIAL_DAYS_OFF_2024: set[date] = (
    {date(2024, 1, 1)}
    | _span(date(2024, 2, 10), date(2024, 2, 17))
    | _span(date(2024, 4, 4), date(2024, 4, 6))
    | _span(date(2024, 5, 1), date(2024, 5, 5))
    | {date(2024, 6, 10)}
    | _span(date(2024, 9, 15), date(2024, 9, 17))
    | _span(date(2024, 10, 1), date(2024, 10, 7))
)
OFFICIAL_MAKEUP_WORKDAYS_2024: set[date] = {
    date(2024, 2, 4),
    date(2024, 2, 18),
    date(2024, 4, 7),
    date(2024, 4, 28),
    date(2024, 5, 11),
    date(2024, 9, 14),
    date(2024, 9, 29),
    date(2024, 10, 12),
}


def package_vs_official(lo: date, hi: date) -> dict[str, list[str]]:
    import holidays

    pkg = {d for d in holidays.country_holidays("CN", years=2024) if lo <= d <= hi}
    off = {d for d in OFFICIAL_DAYS_OFF_2024 if lo <= d <= hi}
    mk = {d for d in OFFICIAL_MAKEUP_WORKDAYS_2024 if lo <= d <= hi}

    def iso(s: set[date]) -> list[str]:
        return sorted(d.isoformat() for d in s)

    return {
        "official_days_off_missing_from_package": iso(off - pkg),
        "package_days_not_official": iso(pkg - off),
        "official_makeup_workdays_not_representable_in_package": iso(mk),
    }


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    rows = db.rows("q2_dates")
    days: list[dict[str, Any]] = []
    for r in rows:
        d: date = r["dt"]
        weekend = bool(r["is_weekend"])
        rule_a = weekend or d in OFFICIAL_DAYS_OFF_2024
        rule_b = rule_a and d not in OFFICIAL_MAKEUP_WORKDAYS_2024
        days.append(
            {
                "dt": d.isoformat(),
                "dow": int(r["iso_dow"]),
                "consistent": bool(r["holiday_flag_consistent"]),
                "share": float(r["holiday_flag_share"]),
                "data_flag": int(r["holiday_flag_max"]) if r["holiday_flag_consistent"] else None,
                "weekend": weekend,
                "official_day_off": d in OFFICIAL_DAYS_OFF_2024,
                "makeup_workday": d in OFFICIAL_MAKEUP_WORKDAYS_2024,
                "rule_a": rule_a,
                "rule_b": rule_b,
            }
        )
    consistent = [x for x in days if x["consistent"]]

    def mismatches(rule: str) -> list[dict[str, Any]]:
        return [x for x in consistent if bool(x["data_flag"]) != x[rule]]

    lo, hi = date.fromisoformat(days[0]["dt"]), date.fromisoformat(days[-1]["dt"])
    result: dict[str, Any] = {
        "n_dates": len(days),
        "n_inconsistent_dates": len(days) - len(consistent),
        "inconsistent_dates": [x for x in days if not x["consistent"]],
        "data_flagged_days": sum(1 for x in consistent if x["data_flag"]),
        "rule_a_days": sum(1 for x in days if x["rule_a"]),
        "rule_b_days": sum(1 for x in days if x["rule_b"]),
        "rule_a_mismatches": mismatches("rule_a"),
        "rule_b_mismatches": mismatches("rule_b"),
        "package_vs_official": package_vs_official(lo, hi),
        "days": days,
        "source": SOURCE,
    }
    result["figure"] = _chart(days, fig_dir / "q2_holiday.png").name
    return result


def _chart(days: list[dict[str, Any]], path: Path) -> Path:
    fig, (ax,) = charts.figure(width=10, height=2.6)
    ax.grid(False)
    rows = [
        ("data: holiday_flag", "data_flag"),
        ("weekend + holidays", "rule_a"),
        ("... minus make-up days", "rule_b"),
    ]
    for y, (_, key) in enumerate(rows):
        for i, x in enumerate(days):
            on = bool(x[key]) if x[key] is not None else False
            ax.add_patch(matplotlib_rect(i, 2 - y, on, x[key] is None))
            if key != "data_flag" and x["data_flag"] is not None and bool(x["data_flag"]) != on:
                ax.plot(
                    i + 0.45,
                    2 - y + 0.4,
                    marker="x",
                    color=charts.ORANGE,
                    markersize=5,
                    markeredgewidth=1.5,
                )
    ax.set_xlim(-0.5, len(days))
    ax.set_ylim(-0.2, 3.1)
    ax.set_yticks([2.4, 1.4, 0.4], [label for label, _ in rows])
    ticks = [i for i, x in enumerate(days) if x["dt"].endswith("-01")]
    ax.set_xticks(ticks, [days[i]["dt"][:7] for i in ticks])
    ax.spines["left"].set_visible(False)
    charts.title(
        ax,
        "Does holiday_flag follow the calendar?",
        "Blue = flagged / holiday, orange x = rule disagrees with the data",
    )
    return charts.save(fig, path)


def matplotlib_rect(x: float, y: float, on: bool, unknown: bool) -> Any:
    from matplotlib.patches import Rectangle

    color = charts.GRAY if unknown else (charts.BLUE if on else charts.GRID)
    return Rectangle((x, y), 0.9, 0.8, color=color, linewidth=0)


def render(r: dict[str, Any]) -> str:
    a, b = r["rule_a_mismatches"], r["rule_b_mismatches"]
    pv = r["package_vs_official"]
    missing = pv["official_days_off_missing_from_package"]
    extra = pv["package_days_not_official"]
    makeup = pv["official_makeup_workdays_not_representable_in_package"]
    lines = [
        "## Q2. Does holiday_flag equal weekends plus public holidays?",
        "",
        f"**Answer.** No exact match. The data flags **{r['data_flagged_days']}** of "
        f"{r['n_dates']} train dates ({r['n_inconsistent_dates']} dates have rows that "
        f"disagree). Weekends + official holidays gives **{r['rule_a_days']}** days "
        f"({len(a)} mismatches); removing official make-up workdays gives "
        f"**{r['rule_b_days']}** ({len(b)} mismatches). Rules were not adjusted to fit. "
        "Assumption: China calendar (country not stated on the card).",
        "",
        f"![Q2 chart](figures/{r['figure']})",
        "",
        "Every mismatched date (consistent dates only):",
        "",
    ]
    rows = []
    for rule, ms in (("weekend + holidays", a), ("minus make-up workdays", b)):
        rows += [
            [rule, m["dt"], _dow(m["dow"]), m["data_flag"], int(m[_key(rule)]), _why(m)] for m in ms
        ]
    lines += fmt.table(["rule", "date", "day", "data flag", "rule says", "calendar note"], rows)
    if r["inconsistent_dates"]:
        lines += ["", "Dates where rows disagree on holiday_flag:", ""]
        lines += fmt.table(
            ["date", "share of rows flagged"],
            [[x["dt"], fmt.pct(x["share"])] for x in r["inconsistent_dates"]],
        )
    lines += [
        "",
        f"- `holidays` 0.111 vs the official notice ({r['source']}), train window: official "
        f"days off missing from the package: {missing or 'none'}; "
        f"package days not in the notice: {extra or 'none'}; make-up "
        f"workdays the package cannot represent: {makeup}.",
        f"- n = {r['n_dates']} train dates. Deterministic comparison, no sampling.",
        "- Limits: holiday_flag may also cover local events or another definition; unresolved.",
        "",
    ]
    return "\n".join(lines)


def _dow(i: int) -> str:
    return ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i - 1]


def _key(rule: str) -> str:
    return "rule_a" if rule.startswith("weekend") else "rule_b"


def _why(m: dict[str, Any]) -> str:
    parts = []
    if m["weekend"]:
        parts.append("weekend")
    if m["official_day_off"]:
        parts.append("official day off")
    if m["makeup_workday"]:
        parts.append("official make-up workday")
    return ", ".join(parts) or "ordinary weekday"
