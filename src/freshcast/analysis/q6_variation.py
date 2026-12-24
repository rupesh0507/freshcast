"""Q6: how do stockouts vary by hour, category, city, discount, activity and weather?

All results are ASSOCIATIONS, not causes. Stockout rate = share of modelled hours flagged.
Factor levels use a store bootstrap. Weather is compared WITHIN city (stores in a city share
weather): top vs bottom within-city tercile of each variable, pooled over cities, with a city
bootstrap. 18 cities means those intervals are rough.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import charts, fmt
from freshcast.analysis.bootstrap import cluster_bootstrap, cluster_ratio, difference_of_ratios
from freshcast.analysis.db import AnalysisDB, Fragment
from freshcast.analysis.decisions import MODELLED_HOURS

FACTORS: dict[str, Fragment] = {
    "hour": Fragment("hour"),
    "first_category": Fragment("first_category_id"),
    "city": Fragment("city_id"),
    "discount_status": Fragment("discount_status"),
    "discount_level": Fragment(
        "coalesce(cast(round(discount_clean * 10) / 10 as varchar), discount_status)"
    ),
    "activity_flag": Fragment("activity_flag"),
}
WEATHER: dict[str, Fragment] = {
    "precipitation": Fragment("precpt"),
    "temperature": Fragment("avg_temperature"),
    "humidity": Fragment("avg_humidity"),
    "wind": Fragment("avg_wind_level"),
}


def _levels(db: AnalysisDB, factor: Fragment, exclude_nos: int) -> list[dict[str, Any]]:
    rows = db.rows("q6_by_level", factor=factor, hours=MODELLED_HOURS, exclude_nos=exclude_nos)
    by: dict[Any, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for r in rows:
        by[r["level"]][0].append(float(r["flagged"]))
        by[r["level"]][1].append(float(r["n"]))
    out = []
    for level in sorted(by, key=lambda v: (str(type(v)), v)):
        f, n = map(np.array, by[level])
        e = cluster_ratio(f, n, "store").as_dict() if len(f) >= 2 else None
        out.append({"level": level, "stockout_rate": e, "hours": int(n.sum()), "stores": len(f)})
    return out


def _weather(db: AnalysisDB, var: Fragment, exclude_nos: int) -> dict[str, Any]:
    c = db.columns("q6_weather_city", var=var, hours=MODELLED_HOURS, exclude_nos=exclude_nos)
    diff = cluster_bootstrap(
        c, difference_of_ratios("hi_flagged", "hi_n", "lo_flagged", "lo_n"), "city"
    ).as_dict()
    spread = db.rows("q6_weather_spread", var=var)[0]
    return {
        "top_minus_bottom_tercile": diff,
        "rate_top": float(c["hi_flagged"].sum() / c["hi_n"].sum()),
        "rate_bottom": float(c["lo_flagged"].sum() / c["lo_n"].sum()),
        "city_dates_with_store_variation": int(spread["city_dates_with_store_variation"]),
        "city_dates": int(spread["city_dates"]),
    }


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, exclude in (("all_hours", 0), ("excluding_possibly_not_on_sale", 1)):
        result[key] = {
            "factors": {name: _levels(db, frag, exclude) for name, frag in FACTORS.items()},
            "weather": {name: _weather(db, frag, exclude) for name, frag in WEATHER.items()},
        }
    result["figure"] = _chart(result["all_hours"], fig_dir / "q6_variation.png").name
    return result


def _dots(
    ax: Any, items: list[tuple[str, dict[str, Any]]], title: str, as_pct: bool = True
) -> None:
    scale = 100 if as_pct else 1
    for i, (_, e) in enumerate(items):
        ax.plot(
            [scale * e["ci95_lo"], scale * e["ci95_hi"]], [i, i], color=charts.BLUE, linewidth=2
        )
        ax.plot(scale * e["value"], i, "o", color=charts.BLUE, markersize=5)
    ax.set_yticks(range(len(items)), [lbl for lbl, _ in items], fontsize=7)
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.grid(axis="x", color=charts.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", color=charts.INK, fontsize=9, fontweight="bold")


def _chart(r: dict[str, Any], path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 5.2))
    fig.patch.set_facecolor(charts.SURFACE)
    for ax in axes:
        ax.set_facecolor(charts.SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=charts.INK_2, labelsize=7)
    f = r["factors"]
    cats = sorted(
        (x for x in f["first_category"] if x["stockout_rate"]), key=lambda x: -x["hours"]
    )[:12]
    cats.sort(key=lambda x: x["stockout_rate"]["value"])
    _dots(
        axes[0],
        [(f"cat {x['level']}", x["stockout_rate"]) for x in cats],
        "Category (12 largest, by rate), % flagged",
    )
    cities = [x for x in f["city"] if x["stockout_rate"]]
    _dots(axes[1], [(f"city {x['level']}", x["stockout_rate"]) for x in cities], "City, % flagged")
    misc = [
        (f"activity={x['level']}", x["stockout_rate"])
        for x in f["activity_flag"]
        if x["stockout_rate"]
    ]
    misc += [
        (f"discount {x['level']}", x["stockout_rate"])
        for x in f["discount_status"]
        if x["stockout_rate"]
    ]
    _dots(axes[2], misc, "Activity / discount, % flagged")
    w = [(name, v["top_minus_bottom_tercile"]) for name, v in r["weather"].items()]
    _dots(axes[3], w, "Weather: top - bottom tercile\n(within city, points of %)")
    axes[3].axvline(0, color=charts.INK_2, linewidth=1, linestyle="--")
    fig.suptitle(
        "Where are stockouts more common? (associations, 95% CI)",
        x=0.01,
        ha="left",
        color=charts.INK,
        fontsize=11,
        fontweight="bold",
    )
    return charts.save(fig, path)


def render(r: dict[str, Any]) -> str:
    a, b = r["all_hours"], r["excluding_possibly_not_on_sale"]

    def spread(levels: list[dict[str, Any]]) -> str:
        ok = [x for x in levels if x["stockout_rate"]]
        if not ok:
            return "n/a"
        lo = min(ok, key=lambda x: x["stockout_rate"]["value"])
        hi = max(ok, key=lambda x: x["stockout_rate"]["value"])
        return (
            f"{fmt.pct(lo['stockout_rate']['value'])} ({lo['level']}) to "
            f"{fmt.pct(hi['stockout_rate']['value'])} ({hi['level']})"
        )

    rows = [[name, spread(a["factors"][name]), spread(b["factors"][name])] for name in FACTORS]
    lines = [
        "## Q6. How do stockouts vary by hour, category, city, discount, activity and weather?",
        "",
        "**Answer (associations, not causes).** Range of the stockout rate (share of modelled "
        "hours flagged) across levels of each factor, lowest to highest level:",
        "",
        *fmt.table(["factor", "all modelled hours", 'excluding "possibly not on sale"'], rows),
        "",
        f"![Q6 chart](figures/{r['figure']})",
        "",
    ]
    for key, label in (
        ("all_hours", "all modelled hours"),
        ("excluding_possibly_not_on_sale", 'excluding "possibly not on sale"'),
    ):
        f = r[key]["factors"]
        small = [
            [name, str(x["level"]), fmt.est(x["stockout_rate"], as_pct=True), f"{x['stores']:,}"]
            for name in ("activity_flag", "discount_status", "discount_level")
            for x in f[name]
            if x["stockout_rate"]
        ]
        lines += [
            f"Activity and discount levels, {label}:",
            "",
            *fmt.table(["factor", "level", "stockout rate (95% CI)", "stores"], small),
            "",
        ]
    wrows = []
    for key, label in (("all_hours", "all"), ("excluding_possibly_not_on_sale", "excl. NOS")):
        for name, v in r[key]["weather"].items():
            d = v["top_minus_bottom_tercile"]
            wrows.append(
                [
                    name,
                    label,
                    fmt.pct(v["rate_bottom"]),
                    fmt.pct(v["rate_top"]),
                    f"{100 * d['value']:+.2f} pts (95% CI {100 * d['ci95_lo']:+.2f} to "
                    f"{100 * d['ci95_hi']:+.2f})",
                    f"{v['city_dates_with_store_variation']} of {v['city_dates']}",
                ]
            )
    lines += [
        "Weather, compared within city (top vs bottom within-city tercile of daily values):",
        "",
        *fmt.table(
            [
                "variable",
                "variant",
                "rate, bottom tercile",
                "rate, top tercile",
                "difference (city bootstrap)",
                "city-dates where stores differ",
            ],
            wrows,
        ),
        "",
        "- Category and city rows: full per-level estimates are in stockout_analysis.json.",
        "- Bootstrap: stores for factor levels; cities for weather (18 clusters, so weather "
        "intervals are rough). Hours: modelled hours only.",
        "- Limits: factors overlap (categories differ by city, discounts by category), so a "
        "difference for one factor may reflect another. Weather units are not stated.",
        "",
    ]
    return "\n".join(lines)
