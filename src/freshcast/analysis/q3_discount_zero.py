"""Q3: what is special about discount == 0 series? (train)

Rule fixed before running: a pattern is reported as found only if ONE observable accounts for
at least PATTERN_SHARE (90%) of zero-discount rows or series (a single category, a single city,
a single date, or near-total overlap with activity_flag). Otherwise the answer is UNRESOLVED.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from freshcast.analysis import charts, fmt
from freshcast.analysis.bootstrap import cluster_ratio
from freshcast.analysis.db import AnalysisDB

PATTERN_SHARE = 0.90


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    groups = {r["grp"]: r for r in db.rows("q3_discount_zero_groups")}
    cats = db.rows("q3_discount_zero_categories")
    within = db.columns("q3_discount_zero_within")
    dates = db.rows("q3_discount_zero_dates")[0]
    products = db.rows("q3_products_always_zero")[0]
    low_bands = db.rows("q3_low_discount")

    zero_series = sum(int(c["zero_series"]) for c in cats)
    top_cat = max(cats, key=lambda c: c["zero_series"]) if cats else None
    checks = {
        "top_category_share_of_zero_series": (int(top_cat["zero_series"]) / zero_series)
        if top_cat and zero_series
        else None,
        "top_date_share_of_zero_rows": (dates["max_zero_rows_one_date"] / dates["zero_rows"])
        if dates["zero_rows"]
        else None,
        "share_of_dates_with_zero_rows": dates["n_dates_with_zero"] / dates["n_dates"],
    }
    within_ratio = within_activity_zero = within_activity_other = None
    if within and len(within["series_id"]) >= 2:
        zero_mean = within["zero_sale"] / within["zero_n"]
        other_mean = within["other_sale"] / within["other_n"]
        # series-level ratio of mean daily sale on zero days vs other days, series bootstrap
        within_ratio = cluster_ratio(zero_mean, other_mean, "series").as_dict()
        within_activity_zero = float(np.sum(within["zero_activity"]) / np.sum(within["zero_n"]))
        within_activity_other = float(np.sum(within["other_activity"]) / np.sum(within["other_n"]))
        checks["activity_share_on_zero_days_in_mixed_series"] = within_activity_zero
    pattern = {
        k: v
        for k, v in checks.items()
        if v is not None and k != "share_of_dates_with_zero_rows" and v >= PATTERN_SHARE
    }
    result: dict[str, Any] = {
        "rule": {"pattern_share": PATTERN_SHARE},
        "groups": groups,
        "categories": cats,
        "dates": dates,
        "products": {
            k: (list(v) if isinstance(v, list | tuple) else v) for k, v in products.items()
        },
        "within_mixed_series": {
            "n_series": len(within.get("series_id", [])),
            "zero_over_other_mean_daily_sale": within_ratio,
            "activity_share_zero_days": within_activity_zero,
            "activity_share_other_days": within_activity_other,
        },
        "discount_bands": low_bands,
        "checks": checks,
        "patterns_at_or_above_rule": pattern,
        "status": "pattern_found" if pattern else "unresolved",
    }
    result["figure"] = _chart(cats, fig_dir / "q3_discount_zero.png").name
    return result


def _chart(cats: list[dict[str, Any]], path: Path) -> Path:
    z_tot = sum(c["zero_series"] for c in cats) or 1
    o_tot = sum(c["other_series"] for c in cats) or 1
    top = sorted(cats, key=lambda c: -c["zero_series"])[:8]
    labels = [f"cat {c['first_category_id']}" for c in top] + ["all other categories"]
    zero = [100 * c["zero_series"] / z_tot for c in top]
    other = [100 * c["other_series"] / o_tot for c in top]
    zero.append(100 - sum(zero))
    other.append(100 - sum(other))
    fig, (ax,) = charts.figure(width=9, height=3.8)
    x = np.arange(len(labels))
    ax.bar(x - 0.2, zero, width=0.38, color=charts.BLUE, label="series with any discount = 0 day")
    ax.bar(x + 0.2, other, width=0.38, color=charts.ORANGE, label="all other series")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("% of series in group", color=charts.INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=charts.INK_2)
    charts.title(
        ax,
        "Are discount = 0 series concentrated in some categories?",
        "Category mix (first-level category), train",
    )
    return charts.save(fig, path)


def render(r: dict[str, Any]) -> str:
    g = r["groups"]
    w = r["within_mixed_series"]
    status = "UNRESOLVED" if r["status"] == "unresolved" else "PATTERN FOUND"
    rows = []
    for key, label in (
        ("every_day", "discount = 0 every day"),
        ("some_days", "discount = 0 some days"),
        ("never", "never discount = 0"),
    ):
        if key in g:
            x = g[key]
            rows.append(
                [
                    label,
                    f"{x['n_series']:,}",
                    x["n_stores"],
                    x["n_cities"],
                    x["n_categories"],
                    x["n_products"],
                    fmt.num(x["mean_avg_daily_sale"], 3),
                    fmt.num(x["median_avg_daily_sale"], 3),
                    fmt.pct(x["mean_activity_share"]),
                    fmt.pct(x["mean_daytime_stockout_rate"]),
                    fmt.pct(x["mean_zero_sales_rate"]),
                ]
            )
    if r["status"] == "unresolved":
        answer = (
            f"**Answer: {status}.** No single observable (category, date or activity_flag) "
            f"accounts for >= {fmt.pct(r['rule']['pattern_share'], 0)} of zero-discount rows or "
            "series. discount_clean stays NULL for these rows and raw values are kept."
        )
    else:
        answer = (
            f"**Answer: {status}** ({', '.join(r['patterns_at_or_above_rule'])}). This is an "
            "association; it does not say what discount = 0 means."
        )
    lines = [
        "## Q3. What is special about discount = 0 series?",
        "",
        answer,
        "",
        f"![Q3 chart](figures/{r['figure']})",
        "",
    ]
    lines += fmt.table(
        [
            "group",
            "series",
            "stores",
            "cities",
            "categories",
            "products",
            "mean avg daily sale",
            "median avg daily sale",
            "activity share",
            "daytime stockout rate",
            "zero-sales days",
        ],
        rows,
    )
    c = r["checks"]
    d = r["dates"]
    ratio = w["zero_over_other_mean_daily_sale"]
    top_cat = fmt.pct(c["top_category_share_of_zero_series"])
    top_date = fmt.pct(c["top_date_share_of_zero_rows"])
    pr = r["products"]
    lines += [
        "",
        f"- Within the {w['n_series']} series that have both kinds of day, mean daily sale on "
        f"discount = 0 days relative to other days: "
        + (fmt.est(ratio) if ratio else "n/a")
        + " (series bootstrap). activity_flag is set on "
        f"{fmt.pct(w['activity_share_zero_days'])} of their zero days vs "
        f"{fmt.pct(w['activity_share_other_days'])} of their other days.",
        f"- Concentration checks: top category holds {top_cat} of zero series; the busiest "
        f"date holds {top_date} of zero "
        f"rows; zero rows appear on {d['n_dates_with_zero']} of {d['n_dates']} dates, in "
        f"{d['stores_with_zero']} stores.",
        f"- Products: {pr['products_always_zero']} of {pr['n_products']} products have "
        f"discount = 0 in every train row; {pr['products_sometimes_zero']} have it in some rows "
        f"and {pr['products_never_zero']} never. Discount = 0 is therefore tied to particular "
        "store-product series, not to whole products. (Checked because the per-group product "
        "counts above overlap: a product can be zero in one store and never in another.)",
        "",
        "Discount bands, including discounts above 0 and below 0.2 (not assumed normal):",
        "",
        *fmt.table(
            [
                "band",
                "rows",
                "series",
                "stores",
                "products",
                "categories",
                "mean daily sale",
                "median daily sale",
                "activity share",
                "discount range",
                "series also in discount = 0 segment",
            ],
            [
                [
                    b["band"],
                    f"{b['n_rows']:,}",
                    f"{b['n_series']:,}",
                    b["n_stores"],
                    b["n_products"],
                    b["n_categories"],
                    fmt.num(b["mean_daily_sale"], 3),
                    fmt.num(b["median_daily_sale"], 3),
                    fmt.pct(b["activity_share"]),
                    f"{b['min_discount']:g}-{b['max_discount']:g}",
                    f"{b['series_also_in_zero_segment']:,}",
                ]
                for b in r["discount_bands"]
            ],
        ),
        "",
        "- Limits: n is small (hundreds of series), so category shares are noisy. Sales are "
        "normalised. Nothing here establishes what the source system meant by 0.",
        "",
    ]
    return "\n".join(lines)
