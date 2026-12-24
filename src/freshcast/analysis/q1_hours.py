"""Q1: are night stockout flags closed hours or real stockouts? Which hours should be modelled?

Decision rule, fixed BEFORE running on real data:
    An hour of day is modelled if it carries at least SALES_SHARE_THRESHOLD (1%) of all train
    sales (flagged and in-stock hours together). Sensitivity is reported at 0.5% and 2%.
"Nearly all series flagged at night" (per store): at least NEARLY_ALL (95%) of the store's
series have at least NEARLY_ALL of their night hours flagged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from freshcast.analysis import charts
from freshcast.analysis.bootstrap import cluster_bootstrap, ratio, ratio_of_ratios
from freshcast.analysis.db import AnalysisDB

NIGHT_HOURS = (0, 1, 2, 3, 4, 5, 22, 23)
DAY_HOURS = tuple(range(6, 22))
SALES_SHARE_THRESHOLD = 0.01
SENSITIVITY = (0.005, 0.01, 0.02)
NEARLY_ALL = 0.95


def modelled_hours(share_by_hour: dict[int, float], threshold: float) -> list[int]:
    return [h for h in range(24) if share_by_hour.get(h, 0.0) >= threshold]


def run(db: AnalysisDB, fig_dir: Path) -> dict[str, Any]:
    by_hour = db.rows("q1_by_hour")
    total = sum(r["total_sale"] for r in by_hour)
    for r in by_hour:
        r["share_of_sales"] = r["total_sale"] / total if total else 0.0
    share = {int(r["hour"]): r["share_of_sales"] for r in by_hour}

    stores = db.columns("q1_store_clusters", night=NIGHT_HOURS, day=DAY_HOURS)
    night_vs_day = cluster_bootstrap(
        stores, ratio_of_ratios("night_in_sale", "night_in_n", "day_in_sale", "day_in_n"), "store"
    )
    night_share = cluster_bootstrap(stores, ratio("night_sale", "total_sale"), "store")
    night_flag = cluster_bootstrap(stores, ratio("night_flagged", "night_n"), "store")
    day_flag = cluster_bootstrap(stores, ratio("day_flagged", "day_n"), "store")

    edges = db.rows("q1_episode_edges")
    starts = {int(r["hour"]): int(r["n"]) for r in edges if r["edge"] == "start"}
    ends = {int(r["hour"]): int(r["n"]) for r in edges if r["edge"] == "end"}

    store_night = db.rows("q1_store_night_flags", night=NIGHT_HOURS, nearly_all=NEARLY_ALL)
    nearly_all_stores = [
        r for r in store_night if r["share_series_nearly_always_flagged"] >= NEARLY_ALL
    ]

    decision = modelled_hours(share, SALES_SHARE_THRESHOLD)
    result: dict[str, Any] = {
        "rule": {
            "sales_share_threshold": SALES_SHARE_THRESHOLD,
            "night_hours": list(NIGHT_HOURS),
            "nearly_all": NEARLY_ALL,
        },
        "by_hour": by_hour,
        "night_in_stock_mean_over_day_in_stock_mean": night_vs_day.as_dict(),
        "night_share_of_total_sales": night_share.as_dict(),
        "night_flag_rate": night_flag.as_dict(),
        "day_flag_rate": day_flag.as_dict(),
        "episode_start_hours": starts,
        "episode_end_hours": ends,
        "most_common_start_hour": max(starts, key=lambda h: starts[h]) if starts else None,
        "most_common_end_hour": max(ends, key=lambda h: ends[h]) if ends else None,
        "n_stores": len(store_night),
        "stores_nearly_all_series_flagged_at_night": len(nearly_all_stores),
        "store_night_flag_rate_quantiles": _quantiles(
            [r["mean_night_flag_rate"] for r in store_night]
        ),
        "modelled_hours": decision,
        "modelled_hours_sensitivity": {str(t): modelled_hours(share, t) for t in SENSITIVITY},
    }
    result["figure"] = _chart(by_hour, decision, fig_dir / "q1_hours.png").name
    return result


def _quantiles(values: list[float]) -> dict[str, float]:
    import numpy as np

    if not values:
        return {}
    q = np.quantile(np.array(values), [0, 0.1, 0.5, 0.9, 1])
    return dict(zip(["min", "p10", "p50", "p90", "max"], map(float, q), strict=True))


def _chart(by_hour: list[dict[str, Any]], decision: list[int], path: Path) -> Path:
    hours = [int(r["hour"]) for r in by_hour]
    fig, (ax1, ax2) = charts.figure(height=5.6, nrows=2)
    colors = [charts.BLUE if h in decision else charts.GRAY for h in hours]
    ax1.bar(
        hours,
        [100 * r["share_of_sales"] for r in by_hour],
        color=colors,
        width=0.7,
        edgecolor=charts.SURFACE,
        linewidth=1,
    )
    ax1.axhline(100 * SALES_SHARE_THRESHOLD, color=charts.INK_2, linewidth=1, linestyle="--")
    ax1.text(
        23.4,
        100 * SALES_SHARE_THRESHOLD,
        " 1% rule",
        color=charts.INK_2,
        fontsize=8,
        va="bottom",
        ha="right",
    )
    ax1.set_ylabel("% of train sales", color=charts.INK_2, fontsize=9)
    charts.title(
        ax1, "Which hours carry sales?", "Blue = modelled (>= 1% of sales), gray = excluded"
    )
    ax2.plot(
        hours,
        [100 * r["flag_rate"] for r in by_hour],
        color=charts.ORANGE,
        linewidth=2,
        marker="o",
        markersize=4,
        label="share of hours flagged out of stock",
    )
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("% flagged", color=charts.INK_2, fontsize=9)
    ax2.set_xlabel("hour of day", color=charts.INK_2, fontsize=9)
    ax2.set_xticks(range(0, 24, 2))
    charts.title(ax2, "How often is each hour flagged out of stock?")
    return charts.save(fig, path)


def render(r: dict[str, Any]) -> str:
    nv, ns = r["night_in_stock_mean_over_day_in_stock_mean"], r["night_share_of_total_sales"]
    nf, df = r["night_flag_rate"], r["day_flag_rate"]
    lines = [
        "## Q1. Are night stockout flags closed hours or real stockouts? Which hours to model?",
        "",
        f"**Answer.** Night hours ({_hours(r['rule']['night_hours'])}) carry "
        f"**{_pct(ns['value'])}** of all train sales (95% CI {_pct(ns['ci95_lo'])} to "
        f"{_pct(ns['ci95_hi'])}, store bootstrap). Even when in stock, a night hour sells "
        f"**{nv['value']:.3f}x** a daytime in-stock hour (CI {nv['ci95_lo']:.3f} to "
        f"{nv['ci95_hi']:.3f}). Night hours are flagged {_pct(nf['value'])} of the time versus "
        f"{_pct(df['value'])} in daytime. "
        f"**Modelled hours: {_hours(r['modelled_hours'])}** (rule: >= "
        f"{_pct(r['rule']['sales_share_threshold'])} of train sales, fixed in advance).",
        "",
        f"![Q1 chart](figures/{r['figure']})",
        "",
        "| hour | share of sales | flag rate | mean sale, in stock | mean sale, flagged "
        "| in-stock hours |",
        "|---|---|---|---|---|---|",
    ]
    for h in r["by_hour"]:
        lines.append(
            f"| {h['hour']} | {_pct(h['share_of_sales'])} | {_pct(h['flag_rate'])} | "
            f"{_num(h['mean_sale_in_stock'])} | {_num(h['mean_sale_stockout'])} | "
            f"{h['n_in_stock']:,} |"
        )
    sens = r["modelled_hours_sensitivity"]
    lines += [
        "",
        f"- Episodes most often **start** at hour **{r['most_common_start_hour']}** and most "
        f"often **end** (last flagged hour) at hour **{r['most_common_end_hour']}** "
        "(episodes cut by the split edges excluded from that side).",
        f"- Stores with nearly all series flagged at night (>= 95% of series with >= 95% of night "
        f"hours flagged): **{r['stores_nearly_all_series_flagged_at_night']} of {r['n_stores']}**. "
        f"Store mean night flag rate: p10 {_pct(r['store_night_flag_rate_quantiles'].get('p10'))}, "
        f"median {_pct(r['store_night_flag_rate_quantiles'].get('p50'))}, "
        f"p90 {_pct(r['store_night_flag_rate_quantiles'].get('p90'))}.",
        f"- Sensitivity of the hour rule: 0.5% -> {_hours(sens['0.005'])}; "
        f"1% -> {_hours(sens['0.01'])}; 2% -> {_hours(sens['0.02'])}.",
        f"- n = {nv['n_clusters']} stores (clusters), {sum(h['n_hours'] for h in r['by_hour']):,} "
        "train hours. Bootstrap: 2,000 store resamples, seed 20261224.",
        "- Assumptions and limits: hour h covers [h:00, h+1:00). Sales are normalised. "
        "Low night sales are consistent with closed or quiet hours; the data cannot say which.",
        "",
    ]
    return "\n".join(lines)


def _hours(hs: list[int]) -> str:
    if not hs:
        return "none"
    runs: list[str] = []
    start = prev = hs[0]
    for h in [*hs[1:], None]:
        if h is not None and h == prev + 1:
            prev = h
            continue
        runs.append(f"{start}-{prev}" if start != prev else f"{start}")
        if h is not None:
            start = prev = h
    return ", ".join(runs)


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.2f}%"


def _num(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.4f}"
