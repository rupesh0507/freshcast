"""Static charts for the Markdown report (matplotlib, light theme, reference palette).

Rules: one question per chart, thin marks, recessive grid, single y-axis, text in ink colours
(never the series colour), legend whenever there are 2+ series, and every chart is paired with
a table in the report so identity is never colour-alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3 (validated)
GRAY = "#a8a7a2"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def figure(width: float = 8.0, height: float = 3.6, nrows: int = 1) -> tuple[Any, Any]:
    fig, axes = plt.subplots(nrows, 1, figsize=(width, height), sharex=nrows > 1, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[:, 0]:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes[:, 0]


def title(ax: Any, text: str, subtitle: str | None = None) -> None:
    ax.set_title(
        text, loc="left", color=INK, fontsize=11, fontweight="bold", pad=18 if subtitle else 8
    )
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")


def save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.tight_layout()
    fig.savefig(tmp, dpi=150, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    tmp.replace(path)
    return path
