"""Figure styling and reusable plot components.

One place defines the look of every figure so the set reads as a single
document. The palette is colour-blind safe (Okabe-Ito derived), figures are
saved as both PDF (vector, for LaTeX) and PNG (for the HTML report), and text
sizes are chosen for a two-column page rather than for a screen.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import path_for

# Okabe-Ito: distinguishable under the common forms of colour vision deficiency.
PALETTE = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "sky":    "#56B4E9",
    "yellow": "#F0E442",
    "grey":   "#5A5A5A",
}
SEQ = [PALETTE[k] for k in ("blue", "orange", "green", "red", "purple", "sky", "grey")]

FINBERT_C = PALETTE["blue"]
LM_C = PALETTE["orange"]


def set_style() -> None:
    """Apply the project-wide matplotlib style."""
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "figure.autolayout": False,
        "axes.prop_cycle": mpl.cycler(color=SEQ),
    })


def save_fig(fig: plt.Figure, name: str, tight: bool = True) -> dict[str, Path]:
    """Write a figure to ``outputs/figures`` as both PDF and PNG."""
    if tight:
        fig.tight_layout()
    out: dict[str, Path] = {}
    for ext in ("pdf", "png"):
        p = path_for("figures", f"{name}.{ext}")
        fig.savefig(p)
        out[ext] = p
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Reusable components
# ---------------------------------------------------------------------------

def annotate_event_zero(ax: plt.Axes, label: str = "call") -> None:
    """Mark event day 0 and the boundary of the tradable window."""
    ax.axvline(0, color=PALETTE["grey"], lw=1.0, ls="--", zorder=1)
    ax.axhline(0, color="black", lw=0.8, zorder=1)
    ax.annotate(label, xy=(0, ax.get_ylim()[1]), xytext=(2, -8),
                textcoords="offset points", fontsize=8, color=PALETTE["grey"],
                va="top")


def car_path_plot(ax: plt.Axes, paths: pd.DataFrame, group_col: str,
                  order: list | None = None, colors: list[str] | None = None,
                  ci: bool = True) -> None:
    """Mean cumulative abnormal return in event time, by group.

    Cumulation starts at the left edge of the plotted window, so the vertical
    distance between two lines at day *k* is the cumulative return differential
    an investor would have earned holding the spread from the window's start.
    """
    groups = order or sorted(paths[group_col].dropna().unique())
    colors = colors or SEQ

    for i, g in enumerate(groups):
        sub = paths[paths[group_col] == g]
        stats = (sub.groupby("rel_day")["ar"]
                 .agg(["mean", "std", "count"]).sort_index())
        car = stats["mean"].cumsum()
        ax.plot(car.index, 1e4 * car.values, color=colors[i % len(colors)],
                label=str(g), zorder=3)
        if ci:
            # Standard error of the cumulative sum, treating daily ARs as
            # independent across events (they are, given the estimation model).
            se_cum = np.sqrt((stats["std"] ** 2 / stats["count"]).cumsum())
            ax.fill_between(car.index, 1e4 * (car - 1.96 * se_cum),
                            1e4 * (car + 1.96 * se_cum),
                            color=colors[i % len(colors)], alpha=0.12, lw=0, zorder=2)

    ax.set_xlabel("Trading days relative to the call (day 0 = first tradable session)")
    ax.set_ylabel("Cumulative abnormal return (bp)")


def binned_scatter(ax: plt.Axes, x: pd.Series, y: pd.Series, bins: int = 20,
                   color: str = FINBERT_C, label: str | None = None,
                   fit: bool = True) -> None:
    """Binned scatter: mean of y within equal-count bins of x.

    With 2,000+ noisy observations a raw scatter is an ink blob. Binning by
    x-quantile shows the conditional mean function, which is the object the
    regression is estimating.
    """
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if d.empty:
        return
    d["bin"] = pd.qcut(d["x"].rank(method="first"), bins, labels=False)
    agg = d.groupby("bin").agg(x=("x", "mean"), y=("y", "mean"),
                               se=("y", lambda v: v.std(ddof=1) / np.sqrt(len(v))))
    ax.errorbar(agg["x"], 1e4 * agg["y"], yerr=1e4 * agg["se"], fmt="o",
                color=color, ms=4, lw=0, elinewidth=1, capsize=2,
                label=label, zorder=3)
    if fit:
        b, a = np.polyfit(d["x"], d["y"], 1)
        xs = np.linspace(d["x"].min(), d["x"].max(), 50)
        ax.plot(xs, 1e4 * (a + b * xs), color=color, lw=1.4, ls="--", zorder=2)
    ax.axhline(0, color="black", lw=0.8)
