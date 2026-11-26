"""Stage 7 -- publication figures.

Every figure is written to ``outputs/figures`` as both PDF (for LaTeX) and PNG
(for the HTML report). Figures are numbered in the order they are referenced in
the write-up.

Run:  python scripts/07_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.plotting import (FINBERT_C, LM_C, PALETTE, SEQ, annotate_event_zero,  # noqa: E402
                           binned_scatter, car_path_plot, save_fig, set_style)
from ecsa.utils import get_logger, timed  # noqa: E402

logger = get_logger("ecsa.figures")


def win(a: int, b: int, model: str, prefix: str = "car") -> str:
    return f"{prefix}_{a}_{b}__{model}".replace("-", "m")


def read_table(name: str) -> pd.DataFrame:
    """Read a result table, tolerating the empty files a tiny sample produces."""
    p = path_for("tables") / f"{name}.csv"
    if not p.exists() or p.stat().st_size < 3:
        logger.warning("table %s missing or empty; dependent figure skipped", name)
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        logger.warning("table %s is empty; dependent figure skipped", name)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
def fig_sample_overview(calls: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

    ax = axes[0]
    by_q = calls.groupby(calls["call_datetime"].dt.to_period("Q")).size()
    ax.bar([str(p) for p in by_q.index], by_q.values, color=PALETTE["blue"], width=0.8)
    ax.set_title("Calls per calendar quarter")
    ax.set_ylabel("Number of calls")
    ticks = [i for i in range(len(by_q)) if i % 4 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(by_q.index[i]) for i in ticks], rotation=45, ha="right")

    ax = axes[1]
    by_sec = calls["sector"].value_counts().sort_values()
    ax.barh(by_sec.index, by_sec.values, color=PALETTE["green"])
    ax.set_title("Calls by GICS sector")
    ax.set_xlabel("Number of calls")

    ax = axes[2]
    ax.hist(calls["n_words"] / 1000, bins=45, color=PALETTE["orange"],
            edgecolor="white", lw=0.4)
    ax.axvline(calls["n_words"].median() / 1000, color=PALETTE["grey"], ls="--", lw=1.2)
    ax.set_title("Transcript length")
    ax.set_xlabel("Thousands of words")
    ax.set_ylabel("Calls")
    ax.annotate(f"median {calls['n_words'].median()/1000:.1f}k",
                xy=(calls["n_words"].median() / 1000, ax.get_ylim()[1] * 0.9),
                xytext=(6, 0), textcoords="offset points", fontsize=8,
                color=PALETTE["grey"])

    fig.suptitle("Figure 1. Sample composition", y=1.04, fontsize=12, fontweight="bold")
    save_fig(fig, "fig01_sample_overview")


def fig_tone_distributions(df: pd.DataFrame, have_fb: bool) -> None:
    ncol = 3 if have_fb else 2
    fig, axes = plt.subplots(1, ncol, figsize=(4.2 * ncol, 3.6))
    axes = np.atleast_1d(axes)

    i = 0
    if have_fb:
        ax = axes[i]; i += 1
        ax.hist(df["fb_net_tone"].dropna(), bins=45, color=FINBERT_C,
                edgecolor="white", lw=0.4)
        ax.axvline(0, color="black", lw=0.9)
        ax.set_title("FinBERT net tone")
        ax.set_xlabel(r"mean$\,[P(\rm pos)-P(\rm neg)]$")
        ax.set_ylabel("Calls")

    ax = axes[i]; i += 1
    ax.hist(df["lm_tone"].dropna(), bins=45, color=LM_C, edgecolor="white", lw=0.4)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_title("Loughran-McDonald tone")
    ax.set_xlabel("(pos - neg) / (pos + neg)")
    ax.set_ylabel("Calls")

    # Prepared remarks are scripted and upbeat; the Q&A is not. If the split
    # is working, the two distributions must separate -- and they do.
    ax = axes[i]
    pairs = []
    if have_fb and {"fb_md_net_tone", "fb_qa_net_tone"} <= set(df.columns):
        pairs = [("fb_md_net_tone", "Prepared remarks", FINBERT_C, "-"),
                 ("fb_qa_net_tone", "Q&A", FINBERT_C, "--")]
        ax.set_xlabel("FinBERT net tone")
    else:
        pairs = [("lm_md_tone", "Prepared remarks", LM_C, "-"),
                 ("lm_qa_tone", "Q&A", LM_C, "--")]
        ax.set_xlabel("LM tone")
    for col, lab, c, ls in pairs:
        x = df[col].dropna()
        ax.hist(x, bins=45, histtype="step", lw=1.8, color=c, ls=ls,
                label=f"{lab} (mean {x.mean():.3f})", density=True)
    ax.set_title("Scripted vs unscripted")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left")

    fig.suptitle("Figure 2. Distribution of call tone", y=1.04,
                 fontsize=12, fontweight="bold")
    save_fig(fig, "fig02_tone_distributions")


def fig_tone_agreement(df: pd.DataFrame) -> None:
    """How much do the transformer and the dictionary actually agree?"""
    d = df[["fb_net_tone", "lm_tone"]].dropna()
    if len(d) < 50:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax = axes[0]
    hb = ax.hexbin(d["lm_tone"], d["fb_net_tone"], gridsize=38, cmap="Blues",
                   mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, label="Calls")
    b, a = np.polyfit(d["lm_tone"], d["fb_net_tone"], 1)
    xs = np.linspace(d["lm_tone"].min(), d["lm_tone"].max(), 50)
    ax.plot(xs, a + b * xs, color=PALETTE["red"], lw=1.8)
    r = d["lm_tone"].corr(d["fb_net_tone"])
    rho = d["lm_tone"].corr(d["fb_net_tone"], method="spearman")
    ax.set_xlabel("Loughran-McDonald tone")
    ax.set_ylabel("FinBERT net tone")
    ax.set_title(f"Agreement: Pearson r = {r:.3f}, Spearman = {rho:.3f}")

    # Rank agreement is the property that matters for a quintile strategy.
    ax = axes[1]
    d2 = d.copy()
    d2["fb_q"] = pd.qcut(d2["fb_net_tone"].rank(method="first"), 5, labels=False) + 1
    d2["lm_q"] = pd.qcut(d2["lm_tone"].rank(method="first"), 5, labels=False) + 1
    tab = pd.crosstab(d2["fb_q"], d2["lm_q"], normalize="index") * 100
    im = ax.imshow(tab.values, cmap="Blues", vmin=0, vmax=max(40, tab.values.max()))
    for r_ in range(5):
        for c_ in range(5):
            v = tab.values[r_, c_]
            ax.text(c_, r_, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > tab.values.max() * 0.6 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(range(1, 6))
    ax.set_yticks(range(5)); ax.set_yticklabels(range(1, 6))
    ax.set_xlabel("LM quintile"); ax.set_ylabel("FinBERT quintile")
    agree = np.trace(pd.crosstab(d2["fb_q"], d2["lm_q"]).values) / len(d2)
    ax.set_title(f"Quintile cross-tab (% of row); same-bin {100*agree:.1f}%")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="% of FinBERT quintile")

    fig.suptitle("Figure 3. FinBERT versus the dictionary baseline", y=1.02,
                 fontsize=12, fontweight="bold")
    save_fig(fig, "fig03_tone_agreement")


def fig_tone_timeseries(df: pd.DataFrame, have_fb: bool) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.0))
    g = df.groupby(df["event_date"].dt.to_period("Q"))
    idx = [p.to_timestamp() for p in g.groups.keys()]

    if have_fb:
        m = g["fb_net_tone"].mean()
        se = g["fb_net_tone"].sem()
        ax.plot(idx, m.values, color=FINBERT_C, label="FinBERT net tone", marker="o", ms=3)
        ax.fill_between(idx, (m - 1.96 * se).values, (m + 1.96 * se).values,
                        color=FINBERT_C, alpha=0.15, lw=0)
    ax2 = ax.twinx() if have_fb else ax
    m2 = g["lm_tone"].mean()
    se2 = g["lm_tone"].sem()
    ax2.plot(idx, m2.values, color=LM_C, label="LM tone", marker="s", ms=3, ls="--")
    ax2.fill_between(idx, (m2 - 1.96 * se2).values, (m2 + 1.96 * se2).values,
                     color=LM_C, alpha=0.15, lw=0)
    ax2.set_ylabel("LM tone", color=LM_C)
    if have_fb:
        ax.set_ylabel("FinBERT net tone", color=FINBERT_C)
        ax2.grid(False)

    # The pandemic quarter is the natural out-of-sample validity check: if a
    # tone measure does not fall in 2020Q1-Q2, it is not measuring sentiment.
    ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-30"),
               color=PALETTE["grey"], alpha=0.15, lw=0)
    ax.annotate("COVID-19", xy=(pd.Timestamp("2020-04-01"), ax.get_ylim()[1]),
                xytext=(0, -12), textcoords="offset points", ha="center",
                fontsize=8, color=PALETTE["grey"])
    ax.set_xlabel("Calendar quarter")
    ax.set_title("Figure 4. Average call tone over time (95% CI)",
                 fontsize=12, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = (ax2.get_legend_handles_labels() if have_fb else ([], []))
    ax.legend(h1 + h2, l1 + l2, loc="lower left")
    save_fig(fig, "fig04_tone_timeseries")


def fig_alignment_validation(paths: pd.DataFrame) -> None:
    """Does event day 0 really sit on the announcement?

    Earnings announcements produce a large, transient spike in return
    volatility. Plotting the cross-sectional dispersion of abnormal returns in
    event time is therefore a direct, assumption-free test of the timing
    convention: the spike must sit exactly on day 0.
    """
    g = paths.groupby("rel_day")["ar"]
    sd = 1e4 * g.std()
    mean = 1e4 * g.mean()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.bar(sd.index, sd.values, color=PALETTE["blue"], width=0.75)
    ax.axvline(0, color=PALETTE["red"], ls="--", lw=1.2)
    ax.set_xlabel("Trading days relative to event day 0")
    ax.set_ylabel("SD of abnormal return (bp)")
    ax.set_title("Return volatility spikes on day 0")

    ax = axes[1]
    ax.bar(mean.index, mean.values,
           color=[PALETTE["red"] if d == 0 else PALETTE["grey"] for d in mean.index],
           width=0.75)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color=PALETTE["red"], ls="--", lw=1.2)
    ax.set_xlabel("Trading days relative to event day 0")
    ax.set_ylabel("Mean abnormal return (bp)")
    ax.set_title("Mean abnormal return in event time")

    fig.suptitle("Figure 5. Validation of the event-day alignment", y=1.03,
                 fontsize=12, fontweight="bold")
    save_fig(fig, "fig05_alignment_validation")


def fig_car_paths(sample: pd.DataFrame, paths: pd.DataFrame, tone: str,
                  label: str, n_q: int, tag: str, fignum: int) -> None:
    d = sample.dropna(subset=[tone]).copy()
    d["q"] = d.groupby("year_quarter")[tone].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_q, labels=False) + 1
        if s.notna().sum() >= n_q else np.nan)
    d = d.dropna(subset=["q"])
    if d.empty:
        logger.warning("too few events for %d-way CAR path plot; skipped", n_q)
        return
    merged = paths.merge(d[["call_id", "q"]], on="call_id", how="inner")
    merged["q"] = merged["q"].astype(int)
    if merged.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 4.6))
    order = list(range(1, n_q + 1))
    colors = [PALETTE["red"], "#E8998D", PALETTE["grey"], "#7FB3D5", PALETTE["blue"]]
    car_path_plot(ax, merged, "q", order=order,
                  colors=colors[:n_q] if n_q == 5 else SEQ, ci=True)
    annotate_event_zero(ax)
    handles, labels = ax.get_legend_handles_labels()
    labels = [f"Q{q}" + (" (most negative)" if q == 1 else
                         " (most positive)" if q == n_q else "") for q in order]
    ax.legend(handles, labels, loc="upper left", ncol=2)
    ax.set_title(f"Figure {fignum}. Cumulative abnormal returns by {label} quintile",
                 fontsize=12, fontweight="bold")
    save_fig(fig, f"fig{fignum:02d}_car_paths_{tag}")


def fig_binned_scatter(sample: pd.DataFrame, have_fb: bool, a: int, b: int,
                       fignum: int) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    if have_fb:
        binned_scatter(ax, sample["fb_net_tone_qz"], sample["car"], bins=20,
                       color=FINBERT_C, label="FinBERT")
    binned_scatter(ax, sample["lm_tone_qz"], sample["car"], bins=20,
                   color=LM_C, label="Loughran-McDonald")
    ax.set_xlabel("Call tone (standard deviations, within calendar quarter)")
    ax.set_ylabel(f"Mean CAR[{a},{b}] (bp)")
    ax.legend()
    ax.set_title(f"Figure {fignum}. Post-call drift against call tone",
                 fontsize=12, fontweight="bold")
    save_fig(fig, f"fig{fignum:02d}_binned_scatter")


def fig_horizon(horizon: pd.DataFrame, fignum: int, label: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(horizon))
    ax.errorbar(x, horizon["coef_bp"], yerr=1.96 * horizon["se_bp"], fmt="o",
                color=PALETTE["blue"], ms=6, capsize=3, lw=1.5)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(horizon["window"], rotation=0)
    ax.set_xlabel("Event window (trading days relative to day 0)")
    ax.set_ylabel("bp per one-SD of tone")
    for xi, (c, s) in enumerate(zip(horizon["coef_bp"], horizon["sig"])):
        if s:
            ax.annotate(s, xy=(xi, c), xytext=(0, 9 if c > 0 else -16),
                        textcoords="offset points", ha="center", fontsize=10)
    ax.set_title(f"Figure {fignum}. {label} coefficient across event windows",
                 fontsize=12, fontweight="bold")
    save_fig(fig, f"fig{fignum:02d}_horizon_profile")


def fig_stability(stab: pd.DataFrame, fignum: int) -> None:
    if stab.empty or "split" not in stab.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4),
                            gridspec_kw={"width_ratios": [1, 1.5]})
    for ax, key, title in ((axes[0], "year", "By year"),
                           (axes[1], "sector", "By GICS sector")):
        sub = stab[stab["split"] == key].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("group", ascending=False)
        y = np.arange(len(sub))
        se = sub["coef_bp"] / sub["t"].replace(0, np.nan)
        ax.errorbar(sub["coef_bp"], y, xerr=1.96 * se.abs(), fmt="o",
                    color=PALETTE["blue"], ms=5, capsize=2.5, lw=1.2)
        ax.axvline(0, color=PALETTE["red"], ls="--", lw=1.1)
        ax.set_yticks(y); ax.set_yticklabels(sub["group"])
        ax.set_xlabel("bp per one-SD of tone")
        ax.set_title(title)
    fig.suptitle(f"Figure {fignum}. Stability of the tone coefficient",
                 y=1.03, fontsize=12, fontweight="bold")
    save_fig(fig, f"fig{fignum:02d}_stability")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args(argv)

    cfg = load_config()
    set_style()
    a, b = cfg["event_study"]["primary_window"]
    n_q = int(cfg["portfolios"]["n_quantiles"])

    calls = pd.read_parquet(path_for("data_interim") / "calls.parquet",
                            columns=["call_id", "ticker", "sector", "call_datetime",
                                     "n_words", "n_words_md", "n_words_qa"])
    sample = pd.read_parquet(path_for("data_processed") / "analysis_sample.parquet")
    paths = pd.read_parquet(path_for("data_processed") / "ar_paths.parquet")
    have_fb = "fb_net_tone" in sample and sample["fb_net_tone"].notna().sum() > 100
    logger.info("figures: %d calls, %d analysis events, FinBERT=%s",
                len(calls), len(sample), have_fb)

    with timed("stage 7: figures", logger):
        fig_sample_overview(calls)
        fig_tone_distributions(sample, have_fb)
        if have_fb:
            fig_tone_agreement(sample)
        fig_tone_timeseries(sample, have_fb)
        fig_alignment_validation(paths)

        # Figure numbers are FIXED, not sequential. They must not shift when a
        # measure is unavailable, because the report references them by name --
        # a sliding scheme silently collided fig10 with the stage-8 figure.
        if have_fb:
            fig_car_paths(sample, paths, "fb_net_tone_qz", "FinBERT tone", n_q,
                          "finbert", 6)
        fig_car_paths(sample, paths, "lm_tone_qz", "LM tone", n_q, "lm", 7)
        fig_binned_scatter(sample, have_fb, a, b, 8)

        hz = read_table("t13_horizon_profile")
        if not hz.empty:
            hz["sig"] = hz["sig"].fillna("")
            fig_horizon(hz, 9, "FinBERT" if have_fb else "LM tone")

        fig_stability(read_table("t15_subsample_stability"), 10)

    figs = sorted(path_for("figures").glob("*.pdf"))
    logger.info("wrote %d figures: %s", len(figs), [f.stem for f in figs])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
