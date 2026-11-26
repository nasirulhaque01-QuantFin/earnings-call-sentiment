"""Shared plumbing: logging, timing, reproducibility, and small numeric helpers."""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .config import load_config, path_for

_LOG_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to both stderr and ``logs/pipeline.log``."""
    global _LOG_CONFIGURED
    logger = logging.getLogger(name)
    if not _LOG_CONFIGURED:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s",
            datefmt="%H:%M:%S",
        )
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(fmt)

        logfile = path_for("logs") / "pipeline.log"
        fileh = logging.FileHandler(logfile, encoding="utf-8")
        fileh.setFormatter(fmt)

        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.handlers = [stream, fileh]
        _LOG_CONFIGURED = True
    return logger


@contextmanager
def timed(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Context manager that logs how long a block took."""
    log = logger or get_logger("ecsa.timing")
    t0 = time.perf_counter()
    log.info("START  %s", label)
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        log.info("FINISH %s  (%.1fs)", label, dt)


def set_seed(seed: int | None = None) -> int:
    """Seed every RNG the pipeline touches. Returns the seed actually used."""
    cfg = load_config()
    seed = int(seed if seed is not None else cfg["project"]["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)  # BERT inference is already deterministic
    except ImportError:  # pragma: no cover
        pass
    return seed


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def winsorize(s: pd.Series, p: float = 0.01) -> pd.Series:
    """Symmetrically winsorise a series at the ``p`` and ``1-p`` quantiles.

    Abnormal returns have very fat tails; a single mis-scaled price can
    otherwise dominate a cross-sectional mean. Winsorising (rather than
    trimming) keeps the sample size fixed across specifications.
    """
    if s.notna().sum() == 0 or p <= 0:
        return s
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lower=lo, upper=hi)


def zscore(s: pd.Series) -> pd.Series:
    """Standardise a series, returning NaN-safe z-scores."""
    mu, sd = s.mean(), s.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mu) / sd


def cross_sectional_rank(s: pd.Series, groups: pd.Series | None = None) -> pd.Series:
    """Percentile-rank a series, optionally within groups (e.g. by quarter).

    Ranking within calendar quarter removes any common time-series drift in the
    sentiment measures (models can be systematically more bullish in booms),
    isolating the purely cross-sectional signal.
    """
    if groups is None:
        return s.rank(pct=True)
    return s.groupby(groups).rank(pct=True)


def save_table(df: pd.DataFrame, name: str, float_fmt: str = "%.4f",
               index: bool = False, caption: str | None = None) -> dict[str, Path]:
    """Persist a results table as CSV, LaTeX and Markdown in ``outputs/tables``.

    Three formats because each has a consumer: CSV for downstream code, LaTeX
    for the paper, Markdown for the HTML report and for reading in a terminal.
    """
    out: dict[str, Path] = {}
    csv_p = path_for("tables", f"{name}.csv")
    df.to_csv(csv_p, index=index)
    out["csv"] = csv_p

    tex_p = path_for("tables", f"{name}.tex")
    tex = df.to_latex(index=index, float_format=lambda x: float_fmt % x,
                      escape=True, caption=caption, label=f"tab:{name}")
    tex_p.write_text(tex, encoding="utf-8")
    out["tex"] = tex_p

    md_p = path_for("tables", f"{name}.md")
    md = df.to_markdown(index=index, floatfmt=float_fmt.replace("%", "").replace("f", "f"))
    if caption:
        md = f"**{caption}**\n\n{md}\n"
    md_p.write_text(md, encoding="utf-8")
    out["md"] = md_p
    return out


def stars(p: float) -> str:
    """Conventional significance stars for a p-value."""
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def fmt_coef(coef: float, se: float, p: float, digits: int = 4) -> str:
    """Format a coefficient as ``0.0123*** (0.0041)`` for regression tables."""
    return f"{coef:.{digits}f}{stars(p)} ({se:.{digits}f})"
