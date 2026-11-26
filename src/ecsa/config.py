"""Configuration loading and path management.

A single YAML file (``config/config.yaml``) is the source of truth for every
research-design parameter. This module turns it into an attribute-accessible
object and resolves all paths relative to the project root, so that scripts
behave identically no matter which directory they are launched from.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator

import yaml


def project_root() -> Path:
    """Return the repository root (the directory containing ``config/``)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "config.yaml").exists():
            return parent
    # Fallback: two levels up from src/ecsa/config.py
    return here.parents[2]


class Config(dict):
    """A dict that also supports attribute access and nested resolution.

    ``cfg.event_study.primary_window`` is equivalent to
    ``cfg["event_study"]["primary_window"]`` but reads far better in analysis
    code, which is where this object is used most.
    """

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def __iter__(self) -> Iterator[str]:
        return super().__iter__()


_CACHE: dict[str, Config] = {}


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load (and memoise) the master configuration.

    Parameters
    ----------
    path
        Optional explicit path to a YAML config. Defaults to
        ``<project_root>/config/config.yaml``.
    """
    root = project_root()
    cfg_path = Path(path) if path is not None else root / "config" / "config.yaml"
    key = str(cfg_path)
    if key in _CACHE:
        return _CACHE[key]

    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    cfg = Config(raw)
    cfg["_root"] = str(root)
    _CACHE[key] = cfg
    return cfg


# Directories that a tagged run must not share with the real run. Logs are
# deliberately excluded so a smoke run still appends to the same pipeline log.
_TAGGED = {"data_raw", "data_interim", "data_processed", "outputs",
           "figures", "tables", "models"}


def run_tag() -> str:
    """Optional suffix isolating a run's artefacts (set by ``ECSA_RUN_TAG``).

    ``run_all.py --smoke`` sets this so a two-minute plumbing check cannot
    overwrite the artefacts of a six-hour scoring run -- a footgun that is
    otherwise very easy to fire.
    """
    return os.environ.get("ECSA_RUN_TAG", "").strip()


def path_for(key: str, *parts: str) -> Path:
    """Resolve a configured directory (by ``paths`` key) and create it.

    Examples
    --------
    >>> path_for("figures", "fig_01_sentiment_distribution.pdf")  # doctest: +SKIP
    PosixPath('.../outputs/figures/fig_01_sentiment_distribution.pdf')
    """
    cfg = load_config()
    root = Path(cfg["_root"])
    rel = cfg["paths"][key]
    tag = run_tag()
    if tag and key in _TAGGED:
        parts_ = Path(rel).parts
        # Tag the top-level directory only, so outputs/figures stays nested:
        # "outputs/figures" -> "outputs__smoke/figures".
        rel = str(Path(parts_[0] + f"__{tag}").joinpath(*parts_[1:]))
    base = root / rel
    base.mkdir(parents=True, exist_ok=True)
    return base.joinpath(*parts) if parts else base
