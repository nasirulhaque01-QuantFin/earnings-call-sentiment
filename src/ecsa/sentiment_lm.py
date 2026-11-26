"""Loughran-McDonald (2011) dictionary tone -- the baseline the transformer
has to beat.

Loughran & McDonald showed that general-purpose word lists (Harvard GI) badly
misclassify financial text: "liability", "tax", "cost" and "capital" are all
negative in Harvard IV and all neutral in a 10-K. They built a finance-specific
dictionary, and it remains the default benchmark in accounting and finance.

Two implementation choices matter for comparability with the published
literature:

* **Negation.** Following LM (2011, s. II.B) a positive word is reclassified as
  negative when any of the three preceding tokens is a negator ("not strong").
  Negation of *negative* words is deliberately not mirrored, because double
  negatives ("not weak") are rare and unreliable in speech.
* **Scaling.** Tone is reported both as a *polarity* ratio, (pos - neg) /
  (pos + neg), and as a *net proportion*, (pos - neg) / total words. The former
  is scale free and is what we use as the headline; the latter is the form used
  in much of the 10-K literature and is kept for comparability.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, project_root
from .utils import get_logger

logger = get_logger("ecsa.lm")

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")

# Columns of the LM Master Dictionary that flag category membership. A non-zero
# value is the *year* the word entered the category, so any non-zero counts.
_CATEGORIES = ["Negative", "Positive", "Uncertainty", "Litigious",
               "Constraining", "Superfluous", "Interesting"]


# ---------------------------------------------------------------------------
# Dictionary acquisition
# ---------------------------------------------------------------------------

def ensure_lm_dictionary(dest: Path | None = None) -> Path:
    """Materialise the LM Master Dictionary CSV locally, and return its path.

    The canonical distribution (Notre Dame SRAF) is behind rate-limited Google
    Drive links that fail unattended, so we source the identical file from the
    ``pysentiment2`` PyPI package, which redistributes it. Three fallbacks are
    tried in order so the pipeline bootstraps on a clean machine.
    """
    cfg = load_config()
    lm_cfg = cfg["loughran_mcdonald"]
    dest = Path(dest or (project_root() / lm_cfg["local_csv"]))
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    member = lm_cfg["source_member"]

    # 1) Locate the installed data file without importing the sentiment library.
    try:
        from importlib.metadata import PackageNotFoundError, distribution

        src = Path(distribution("pysentiment2").locate_file(member))
        if src.exists():
            dest.write_bytes(src.read_bytes())
            logger.info("LM dictionary copied from installed pysentiment2")
            return dest
    except PackageNotFoundError:
        pass

    # 2) Download the wheel and extract the member without installing.
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, "-m", "pip", "download", lm_cfg["source_package"],
               "--no-deps", "-d", td, "-q"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            wheels = list(Path(td).glob("*.whl")) + list(Path(td).glob("*.zip")) \
                + list(Path(td).glob("*.tar.gz"))
            for w in wheels:
                if w.suffix == ".whl" or w.suffix == ".zip":
                    with zipfile.ZipFile(w) as z:
                        names = [n for n in z.namelist() if n.endswith("LM.csv")]
                        if names:
                            dest.write_bytes(z.read(names[0]))
                            logger.info("LM dictionary extracted from %s", w.name)
                            return dest
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("pip download of %s failed: %s", lm_cfg["source_package"], exc)

    raise FileNotFoundError(
        f"Could not obtain the Loughran-McDonald Master Dictionary ({member}). "
        "Download it manually from https://sraf.nd.edu/loughranmcdonald-master-dictionary/ "
        f"and save it to {dest}."
    )


class LMDictionary:
    """Word lists from the LM Master Dictionary, with LM's negation rule."""

    def __init__(self, csv_path: Path | None = None,
                 negation_window: int | None = None,
                 negators: list[str] | None = None):
        cfg = load_config()
        lm_cfg = cfg["loughran_mcdonald"]
        path = Path(csv_path) if csv_path else ensure_lm_dictionary()

        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        if "Word" not in df.columns:
            raise ValueError(f"Unexpected LM dictionary schema: {df.columns.tolist()}")
        df["Word"] = df["Word"].astype(str).str.upper().str.strip()

        self.sets: dict[str, set[str]] = {}
        for cat in _CATEGORIES:
            if cat in df.columns:
                flag = pd.to_numeric(df[cat], errors="coerce").fillna(0)
                self.sets[cat.lower()] = set(df.loc[flag != 0, "Word"])

        # The Modal column encodes strength: 1 = strong ("will", "must"),
        # 2 = moderate, 3 = weak ("may", "might", "could"). Weak modal language
        # is the classic marker of hedged, low-confidence guidance.
        if "Modal" in df.columns:
            modal = pd.to_numeric(df["Modal"], errors="coerce").fillna(0)
            self.sets["modal_strong"] = set(df.loc[modal == 1, "Word"])
            self.sets["modal_moderate"] = set(df.loc[modal == 2, "Word"])
            self.sets["modal_weak"] = set(df.loc[modal == 3, "Word"])

        self.negation_window = int(negation_window if negation_window is not None
                                   else lm_cfg["negation_window"])
        self.negators = {w.upper() for w in (negators or lm_cfg["negators"])}
        self.n_words_total = len(df)
        logger.info("LM dictionary loaded: %d words, %d positive, %d negative",
                    self.n_words_total, len(self.sets.get("positive", ())),
                    len(self.sets.get("negative", ())))

    # ------------------------------------------------------------------
    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Upper-case alphabetic tokens; the LM dictionary is upper case."""
        return [t.upper() for t in _TOKEN_RE.findall(text or "")]

    # ------------------------------------------------------------------
    def score_tokens(self, tokens: list[str], prefix: str = "lm") -> dict[str, float]:
        """Count category hits and build the tone measures for one document."""
        n = len(tokens)
        out: dict[str, float] = {}
        if n == 0:
            for k in ("tone", "net", "pos_pct", "neg_pct", "unc_pct", "lit_pct",
                      "constraining_pct", "modal_weak_pct", "modal_strong_pct"):
                out[f"{prefix}_{k}"] = np.nan
            out[f"{prefix}_n_words"] = 0
            return out

        pos_set = self.sets.get("positive", set())
        neg_set = self.sets.get("negative", set())

        n_pos = n_neg = n_flipped = 0
        w = self.negation_window
        for i, tok in enumerate(tokens):
            if tok in pos_set:
                # LM negation rule: check the `w` preceding tokens for a negator.
                window = tokens[max(0, i - w):i]
                if any(t in self.negators for t in window):
                    n_flipped += 1
                    n_neg += 1
                else:
                    n_pos += 1
            elif tok in neg_set:
                n_neg += 1

        def pct(cat: str) -> float:
            s = self.sets.get(cat)
            if not s:
                return np.nan
            return sum(1 for t in tokens if t in s) / n

        denom = n_pos + n_neg
        out[f"{prefix}_tone"] = (n_pos - n_neg) / denom if denom else 0.0
        out[f"{prefix}_net"] = (n_pos - n_neg) / n
        out[f"{prefix}_pos_pct"] = n_pos / n
        out[f"{prefix}_neg_pct"] = n_neg / n
        out[f"{prefix}_unc_pct"] = pct("uncertainty")
        out[f"{prefix}_lit_pct"] = pct("litigious")
        out[f"{prefix}_constraining_pct"] = pct("constraining")
        out[f"{prefix}_modal_weak_pct"] = pct("modal_weak")
        out[f"{prefix}_modal_strong_pct"] = pct("modal_strong")
        out[f"{prefix}_n_words"] = n
        out[f"{prefix}_n_negated"] = n_flipped
        return out

    def score_text(self, text: str, prefix: str = "lm") -> dict[str, float]:
        return self.score_tokens(self.tokenize(text), prefix=prefix)
