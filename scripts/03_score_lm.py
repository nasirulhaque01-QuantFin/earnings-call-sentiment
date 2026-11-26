"""Stage 3 -- Loughran-McDonald dictionary tone (the baseline).

Scores every call, and separately its prepared-remarks and Q&A sections, with
the LM (2011) finance dictionary including the negation rule. Cheap: the whole
corpus takes well under a minute, which is precisely the point of the
comparison -- the dictionary costs nothing, so FinBERT has to earn its keep.

Run:  python scripts/03_score_lm.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.sentiment_lm import LMDictionary, ensure_lm_dictionary  # noqa: E402
from ecsa.utils import get_logger, save_table, timed  # noqa: E402

logger = get_logger("ecsa.score_lm")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    load_config()
    interim = path_for("data_interim")
    calls = pd.read_parquet(interim / "calls.parquet",
                            columns=["call_id", "md_text", "qa_text"])
    if args.limit:
        calls = calls.head(args.limit)

    path = ensure_lm_dictionary()
    logger.info("LM dictionary at %s", path)
    lm = LMDictionary()

    rows: list[dict] = []
    with timed("stage 3: LM scoring", logger):
        for i, r in calls.iterrows():
            md_tokens = lm.tokenize(r["md_text"])
            qa_tokens = lm.tokenize(r["qa_text"])
            rec = {"call_id": r["call_id"]}
            rec.update(lm.score_tokens(md_tokens + qa_tokens, prefix="lm"))
            rec.update(lm.score_tokens(md_tokens, prefix="lm_md"))
            rec.update(lm.score_tokens(qa_tokens, prefix="lm_qa"))
            rows.append(rec)
            if (i + 1) % 500 == 0:
                logger.info("%d/%d calls", i + 1, len(calls))

    out = pd.DataFrame(rows)
    dest = interim / "lm_scores.parquet"
    out.to_parquet(dest, index=False)
    logger.info("wrote %s: %d calls", dest, len(out))

    cols = ["lm_tone", "lm_net", "lm_pos_pct", "lm_neg_pct", "lm_unc_pct",
            "lm_lit_pct", "lm_constraining_pct", "lm_modal_weak_pct",
            "lm_md_tone", "lm_qa_tone"]
    desc = out[cols].describe().T.reset_index().rename(columns={"index": "measure"})
    save_table(desc, "t04_lm_descriptives", float_fmt="%.4f",
               caption="Loughran-McDonald tone measures: descriptive statistics")
    print(desc.round(4).to_string(index=False))

    # A quick sanity read: dictionary word lists should be large, and the
    # negation rule should fire on a non-trivial minority of positive words.
    logger.info("negated positives: %.2f%% of all positive hits",
                100 * out["lm_n_negated"].sum()
                / max(out["lm_n_negated"].sum() + out["lm_pos_pct"].mul(out["lm_n_words"]).sum(), 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
