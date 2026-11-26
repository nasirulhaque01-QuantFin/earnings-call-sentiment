"""Stage 9 -- where, and why, FinBERT and the dictionary disagree.

The aggregate correlation between the two tone measures answers "how much do
they differ"; it does not answer "why". This stage scores a stratified sample of
individual sentences with both instruments and surfaces the cases where they
disagree most sharply, which is where the economics of the difference lives:
negation, forward-looking conditionals, and finance-specific words the
dictionary has no context for.

Run:  python scripts/09_qualitative.py --n-sentences 4000
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.sentiment_finbert import FinBERTScorer  # noqa: E402
from ecsa.sentiment_lm import LMDictionary  # noqa: E402
from ecsa.utils import get_logger, save_table, set_seed, timed  # noqa: E402

logger = get_logger("ecsa.qualitative")


def lm_sentence_tone(lm: LMDictionary, sentence: str) -> tuple[float, int, int]:
    """LM tone for a single sentence, with its raw positive/negative counts."""
    s = lm.score_text(sentence)
    n = s["lm_n_words"] or 1
    n_pos = int(round(s["lm_pos_pct"] * n))
    n_neg = int(round(s["lm_neg_pct"] * n))
    denom = n_pos + n_neg
    return ((n_pos - n_neg) / denom if denom else 0.0), n_pos, n_neg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-sentences", type=int, default=4000)
    ap.add_argument("--n-examples", type=int, default=12)
    args = ap.parse_args(argv)

    cfg = load_config()
    seed = set_seed()
    fb_cfg = cfg["finbert"]

    calls = pd.read_parquet(path_for("data_interim") / "calls.parquet",
                            columns=["call_id", "ticker", "md_sentences", "qa_sentences"])

    # Sample sentences across many calls rather than many sentences from a few,
    # so the sample reflects the corpus rather than a handful of talkative firms.
    rng = np.random.default_rng(seed)
    per_call = max(1, args.n_sentences // max(len(calls), 1) + 1)
    rows: list[dict] = []
    for _, r in calls.iterrows():
        for section, sents in (("MD", list(r["md_sentences"])),
                               ("QA", list(r["qa_sentences"]))):
            if not sents:
                continue
            k = min(per_call, len(sents))
            for i in rng.choice(len(sents), size=k, replace=False):
                rows.append({"call_id": r["call_id"], "ticker": r["ticker"],
                             "section": section, "sentence": sents[int(i)]})
    pool = pd.DataFrame(rows)
    if len(pool) > args.n_sentences:
        pool = pool.sample(args.n_sentences, random_state=seed).reset_index(drop=True)
    logger.info("scoring %d sentences from %d calls", len(pool), pool["call_id"].nunique())

    with timed("stage 9: qualitative comparison", logger):
        lm = LMDictionary()
        tones, pos_c, neg_c = zip(*[lm_sentence_tone(lm, s) for s in pool["sentence"]])
        pool["lm_tone"] = tones
        pool["lm_n_pos"] = pos_c
        pool["lm_n_neg"] = neg_c

        scorer = FinBERTScorer(model_name=fb_cfg["model_name"],
                               max_length=fb_cfg["max_length"],
                               batch_size=fb_cfg["batch_size"],
                               device=fb_cfg["device"], threads=fb_cfg["fp32_threads"])
        probs = scorer.score_sentences(pool["sentence"].tolist())
        pool["fb_pos"], pool["fb_neg"], pool["fb_neu"] = probs.T
        pool["fb_net"] = pool["fb_pos"] - pool["fb_neg"]

        def label3(x: float, thresh: float = 0.05) -> str:
            return "positive" if x > thresh else "negative" if x < -thresh else "neutral"

        pool["fb_label"] = [["positive", "negative", "neutral"][i] for i in probs.argmax(1)]
        pool["lm_label"] = pool["lm_tone"].map(label3)
        pool["gap"] = pool["fb_net"] - pool["lm_tone"]

        pool.to_parquet(path_for("data_processed") / "sentence_comparison.parquet",
                        index=False)

        # --- agreement structure ---------------------------------------
        xtab = pd.crosstab(pool["lm_label"], pool["fb_label"])
        xtab_pct = (100 * pd.crosstab(pool["lm_label"], pool["fb_label"],
                                      normalize="all")).round(2)
        agree = float((pool["lm_label"] == pool["fb_label"]).mean())
        corr = float(pool["lm_tone"].corr(pool["fb_net"]))

        save_table(xtab.reset_index(), "t16_sentence_label_crosstab", float_fmt="%.0f",
                   caption="Sentence-level labels: LM dictionary (rows) vs FinBERT "
                           "(columns)")
        summary = pd.DataFrame([
            {"metric": "sentences scored", "value": len(pool)},
            {"metric": "label agreement (%)", "value": 100 * agree},
            {"metric": "correlation of sentence tone", "value": corr},
            {"metric": "LM scores neutral (%)",
             "value": 100 * float((pool["lm_label"] == "neutral").mean())},
            {"metric": "FinBERT scores neutral (%)",
             "value": 100 * float((pool["fb_label"] == "neutral").mean())},
            {"metric": "LM has no sentiment word (%)",
             "value": 100 * float(((pool["lm_n_pos"] + pool["lm_n_neg"]) == 0).mean())},
        ])
        save_table(summary, "t17_sentence_agreement_summary", float_fmt="%.2f",
                   caption="Sentence-level agreement between the two instruments")
        print(summary.round(2).to_string(index=False))
        print("\nLabel cross-tab (% of all sentences):")
        print(xtab_pct.to_string())

        # --- illustrative disagreements ---------------------------------
        # Restrict to sentences the dictionary actually had an opinion about,
        # otherwise the "disagreements" are just sentences with no LM words.
        opinionated = pool[(pool["lm_n_pos"] + pool["lm_n_neg"]) > 0].copy()
        k = args.n_examples // 2

        fb_neg_lm_pos = (opinionated.nsmallest(k, "gap")
                         [["section", "sentence", "lm_tone", "lm_n_pos", "lm_n_neg",
                           "fb_net", "fb_label"]])
        fb_pos_lm_neg = (opinionated.nlargest(k, "gap")
                         [["section", "sentence", "lm_tone", "lm_n_pos", "lm_n_neg",
                           "fb_net", "fb_label"]])
        fb_neg_lm_pos["disagreement"] = "LM positive, FinBERT negative"
        fb_pos_lm_neg["disagreement"] = "LM negative, FinBERT positive"
        examples = pd.concat([fb_neg_lm_pos, fb_pos_lm_neg], ignore_index=True)
        examples["sentence"] = examples["sentence"].str.slice(0, 300)
        examples = examples[["disagreement", "section", "sentence", "lm_tone",
                             "lm_n_pos", "lm_n_neg", "fb_net", "fb_label"]]

        save_table(examples, "t18_disagreement_examples", float_fmt="%.3f",
                   caption="Sentences where the transformer and the dictionary "
                           "disagree most sharply")
        print("\n=== Illustrative disagreements ===")
        for _, r in examples.iterrows():
            print(f"\n[{r['disagreement']}] ({r['section']}) "
                  f"LM={r['lm_tone']:+.2f} (+{r['lm_n_pos']}/-{r['lm_n_neg']})  "
                  f"FinBERT={r['fb_net']:+.2f} ({r['fb_label']})")
            print(f"  \"{r['sentence']}\"")

        # --- figure ------------------------------------------------------
        import matplotlib.pyplot as plt

        from ecsa.plotting import PALETTE, save_fig, set_style
        set_style()
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

        ax = axes[0]
        for lab, colour in (("positive", PALETTE["blue"]),
                            ("negative", PALETTE["red"]),
                            ("neutral", PALETTE["grey"])):
            sub = pool[pool["lm_label"] == lab]
            ax.hist(sub["fb_net"], bins=40, histtype="step", lw=1.7,
                    color=colour, density=True, label=f"LM says {lab} (n={len(sub)})")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("FinBERT net tone for the same sentence")
        ax.set_ylabel("Density")
        ax.set_title("FinBERT's view of LM-labelled sentences")
        ax.legend(fontsize=8)

        ax = axes[1]
        vals = xtab_pct.reindex(index=["negative", "neutral", "positive"],
                                columns=["negative", "neutral", "positive"]).fillna(0)
        im = ax.imshow(vals.values, cmap="Blues")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals.values[i, j]
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if v > vals.values.max() * 0.6 else "black")
        ax.set_xticks(range(3)); ax.set_xticklabels(vals.columns)
        ax.set_yticks(range(3)); ax.set_yticklabels(vals.index)
        ax.set_xlabel("FinBERT label"); ax.set_ylabel("LM label")
        ax.set_title(f"Sentence-level agreement: {100*agree:.1f}%")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="% of sentences")

        fig.suptitle("Figure 11. Where the transformer and the dictionary part ways",
                     y=1.03, fontsize=12, fontweight="bold")
        save_fig(fig, "fig11_sentence_disagreement")
        logger.info("wrote fig11_sentence_disagreement")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
