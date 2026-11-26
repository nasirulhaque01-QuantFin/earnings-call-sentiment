"""Stage 4 -- score every call with FinBERT (PyTorch, fp32).

This is the expensive stage: ~2,400 calls x up to 200 sentences each, scored
one sentence at a time by a BERT-base classifier on CPU. It therefore
checkpoints: if the process is interrupted, re-running resumes from the last
completed batch rather than starting over.

Sections are scored separately (prepared remarks vs Q&A) and then combined, so
that the analysis can ask whether the unscripted portion of the call carries
the information -- which is the substantive question the decomposition exists
to answer.

Run:  python scripts/04_score_finbert.py
      python scripts/04_score_finbert.py --limit 50     # smoke test
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.sentiment_finbert import FinBERTScorer  # noqa: E402
from ecsa.textprep import systematic_subsample  # noqa: E402
from ecsa.utils import get_logger, set_seed, timed  # noqa: E402

logger = get_logger("ecsa.score_finbert")


def _quiet_hub_logs() -> None:
    import logging

    for name in ("httpx", "huggingface_hub", "transformers", "filelock"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="Score only the first N calls.")
    ap.add_argument("--restart", action="store_true", help="Ignore existing checkpoint.")
    args = ap.parse_args(argv)

    _quiet_hub_logs()
    cfg = load_config()
    set_seed()
    fb = cfg["finbert"]

    calls = pd.read_parquet(path_for("data_interim") / "calls.parquet")
    if args.limit:
        calls = calls.head(args.limit)
    logger.info("loaded %d calls", len(calls))

    ckpt = path_for("data_interim") / "finbert_scores.parquet"
    done: set[str] = set()
    existing = pd.DataFrame()
    if ckpt.exists() and not args.restart:
        existing = pd.read_parquet(ckpt)
        done = set(existing["call_id"])
        logger.info("resuming: %d calls already scored", len(done))

    todo = calls[~calls["call_id"].isin(done)]
    # Process in a deterministic shuffled order. The corpus is sorted by ticker,
    # so scoring it in file order means any partial checkpoint covers only the
    # alphabetically-first firms -- a sector-skewed subset. Shuffling makes every
    # intermediate checkpoint a representative random sample of the corpus,
    # which matters because this stage runs for hours.
    todo = todo.sample(
        frac=1.0, random_state=cfg["project"]["random_seed"]).reset_index(drop=True)
    if todo.empty:
        logger.info("nothing to do -- all calls scored")
        return 0

    cap = int(fb["max_sentences_per_call"])
    est_sent = int(todo.apply(
        lambda r: min(len(r["md_sentences"]) + len(r["qa_sentences"]), cap), axis=1).sum())
    logger.info("%d calls to score, ~%d sentences (cap %d per call)", len(todo), est_sent, cap)

    scorer = FinBERTScorer(model_name=fb["model_name"], max_length=fb["max_length"],
                           batch_size=fb["batch_size"], device=fb["device"],
                           threads=fb["fp32_threads"])

    rows: list[dict] = []
    n_sent_done = 0
    t0 = time.perf_counter()
    every = int(fb.get("checkpoint_every", 50))
    chunk = int(fb.get("calls_per_batch", 16))

    def prepare(r) -> tuple[list[str], list[str]]:
        """Apply the sentence cap, apportioned across the two sections.

        Splitting the budget in proportion to section length keeps the cap from
        silently reweighting the call towards whichever section is shorter.
        """
        md, qa = list(r["md_sentences"]), list(r["qa_sentences"])
        total = len(md) + len(qa)
        if total > cap and total > 0:
            cap_md = int(round(cap * len(md) / total)) if md else 0
            cap_md = min(max(cap_md, 1 if md else 0), cap)
            md = systematic_subsample(md, cap_md)
            qa = systematic_subsample(qa, cap - cap_md)
        return md, qa

    with timed("stage 4: FinBERT scoring", logger):
        # Sentences are pooled across a chunk of calls before inference. This
        # matters a great deal: length bucketing only pays off with a deep pool,
        # and per-call batching leaves a ragged half-empty batch at the end of
        # every section. Pooling roughly tripled throughput in testing.
        for start in range(0, len(todo), chunk):
            block = todo.iloc[start:start + chunk]
            prepared = [prepare(r) for _, r in block.iterrows()]

            pool: list[str] = []
            spans: list[tuple[int, int, int]] = []  # (md_start, qa_start, end)
            for md, qa in prepared:
                a = len(pool); pool.extend(md)
                b = len(pool); pool.extend(qa)
                spans.append((a, b, len(pool)))

            probs = scorer.score_sentences(pool)

            for (md, qa), (a, b, c), (_, r) in zip(prepared, spans, block.iterrows()):
                p_md, p_qa, p_all = probs[a:b], probs[b:c], probs[a:c]
                rec = {"call_id": r["call_id"]}
                rec.update(FinBERTScorer.aggregate(p_all, md + qa, prefix="fb"))
                rec.update(FinBERTScorer.aggregate(p_md, md, prefix="fb_md"))
                rec.update(FinBERTScorer.aggregate(p_qa, qa, prefix="fb_qa"))
                rows.append(rec)

            n_sent_done += len(pool)
            done_calls = start + len(block)
            if done_calls % every < chunk or done_calls == len(todo):
                elapsed = time.perf_counter() - t0
                rate = n_sent_done / max(elapsed, 1e-9)
                remaining = max(est_sent - n_sent_done, 0) / max(rate, 1e-9)
                logger.info("%d/%d calls | %d sents | %.1f sent/s | eta %.1f min",
                            done_calls, len(todo), n_sent_done, rate, remaining / 60)
                pd.concat([existing, pd.DataFrame(rows)],
                          ignore_index=True).to_parquet(ckpt, index=False)

    out = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    out = out.drop_duplicates(subset=["call_id"], keep="last").reset_index(drop=True)
    out.to_parquet(ckpt, index=False)
    logger.info("wrote %s: %d calls scored", ckpt, len(out))
    print(out[["fb_net_tone", "fb_md_net_tone", "fb_qa_net_tone",
               "fb_pos_share", "fb_neg_share"]].describe().round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
