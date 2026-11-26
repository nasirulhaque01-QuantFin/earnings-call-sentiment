"""FinBERT sentence-level tone scoring.

We use ``ProsusAI/finbert`` (Araci 2019), a BERT-base model further pre-trained
on a financial corpus and fine-tuned on the Financial PhraseBank. It is a
*sentence* classifier over {positive, negative, neutral}, so the unit of
analysis here is the sentence, and call-level tone is an aggregation of
sentence-level posteriors.

Two implementation details do most of the work:

1. **Length bucketing.** Sentences are sorted by token length before batching
   so that each batch pads to its own maximum rather than the global maximum.
   On a transcript corpus (sentence lengths ranging from 5 to 120 words) this
   is worth roughly a 2-3x speed-up on CPU, which is the difference between an
   overnight run and a coffee break. The original order is restored afterwards.

2. **Soft aggregation.** Call tone is the mean of ``P(positive) - P(negative)``
   rather than a count of arg-max labels. The soft version retains the model's
   confidence and is materially less noisy for calls with few sentences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import get_logger

logger = get_logger("ecsa.finbert")

# ProsusAI/finbert label order, read from the model config at load time and
# asserted against this expectation so a silent upstream relabelling cannot
# flip the sign of every result in the paper.
_EXPECTED_LABELS = {"positive", "negative", "neutral"}


class FinBERTScorer:
    """Batched FinBERT inference with length bucketing."""

    def __init__(self, model_name: str = "ProsusAI/finbert", max_length: int = 128,
                 batch_size: int = 64, device: str = "auto", threads: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if threads:
            torch.set_num_threads(int(threads))

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        logger.info("Loading %s on %s (max_length=%d, batch=%d)",
                    model_name, self.device, max_length, batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval().to(self.device)

        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        if set(id2label.values()) != _EXPECTED_LABELS:
            raise ValueError(f"Unexpected FinBERT labels: {id2label}")
        # Column order we standardise on everywhere downstream: pos, neg, neu.
        self.pos_ix = next(i for i, v in id2label.items() if v == "positive")
        self.neg_ix = next(i for i, v in id2label.items() if v == "negative")
        self.neu_ix = next(i for i, v in id2label.items() if v == "neutral")
        self.id2label = id2label

        self.max_length = int(max_length)
        self.batch_size = int(batch_size)

    # ------------------------------------------------------------------
    def score_sentences(self, sentences: list[str]) -> np.ndarray:
        """Return an ``(n, 3)`` array of probabilities ordered [pos, neg, neu]."""
        n = len(sentences)
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32)

        # --- bucket by length, remembering how to invert the permutation ---
        order = np.argsort([len(s) for s in sentences], kind="stable")
        inverse = np.empty(n, dtype=np.int64)
        inverse[order] = np.arange(n)

        probs = np.zeros((n, 3), dtype=np.float32)
        torch = self.torch
        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = [sentences[i] for i in idx]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                p = torch.softmax(logits, dim=-1).float().cpu().numpy()
                probs[start:start + len(idx), :] = p[:, [self.pos_ix, self.neg_ix, self.neu_ix]]

        return probs[inverse]

    # ------------------------------------------------------------------
    @staticmethod
    def aggregate(probs: np.ndarray, sentences: list[str] | None = None,
                  prefix: str = "fb") -> dict[str, float]:
        """Collapse sentence posteriors into call-level tone measures.

        Returns
        -------
        dict with keys (prefixed):
          ``net_tone``      mean(P(pos) - P(neg)) -- the headline soft measure
          ``net_tone_wtd``  the same, weighted by sentence word count
          ``pos_share``     fraction of sentences classified positive
          ``neg_share``     fraction classified negative
          ``neu_share``     fraction classified neutral
          ``polarity``      (n_pos - n_neg) / (n_pos + n_neg), hard-label tone
          ``disagreement``  std of the per-sentence net tone -- tone dispersion
          ``n_sentences``   sentences actually scored
        """
        out: dict[str, float] = {}
        n = probs.shape[0]
        if n == 0:
            for k in ("net_tone", "net_tone_wtd", "pos_share", "neg_share",
                      "neu_share", "polarity", "disagreement"):
                out[f"{prefix}_{k}"] = np.nan
            out[f"{prefix}_n_sentences"] = 0
            return out

        net = probs[:, 0] - probs[:, 1]
        labels = probs.argmax(axis=1)
        n_pos = int((labels == 0).sum())
        n_neg = int((labels == 1).sum())

        out[f"{prefix}_net_tone"] = float(net.mean())
        if sentences is not None and len(sentences) == n:
            w = np.array([max(len(s.split()), 1) for s in sentences], dtype=np.float64)
            out[f"{prefix}_net_tone_wtd"] = float(np.average(net, weights=w))
        else:
            out[f"{prefix}_net_tone_wtd"] = float(net.mean())
        out[f"{prefix}_pos_share"] = n_pos / n
        out[f"{prefix}_neg_share"] = n_neg / n
        out[f"{prefix}_neu_share"] = float((labels == 2).sum()) / n
        denom = n_pos + n_neg
        out[f"{prefix}_polarity"] = (n_pos - n_neg) / denom if denom else 0.0
        out[f"{prefix}_disagreement"] = float(net.std(ddof=1)) if n > 1 else 0.0
        out[f"{prefix}_n_sentences"] = n
        return out


def sentence_frame(sentences: list[str], probs: np.ndarray,
                   section: str) -> pd.DataFrame:
    """Tidy per-sentence output, retained for qualitative inspection."""
    return pd.DataFrame({
        "section": section,
        "sentence": sentences,
        "p_pos": probs[:, 0],
        "p_neg": probs[:, 1],
        "p_neu": probs[:, 2],
        "net": probs[:, 0] - probs[:, 1],
    })
