"""Earnings Call Sentiment Analyzer (ecsa).

A reproducible research pipeline that

1. collects S&P 500 quarterly earnings-call transcripts and daily market data,
2. scores the tone of every call with (a) a finance-tuned transformer, FinBERT,
   and (b) the Loughran-McDonald (2011) finance dictionary, and
3. runs a formal event study testing whether call tone predicts abnormal
   returns over the one- to five-trading-day post-earnings window.

The package is deliberately split so that each stage writes a checkpoint to
disk: text scoring is expensive, and the econometrics should be re-runnable
without re-scoring 100k+ sentences.
"""

__version__ = "1.0.0"
__all__ = [
    "config",
    "utils",
    "textprep",
    "sentiment_lm",
    "sentiment_finbert",
    "eventstudy",
    "stats_tests",
    "plotting",
]
