"""Stage 1 -- build the transcript panel.

Reads the Hugging Face S&P 500 earnings-call corpus (33,362 transcripts, 685
tickers, 2005-2025), selects a sector-stratified basket of tickers over the
configured window, splits every call into prepared remarks and Q&A, and writes
a tidy panel to ``data/interim/calls.parquet``.

Run:  python scripts/01_collect_transcripts.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for, project_root  # noqa: E402
from ecsa.textprep import parse_call  # noqa: E402
from ecsa.utils import get_logger, save_table, set_seed, timed  # noqa: E402

logger = get_logger("ecsa.collect")

HF_REPO = "kurry/sp500_earnings_transcripts"
HF_FILE = "parquet_files/part-0.parquet"
LOCAL_PARQUET = "data/external/hf_sp500_transcripts/parquet_files/part-0.parquet"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CONSTITUENTS_CSV = "data/external/sp500_constituents_wikipedia.csv"


# ---------------------------------------------------------------------------
def ensure_corpus() -> Path:
    """Return the local path to the transcript parquet, downloading if needed."""
    root = project_root()
    local = root / LOCAL_PARQUET
    if local.exists():
        logger.info("Corpus present: %s (%.2f GB)", local, local.stat().st_size / 1e9)
        return local

    logger.info("Downloading %s/%s (~1.8 GB, one time)", HF_REPO, HF_FILE)
    from huggingface_hub import hf_hub_download

    hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset",
                    local_dir=str(root / "data/external/hf_sp500_transcripts"))
    return local


def ensure_constituents() -> pd.DataFrame:
    """S&P 500 membership with GICS sectors (Wikipedia snapshot, cached)."""
    root = project_root()
    dest = root / CONSTITUENTS_CSV
    if not dest.exists():
        import io

        import requests

        logger.info("Fetching S&P 500 constituent list")
        r = requests.get(WIKI_URL, headers={"User-Agent": "ecsa-research/1.0"}, timeout=60)
        r.raise_for_status()
        tbl = pd.read_html(io.StringIO(r.text))[0]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tbl.to_csv(dest, index=False)

    df = pd.read_csv(dest)
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    return df[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].rename(
        columns={"Symbol": "ticker", "Security": "company",
                 "GICS Sector": "sector", "GICS Sub-Industry": "industry"})


# ---------------------------------------------------------------------------
def build_index(parquet: Path) -> pd.DataFrame:
    """Cheap metadata-only pass: which calls exist, for whom, when."""
    pf = pq.ParquetFile(parquet)
    idx = pf.read(columns=["symbol", "year", "quarter", "date"]).to_pandas()
    idx["date"] = pd.to_datetime(idx["date"], errors="coerce")
    idx = idx.dropna(subset=["date", "symbol"])
    idx["ticker"] = idx["symbol"].astype(str).str.strip().str.upper()
    return idx


def select_basket(idx: pd.DataFrame, constituents: pd.DataFrame,
                  cfg) -> pd.DataFrame:
    """Choose a sector-stratified basket of tickers.

    Stratification matters because sector composition is confounded with tone:
    utilities and staples talk in a flat, hedged register while technology talks
    in superlatives. A basket that over-weighted one sector would let a sector
    effect masquerade as a sentiment effect.
    """
    s = cfg["sample"]
    start, end = pd.Timestamp(s["start_date"]), pd.Timestamp(s["end_date"])
    win = idx[(idx["date"] >= start) & (idx["date"] <= end)]

    counts = (win.groupby("ticker").size().rename("n_calls").reset_index()
              .merge(constituents, on="ticker", how="inner"))
    counts = counts[counts["n_calls"] >= s["min_calls_per_ticker"]]

    n_target = int(s["n_tickers"])
    if not s["stratify_by_sector"]:
        return counts.nlargest(n_target, "n_calls")

    # Proportional allocation across the 11 GICS sectors, with a floor of 3 so
    # that small sectors (Energy, Materials) are still estimable on their own.
    sectors = counts["sector"].value_counts()
    weights = sectors / sectors.sum()
    quota = (weights * n_target).round().astype(int).clip(lower=3)

    picks = []
    for sector, k in quota.items():
        pool = counts[counts["sector"] == sector].sort_values(
            ["n_calls", "ticker"], ascending=[False, True])
        picks.append(pool.head(int(k)))
    basket = pd.concat(picks, ignore_index=True)

    # Trim or top up to hit the target exactly, keeping the best-covered names.
    if len(basket) > n_target:
        basket = basket.sort_values(["n_calls", "ticker"], ascending=[False, True]).head(n_target)
    elif len(basket) < n_target:
        rest = counts[~counts["ticker"].isin(basket["ticker"])]
        basket = pd.concat([basket, rest.nlargest(n_target - len(basket), "n_calls")],
                           ignore_index=True)
    return basket.sort_values("ticker").reset_index(drop=True)


def extract_calls(parquet: Path, tickers: set[str], cfg) -> pd.DataFrame:
    """Stream the corpus and parse the calls belonging to the basket."""
    s, t = cfg["sample"], cfg["text"]
    start, end = pd.Timestamp(s["start_date"]), pd.Timestamp(s["end_date"])
    pf = pq.ParquetFile(parquet)

    cols = ["symbol", "year", "quarter", "date", "company_name",
            "content", "structured_content"]
    rows: list[dict] = []
    seen = 0
    for batch in pf.iter_batches(batch_size=256, columns=cols):
        df = batch.to_pandas()
        seen += len(df)
        df["ticker"] = df["symbol"].astype(str).str.strip().str.upper()
        df = df[df["ticker"].isin(tickers)]
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        if df.empty:
            continue

        for _, r in df.iterrows():
            pc = parse_call(
                r["content"], r["structured_content"],
                min_sentence_words=t["min_sentence_words"],
                max_sentence_words=t["max_sentence_words"],
                drop_operator_turns=t["drop_operator_turns"],
                drop_safe_harbor=t["drop_safe_harbor"],
            )
            if pc.n_words < s["min_transcript_words"]:
                continue
            rows.append({
                "ticker": r["ticker"],
                "company": r["company_name"],
                "call_datetime": r["date"],
                "fiscal_year": int(r["year"]) if pd.notna(r["year"]) else None,
                "fiscal_quarter": int(r["quarter"]) if pd.notna(r["quarter"]) else None,
                "split_method": pc.split_method,
                "n_turns": pc.n_turns,
                "n_qa_turns": pc.n_qa_turns,
                "n_words": pc.n_words,
                "n_words_md": len(pc.md_text.split()),
                "n_words_qa": len(pc.qa_text.split()),
                "n_sent_md": len(pc.md_sentences),
                "n_sent_qa": len(pc.qa_sentences),
                "md_text": pc.md_text,
                "qa_text": pc.qa_text,
                "md_sentences": pc.md_sentences,
                "qa_sentences": pc.qa_sentences,
            })
        logger.info("scanned %d rows, kept %d calls", seen, len(rows))

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No calls extracted -- check the basket and date window.")

    # One call per ticker-quarter. Duplicates exist in the source where a call
    # was re-transcribed; keep the longest version.
    out = (out.sort_values("n_words", ascending=False)
              .drop_duplicates(subset=["ticker", "fiscal_year", "fiscal_quarter"])
              .sort_values(["ticker", "call_datetime"])
              .reset_index(drop=True))
    out["call_id"] = (out["ticker"] + "_" + out["fiscal_year"].astype(str)
                      + "Q" + out["fiscal_quarter"].astype(str))
    return out


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit-tickers", type=int, default=None,
                    help="Override config n_tickers (useful for a smoke test).")
    args = ap.parse_args(argv)

    cfg = load_config()
    set_seed()

    with timed("stage 1: collect transcripts", logger):
        parquet = ensure_corpus()
        constituents = ensure_constituents()
        idx = build_index(parquet)
        logger.info("corpus index: %d calls, %d tickers, %s to %s",
                    len(idx), idx["ticker"].nunique(),
                    idx["date"].min().date(), idx["date"].max().date())

        if args.limit_tickers:
            cfg["sample"]["n_tickers"] = args.limit_tickers
        basket = select_basket(idx, constituents, cfg)
        logger.info("basket: %d tickers across %d sectors",
                    len(basket), basket["sector"].nunique())

        calls = extract_calls(parquet, set(basket["ticker"]), cfg)
        calls = calls.merge(basket[["ticker", "sector", "industry"]], on="ticker", how="left")

        out = path_for("data_interim") / "calls.parquet"
        calls.to_parquet(out, index=False)
        basket.to_csv(path_for("data_interim") / "basket.csv", index=False)

        logger.info("wrote %s: %d calls, %d tickers, %s to %s",
                    out, len(calls), calls["ticker"].nunique(),
                    calls["call_datetime"].min().date(), calls["call_datetime"].max().date())

        # --- data-quality audit table -----------------------------------
        audit = pd.DataFrame({
            "metric": ["calls", "tickers", "sectors",
                       "median words per call", "median MD words", "median QA words",
                       "median MD sentences", "median QA sentences",
                       "MD share of words (median)",
                       "calls with empty QA", "split via operator cue",
                       "split via operator fallback", "unsplit"],
            "value": [
                len(calls), calls["ticker"].nunique(), calls["sector"].nunique(),
                calls["n_words"].median(), calls["n_words_md"].median(),
                calls["n_words_qa"].median(), calls["n_sent_md"].median(),
                calls["n_sent_qa"].median(),
                round((calls["n_words_md"] / calls["n_words"]).median(), 3),
                int((calls["n_sent_qa"] == 0).sum()),
                int((calls["split_method"] == "operator_cue").sum()),
                int((calls["split_method"] == "operator_second").sum()),
                int((calls["split_method"] == "unsplit").sum()),
            ],
        })
        save_table(audit, "t01_transcript_audit", float_fmt="%.1f",
                   caption="Transcript corpus construction and parsing audit")
        print(audit.to_string(index=False))

        by_sector = (calls.groupby("sector")
                     .agg(tickers=("ticker", "nunique"), calls=("call_id", "size"),
                          median_words=("n_words", "median"))
                     .reset_index().sort_values("calls", ascending=False))
        save_table(by_sector, "t02_sample_by_sector", float_fmt="%.0f",
                   caption="Sample composition by GICS sector")
        print(by_sector.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
