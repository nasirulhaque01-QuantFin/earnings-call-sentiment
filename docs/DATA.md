# Data provenance

Every dataset used, where it comes from, what the pipeline does to it, and
under what terms it may be used. All of it downloads automatically on first run
and is cached under `data/external/`.

---

## 1. Earnings-call transcripts

| | |
|---|---|
| **Source** | [`kurry/sp500_earnings_transcripts`](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts) on the Hugging Face Hub |
| **Size** | 33,362 transcripts · 685 tickers · 2005-10-13 to 2025-05-15 · 1.82 GB (single parquet) |
| **Licence** | MIT (as declared in the dataset card) |
| **Cached to** | `data/external/hf_sp500_transcripts/parquet_files/part-0.parquet` |

### Schema

| Field | Type | Notes |
|---|---|---|
| `symbol` | string | Ticker |
| `company_name` | string | |
| `company_id` | double | Capital IQ identifier |
| `year`, `quarter` | int | Fiscal period |
| `date` | string | Call datetime, `YYYY-MM-DD HH:MM:SS`, US Eastern |
| `content` | string | Full raw transcript |
| `structured_content` | list&lt;struct&lt;speaker, text&gt;&gt; | Ordered speaker turns — this is what the section splitter uses |

### Timing

The `date` field carries a real clock time for almost every call, and the
distribution is consistent with US Eastern exchange time: 44.5% of calls start
before 09:30, 26.2% at or after 16:00, with sharp modes at 08:30, 08:00, 10:00,
16:30 and 17:00. Eleven calls carry a midnight timestamp, which almost
certainly means no time was recorded; these are flagged `timing_ambiguous` in
the event panel rather than silently trusted.

### What the pipeline does to it

The 1.8 GB file is downloaded once. A metadata-only pass (four columns) builds
an index of what exists; the full scan then streams in 256-row batches and
keeps only basket tickers inside the sample window, so peak memory stays
modest. Parsing, section splitting and sentence splitting are described in
[`METHODOLOGY.md` §3](METHODOLOGY.md#3-text-processing).

---

## 2. Prices and volume

| | |
|---|---|
| **Source** | Yahoo Finance, via the [`yfinance`](https://github.com/ranaroussi/yfinance) package |
| **Coverage obtained** | 100 tickers + SPY · 1,912 trading days · 2017-08-21 to 2025-03-28 |
| **Cached to** | `data/interim/prices.parquet`, `data/interim/market.parquet` |

Downloaded with `auto_adjust=True`, so closes are adjusted for splits and
dividends; daily returns are simple arithmetic returns off those closes, which
is what the additive abnormal-return algebra assumes. Volume is retained to
build the size proxy (log average dollar volume) and the abnormal-volume
control.

The window is padded 500 calendar days before the first call and 90 days after
the last so that every estimation window ([−252, −31]) and event window is
fully covered.

> **Terms.** Yahoo Finance data is for personal and research use; it is not
> redistributed in this repository, only downloaded at runtime. It is a
> retail-grade source: it carries no delisted securities, which is one root of
> the survivorship caveat in the methodology.

---

## 3. Fama-French factors

| | |
|---|---|
| **Source** | [Kenneth R. French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Dartmouth |
| **Files** | `F-F_Research_Data_5_Factors_2x3_daily` and `F-F_Momentum_Factor_daily` |
| **Coverage obtained** | 15,854 daily observations, 1963-07-01 to 2026-06-30 |
| **Cached to** | `data/interim/factors.parquet` |

Columns after loading: `mkt_rf`, `smb`, `hml`, `rmw`, `cma`, `mom`, `rf`.

**Unit conversion.** The source files report factor returns in *percent*. The
loader divides by 100 to match the decimal returns computed from prices. This
is the single most common way to produce a spectacular and meaningless alpha,
so the coverage audit (`outputs/tables/t03_market_data_audit.csv`) prints mean
daily `mkt_rf` and `rf` in basis points — they should be single-digit basis
points per day, not hundreds.

> **Terms.** Freely available for research use, courtesy of Kenneth French.

---

## 4. S&P 500 constituents and GICS sectors

| | |
|---|---|
| **Source** | [Wikipedia: List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) |
| **Cached to** | `data/external/sp500_constituents_wikipedia.csv` |

Used for two things: restricting the universe, and supplying the GICS sector
label that the basket is stratified on.

> **Caveat.** This is a snapshot of *current* membership. Firms that were in the
> index during 2019-2024 but have since been removed do not appear, which is the
> direct source of the survivorship bias documented in
> [`METHODOLOGY.md` §7](METHODOLOGY.md#7-known-limitations). Point-in-time
> membership (CRSP, Compustat) would fix this and is the single highest-value
> upgrade to the data layer.
>
> Ticker symbols are normalised from Wikipedia's dotted form to Yahoo's hyphen
> form (`BRK.B` → `BRK-B`).

---

## 5. Loughran-McDonald Master Dictionary

| | |
|---|---|
| **Canonical source** | [Notre Dame Software Repository for Accounting and Finance (SRAF)](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) |
| **Obtained via** | the [`pysentiment2`](https://pypi.org/project/pysentiment2/) PyPI package, which redistributes the file as `pysentiment2/static/LM.csv` |
| **Size** | 86,486 words |
| **Cached to** | `data/external/LoughranMcDonald_MasterDictionary.csv` |

SRAF distributes the dictionary through Google Drive links that rate-limit and
fail in unattended runs (they returned "Quota exceeded" during development).
The `pysentiment2` copy is the same file and installs deterministically, so the
loader pulls it from there — falling back through three routes (already
installed → `pip download` and extract → a clear error telling the user where
to fetch it manually).

**Vintage assertion.** The loader checks the word-list sizes that identify this
dictionary release — **354 positive** and **2,355 negative** words — and the
test suite asserts them. A silently different dictionary vintage would shift
every tone number in the study, so it fails loudly instead.

Category columns used: `Positive`, `Negative`, `Uncertainty`, `Litigious`,
`Constraining`, and `Modal` (1 = strong, 2 = moderate, 3 = weak).

> **Terms.** Freely available for academic research; please cite Loughran &
> McDonald (2011).

---

## 6. FinBERT model weights

| | |
|---|---|
| **Source** | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) |
| **Base** | BERT-base-uncased, further pre-trained on financial text, fine-tuned on the Financial PhraseBank |
| **Labels** | `{0: positive, 1: negative, 2: neutral}` |
| **Cached to** | the standard Hugging Face cache (`~/.cache/huggingface`) |

The loader reads `id2label` from the model config and asserts the label set
matches expectations, then maps to a fixed internal `[pos, neg, neu]` column
order. An upstream relabelling would otherwise silently flip the sign of every
result in the study.

> **Terms.** Apache 2.0.

---

## Regenerating everything from scratch

```bash
rm -rf data/ outputs/          # or just data/interim and data/processed
python run_all.py
```

The 1.8 GB transcript download and the FinBERT weights are the only slow parts
of acquisition; everything else fetches in under a minute.
