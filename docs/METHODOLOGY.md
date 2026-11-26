# Methodology

This document states the research design precisely enough to be criticised. It
is organised as the pipeline runs: sample, text, tone measurement, event study,
inference, robustness, and the things that are wrong with all of it.

Every parameter named below lives in `config/config.yaml`. Nothing in the
pipeline hard-codes a research-design choice.

---

## 1. Research question

> Does the tone of a quarterly earnings conference call predict abnormal equity
> returns over the one- to five-trading-day window *after* the call, once the
> announcement-day reaction has already occurred?

The qualifier is the whole question. Tone is trivially correlated with the
*contemporaneous* return: a call in which management reports a good quarter is
both upbeat and accompanied by a price rise. That correlation demonstrates only
that the text scorer works. The economically interesting question is whether
tone carries information the market has *not yet* impounded by the close of the
announcement day — which is a test of semi-strong-form efficiency in the
specific form studied by the post-earnings-announcement-drift literature.

We therefore report the day-0 coefficient as a **validation diagnostic**, and
treat the CAR[1,5] coefficient as the **result**.

---

## 2. Sample

### 2.1 Transcripts

Source: `kurry/sp500_earnings_transcripts` on the Hugging Face Hub — 33,362
earnings-call transcripts for 685 S&P 500 and US large-cap tickers, 2005-2025,
with speaker-level segmentation (`structured_content`: an ordered list of
`{speaker, text}` turns).

Filters applied, in order:

| Filter | Rationale |
|---|---|
| Call date in `[2019-01-01, 2024-12-31]` | Six years spanning the pandemic crash, the 2022 bear market and the 2023-24 rally, so the result is not a single-regime artefact |
| Ticker in the current S&P 500 constituent list | Provides GICS sector labels for stratification; see the survivorship caveat in §7 |
| At least 18 calls in window | Excludes tickers with sparse coverage that would contribute unstable firm-level estimates |
| Transcript at least 1,500 words | Removes truncated or partially transcribed calls |
| One call per ticker-fiscal-quarter, keeping the longest | The source contains occasional re-transcriptions of the same call |

**Basket selection.** 100 tickers, allocated across the eleven GICS sectors in
proportion to each sector's representation among eligible tickers, with a floor
of three per sector so that small sectors remain separately estimable. Within
each sector quota, tickers are taken in descending order of call count (ties
broken alphabetically, so the selection is deterministic).

Sector stratification is not cosmetic. Verbal register is strongly
sector-specific — utilities and consumer staples speak in a flat, hedged style
while technology firms speak in superlatives — and sector is separately related
to expected returns. An unstratified basket would let a sector effect appear as
a sentiment effect.

**Resulting sample: 2,397 calls, 100 firms, 11 sectors.**

### 2.2 Market data

* **Prices** — Yahoo Finance via `yfinance`, split- and dividend-adjusted daily
  closes (`auto_adjust=True`). Returns are simple arithmetic daily returns,
  which is what the additive abnormal-return algebra assumes. Volume is
  retained to build the size and abnormal-volume controls.
* **Market proxy** — SPY, used by the market-adjusted and market-model
  benchmarks.
* **Factors** — Kenneth French data library, daily Fama-French five factors
  plus the momentum factor and the risk-free rate. The source reports
  percentages; the loader divides by 100. (Getting this wrong by a factor of
  100 is the classic route to a spectacular and meaningless alpha, so the
  conversion is asserted in the coverage audit: mean daily `rf` should be a
  fraction of a basis point, not several.)

The download window is padded 500 calendar days before the first call and 90
days after the last, so every estimation and event window is fully covered.

---

## 3. Text processing

### 3.1 Section split

Each call is divided into:

* **MD (management discussion)** — scripted prepared remarks.
* **QA** — the unscripted analyst question-and-answer session.

The split matters because the two halves are different objects. Prepared
remarks are drafted in advance by investor-relations staff and reviewed by
counsel; the Q&A is spontaneous. Prior work (Matsumoto, Pronk & Roelofsen 2011;
Mayew & Venkatachalam 2012) locates the incremental information in the
unscripted portion.

The splitter uses cascading rules on the speaker turns, and records which rule
fired so that coverage can be audited rather than assumed:

1. `operator_cue` — an operator turn **after the opening turn** containing a
   Q&A hand-off phrase.
2. `operator_second` — the operator's second appearance, which is the hand-off
   by convention when no phrase matches.
3. `text_cue` — the phrase appears in a non-opening turn (vendors that merge
   the operator into another speaker).
4. `unsplit` — no structure found; the whole call is treated as MD and flagged.

> **The trap.** The operator's *opening* turn almost always pre-announces the
> Q&A ("after the speakers' remarks there will be a question-and-answer
> session. [Operator Instructions]"). Matching the cue naively cuts at turn 0,
> assigns the entire call to Q&A, and empties the MD section. This is a silent
> failure — nothing errors, the numbers simply become wrong. Every rule above is
> anchored past the opening turn for this reason, and
> `TestSectionSplit::test_opening_operator_turn_does_not_trigger_split` is the
> regression test.

Achieved coverage: 2,180 `operator_cue`, 211 `operator_second`, 5 `unsplit`
(0.2%). Median MD share of words: **36.2%** — consistent with the roughly
one-third / two-thirds split reported in the literature.

### 3.2 Sentence splitting

FinBERT is a *sentence* classifier, so sentence boundaries are a first-order
input, not a detail: a fragment scores differently from the clause it came
from. The splitter masks constructs a naive `[.!?]` rule would shatter —
decimals (`12.5%`, `$1.4`), titles (`Mr.`, `Dr.`), corporate suffixes (`Inc.`,
`Ltd.`), single initials, and `U.S.` — then splits, then unmasks.

Two calibrations worth noting:

* Fiscal-period tokens (`Q1`-`Q4`, `FY`, `CY`) are **deliberately not**
  protected. "…grew 12% in Q3." ends a sentence far more often than "Q3."
  abbreviates anything; protecting them welded adjacent sentences together.
* A split fires only when the following token begins with an upper-case letter,
  digit, quote or bracket, which suppresses spurious breaks on residue.

Sentences shorter than 5 words are dropped (speaker labels, "Thank you.",
transcription artefacts). Sentences longer than 120 words are almost always
missing punctuation in the source and are chopped at clause boundaries, so
FinBERT sees coherent units rather than silently truncating a 400-word run-on.

### 3.3 Boilerplate removal

Safe-harbour and forward-looking-statement disclaimers are removed. These
paragraphs are near-identical across firms and quarters and are dense in LM
"uncertainty" and "litigious" words; leaving them in mechanically biases the
dictionary measures by an amount that varies with how verbose a firm's counsel
is. Operator procedural instructions ("press star one") are likewise dropped.

---

## 4. Tone measurement

### 4.1 FinBERT

Model: `ProsusAI/finbert` (Araci 2019) — BERT-base further pre-trained on a
financial corpus and fine-tuned on the Financial PhraseBank for three-way
sentence classification. Inference runs in **PyTorch, fp32**, on CPU.

Call-level aggregation, from the per-sentence posteriors:

| Measure | Definition |
|---|---|
| `fb_net_tone` | mean over sentences of *P*(pos) − *P*(neg) — **the headline** |
| `fb_net_tone_wtd` | the same, weighted by sentence word count |
| `fb_pos_share`, `fb_neg_share`, `fb_neu_share` | fraction of sentences by arg-max label |
| `fb_polarity` | (*n*<sub>pos</sub> − *n*<sub>neg</sub>) / (*n*<sub>pos</sub> + *n*<sub>neg</sub>), hard-label tone |
| `fb_disagreement` | standard deviation of per-sentence net tone (tone dispersion) |

The soft measure is the headline because it retains the model's confidence and
is materially less noisy than counting arg-max labels, particularly for short
sections.

**Sentence budget.** At most 200 sentences per call are scored (the median call
has ~390). The budget is split between MD and QA *in proportion to their
lengths*, and within each section the sentences are drawn as an evenly spaced
systematic subsample. Taking the first *N* sentences instead would score only
the scripted opening, discarding the Q&A entirely — a bias correlated with call
length, which is itself correlated with firm size.

*Cost of the cap.* Per-sentence net tone has a standard deviation of roughly
0.5, so the standard error of a call mean over 200 sentences is
0.5/√200 ≈ 0.035. Against a cross-sectional standard deviation of call tone of
roughly 0.12-0.15, the implied reliability is ≈ 0.93, i.e. coefficients are
attenuated towards zero by roughly 7%. This biases *against* finding an effect.

**Throughput and why not to quantise.** Sentences are length-bucketed before
batching (each batch pads to its own maximum) and pooled across 16 calls at a
time, which roughly tripled throughput versus naive per-section batching.
Two faster alternatives were benchmarked and **rejected**:

| Backend | Throughput | Sentence-label agreement with fp32 |
|---|---|---|
| PyTorch fp32 (**used**) | ~25 sent/s | — |
| PyTorch int8 dynamic | ~46 sent/s | 84.0% |
| ONNX Runtime fp32 | ~42 sent/s | 100% (max abs diff 7e-6) |
| ONNX Runtime int8 | ~88 sent/s | 87.4% |
| PyTorch bf16 autocast | ~4 sent/s | 99.9% |

Both int8 paths move more than one sentence label in eight. That is too much
distortion to carry into published estimates in exchange for a constant factor
of speed, so the study runs on unquantised PyTorch.

### 4.2 Loughran-McDonald baseline

Source: the LM Master Dictionary (86,486 words), redistributed inside the
`pysentiment2` PyPI package. The canonical Notre Dame SRAF distribution sits
behind rate-limited Google Drive links that fail unattended; the file is
identical. The loader asserts the expected vintage (354 positive and 2,355
negative words), which is checked in the test suite so a silently different
dictionary cannot enter.

**Negation.** Following LM (2011, §II.B), a positive word is reclassified as
negative when any of the three preceding tokens is a negator. Negation of
*negative* words is deliberately not mirrored: double negatives ("not weak")
are rare and unreliable in speech. In this corpus the rule fires on 0.86% of
positive-word occurrences.

**Measures.** `lm_tone` = (pos − neg)/(pos + neg) is the headline (scale-free);
`lm_net` = (pos − neg)/total words is reported for comparability with the 10-K
literature. Category rates for uncertainty, litigious, constraining and weak/
strong modal language are also computed — weak modal language ("may", "could")
being the classic marker of hedged guidance.

---

## 5. Event study

### 5.1 Event-day alignment

Event day 0 is **the first trading session on which the call's information can
be traded**:

* Call at or after 16:00 ET (the closing bell) → next trading session.
* Call before 16:00 on a trading day → that session.
* Call on a weekend or holiday → next session.

In this sample 26.2% of calls are after-hours and 44.5% are pre-market, so the
convention is doing real work; a uniform "same day" rule would misalign a
quarter of the sample by one day and convert a drift test into a test of the
announcement reaction.

**Validation.** Earnings announcements produce a large, transient volatility
spike. The cross-sectional standard deviation of abnormal returns in event time
is therefore an assumption-free test of the alignment. Observed: ~135 bp on
ordinary days, **490 bp on day 0** — a 3.6× spike sitting exactly where it
should (Figure 5). Eleven calls carry a midnight timestamp (no time recorded)
and are flagged `timing_ambiguous`.

### 5.2 Normal-return benchmarks

Four benchmarks are estimated for every event over the window [−252, −31]
trading days (minimum 120 valid observations). Ending 31 days before the event
keeps the estimation window clear of the prior quarter's announcement.

| Model | Specification |
|---|---|
| `market_adjusted` | AR = *r* − *r*<sub>mkt</sub>; α ≡ 0, β ≡ 1, nothing estimated |
| `market_model` | *r* on a constant and *r*<sub>mkt</sub> |
| `ff3` (**primary**) | *r* − *r*<sub>f</sub> on a constant, MKT-RF, SMB, HML |
| `ff5_mom` | adds RMW, CMA and momentum |

`market_adjusted` is included precisely because it cannot overfit: with no free
parameters it provides a floor under the other three.

### 5.3 Abnormal returns and the variance of a CAR

Abnormal returns are **out-of-sample forecast errors**, not in-sample
residuals. Their variance therefore exceeds the estimation residual variance by
the leverage of the event-window factor realisations. For an event day *t*:

$$\operatorname{Var}(AR_t) = s^2\,(1 + h_t), \qquad h_t = x_t'(X'X)^{-1}x_t$$

Cumulating over a *K*-day window the cross terms do **not** vanish:

$$\operatorname{Var}(CAR) = s^2\Big(K + \mathbf{1}'X_{\text{evt}}(X'X)^{-1}X_{\text{evt}}'\mathbf{1}\Big)$$

This is the exact multi-factor generalisation of Patell's (1976) scalar
adjustment, and it is what the code computes for every event and every window.
`TestPredictionVariance` checks it reduces to the textbook scalar market-model
formula in the one-factor case, and that the cumulated variance strictly
exceeds the naive *K·s²*.

CARs are winsorised at the 1st and 99th percentiles. Daily returns are fat
tailed; without winsorisation a handful of events dominate every
cross-sectional mean. Un-winsorised columns are retained with a `_raw` suffix.

---

## 6. Inference

### 6.1 Event-study test battery

The plain cross-sectional t-test is consistent but badly behaved in exactly
this setting: earnings events cluster into four calendar seasons a year,
abnormal-return variance *rises* around announcements, and CARs are fat tailed
and skewed. Each additional statistic relaxes one of those problems, and
**agreement across the battery is the evidence**:

| Test | Relaxes |
|---|---|
| Cross-sectional *t* | (baseline) |
| Patell *Z* | scale differences across firms; includes the (L−2)/(L−4) correction for using an estimated residual variance |
| BMP (Boehmer-Musumeci-Poulsen 1991) | event-induced variance changes |
| Corrado (1989) rank | fat tails and skewness — fully distribution-free |
| Cowan (1992) generalised sign | non-50% baseline positive frequency, firm by firm |

### 6.2 Regressions

Cross-sectional regressions of CAR on tone use standard errors **two-way
clustered on firm and on event date** (Cameron, Gelbach & Miller 2011):
*V = V₁ + V₂ − V₁₂*, with a small-sample correction and a positive
semi-definite repair for the cases where the subtraction turns the matrix
indefinite. Both dimensions are necessary — the same firm recurs every quarter,
and dozens of firms report on the same morning.

Controls: the day-0 abnormal return (proxying the earnings surprise), log
average dollar volume (size), momentum over [−60,−2] and [−252,−61],
pre-event idiosyncratic volatility, and abnormal volume over [−5,−2]. Every
control window ends at day −2, so none can be contaminated by the announcement.

### 6.3 Standardisation, and the look-ahead it can hide

Tone enters as a **within-calendar-quarter z-score**. Tone drifts with the
business cycle (everyone is gloomy in 2020Q2) and that common component is not
a cross-sectional signal. In a regression this is simply a time fixed effect
and is standard.

It is **not** valid for a claim about tradability, because it uses the whole
quarter's cross-section including calls that had not yet happened. For the
calendar-time portfolio test, tone is therefore re-standardised on a strictly
**ex-ante expanding window** (mean and standard deviation of all *prior* calls,
lagged one observation, 50-call burn-in). An ex-ante specification is also
reported alongside the main regression table.

### 6.4 Calendar-time portfolios

The long-short quintile spread is aggregated to event dates and tested with a
Newey-West HAC standard error (5 lags), because overlapping five-day holding
periods induce autocorrelation that a naive standard error understates.

---

## 7. Known limitations

These are ordered by how much they should worry a reader.

1. **Survivorship bias.** The basket is drawn from the *current* S&P 500
   membership list, so firms delisted or removed during 2019-2024 never enter.
   The sample is tilted towards survivors. Direction of bias: against finding
   negative drift, since the worst outcomes are absent.
2. **No analyst expectations.** Without I/B/E/S consensus data there is no true
   earnings surprise. The day-0 abnormal return is a proxy, but it is noisy and
   partly endogenous — it is an *outcome* of the same news that generates tone,
   so conditioning on it is a "bad control" in the Angrist-Pischke sense. Both
   controlled and uncontrolled specifications are reported for this reason.
3. **Domain shift in FinBERT.** The Financial PhraseBank is analyst and news
   prose. Conference-call English is spoken, hedged, interrupted and full of
   disfluency. FinBERT has not been fine-tuned on it, and no
   conference-call-labelled validation set exists here to quantify the loss.
4. **Sentence cap attenuation.** ~7%, quantified in §4.1, biasing towards zero.
5. **Single transcript vendor.** Section-splitting rules are tuned to one
   corpus's conventions.
6. **Gross returns.** The calendar-time spread ignores transaction costs, which
   for a constantly rebalancing quintile strategy would plausibly consume a
   return of the magnitude estimated.
7. **Multiple testing.** Eight CAR windows × four benchmarks × several tone
   measures are reported. The headline window and model are fixed in
   `config.yaml` *a priori*, and the full grid is shown rather than the best
   cell, but no formal family-wise correction is applied.

---

## 8. Reproducibility

* `python run_all.py` runs all nine stages; `--smoke` does a 40-call end-to-end
  check of the plumbing in a couple of minutes, writing to isolated
  `*__smoke/` directories so it cannot clobber a real run's artefacts.
* On a laptop, run `python scripts/keep_awake.py --until-calls 2397` alongside
  stage 4. A sleeping machine freezes the scorer without killing it, which is
  indistinguishable from slow progress unless you are watching CPU time.
* Every stage writes a checkpoint, so the expensive FinBERT stage is resumable
  and the econometrics can be re-run without re-scoring text.
* Seeds are set for `random`, `numpy` and `torch` from
  `project.random_seed`. FinBERT inference is deterministic in fp32.
* `pytest tests/` runs 39 tests. The most important is `TestRecovery`, which
  builds a synthetic market with a known tone→drift relationship injected into
  days +1..+5, runs the real event-study code over it, and asserts the
  recovered slope is within 15% of the injected effect — and that no effect is
  found when none is injected.

---

## References

Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.

Boehmer, E., Musumeci, J., & Poulsen, A. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253-272.

Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway clustering. *Journal of Business & Economic Statistics*, 29(2), 238-249.

Corrado, C. J. (1989). A nonparametric test for abnormal security-price performance in event studies. *Journal of Financial Economics*, 23(2), 385-395.

Cowan, A. R. (1992). Nonparametric event study tests. *Review of Quantitative Finance and Accounting*, 2, 343-358.

Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *Journal of Finance*, 66(1), 35-65.

MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13-39.

Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes conference calls useful? *The Accounting Review*, 86(4), 1383-1414.

Mayew, W. J., & Venkatachalam, M. (2012). The power of voice: Managerial affective states and future firm performance. *Journal of Finance*, 67(1), 1-43.

Patell, J. M. (1976). Corporate forecasts of earnings per share and stock price behavior. *Journal of Accounting Research*, 14(2), 246-276.

Yang, Y., Uy, M. C. S., & Huang, A. (2020). *FinBERT: A Pretrained Language Model for Financial Communications.* arXiv:2006.08097.
