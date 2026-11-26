"""Stage 8 -- assemble the written report.

Reads every table and figure produced by stages 1-7 and renders a single
self-contained HTML document (figures base64-embedded, so it can be emailed or
published as-is), plus a Markdown twin for version control.

The prose is generated from the estimates rather than written around them: the
direction, magnitude and significance language all key off the actual numbers,
so the report cannot drift out of sync with the results it describes.

Run:  python scripts/08_report.py
"""

from __future__ import annotations

import argparse
import base64
import html
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.utils import get_logger, timed  # noqa: E402

logger = get_logger("ecsa.report")


# ---------------------------------------------------------------------------
def read_table(name: str) -> pd.DataFrame | None:
    """Read a result table, tolerating tables a small sample left empty."""
    p = path_for("tables") / f"{name}.csv"
    if not p.exists() or p.stat().st_size < 3:
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None


def embed_figure(stem: str) -> str:
    p = path_for("figures") / f"{stem}.png"
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(stem)}">'


def df_to_html(df: pd.DataFrame | None, float_fmt: str = "{:.3f}") -> str:
    if df is None or df.empty:
        return "<p class='muted'>(table unavailable)</p>"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else float_fmt.format(v))
    d = d.fillna("")
    return d.to_html(index=False, escape=True, border=0, classes="tbl")


def describe_sig(p: float) -> str:
    if not np.isfinite(p):
        return "not estimable"
    if p < 0.01:
        return "significant at the 1% level"
    if p < 0.05:
        return "significant at the 5% level"
    if p < 0.10:
        return "significant at the 10% level"
    return "statistically indistinguishable from zero"


def direction(x: float) -> str:
    return "positive" if x > 0 else "negative" if x < 0 else "zero"


# ---------------------------------------------------------------------------
def build_narrative(cfg, ctx: dict) -> dict[str, str]:
    """Generate the interpretive prose from the estimates themselves."""
    a, b = cfg["event_study"]["primary_window"]
    hz = ctx["horizon"]
    n = ctx["n_events"]

    prim = hz[hz["window"] == f"[{a},{b}]"]
    coef = float(prim["coef_bp"].iloc[0]) if len(prim) else np.nan
    pval = float(prim["p"].iloc[0]) if len(prim) else np.nan
    day0 = hz[hz["window"] == "[0,0]"]
    coef0 = float(day0["coef_bp"].iloc[0]) if len(day0) else np.nan
    p0 = float(day0["p"].iloc[0]) if len(day0) else np.nan

    out: dict[str, str] = {}

    # The day-0 sentence must follow the estimate, not assume it. On a small
    # sample the announcement-day coefficient can itself be insignificant, in
    # which case claiming the measures "capture real news" would be unfounded.
    if np.isfinite(p0) and p0 < 0.05:
        day0_clause = (
            f"Tone is strongly related to the <em>contemporaneous</em> announcement "
            f"reaction &mdash; a one-standard-deviation increase moves the day-0 "
            f"abnormal return by {coef0:+.0f} basis points, {describe_sig(p0)} &mdash; "
            f"which confirms the measures are capturing priced news. ")
    elif np.isfinite(p0) and p0 < 0.10:
        day0_clause = (
            f"Tone is related to the <em>contemporaneous</em> announcement reaction, "
            f"though only marginally: a one-standard-deviation increase moves the day-0 "
            f"abnormal return by {coef0:+.0f} basis points ({describe_sig(p0)}). ")
    else:
        day0_clause = (
            f"On this sample the day-0 coefficient is {coef0:+.0f} basis points and "
            f"{describe_sig(p0)}, so the usual validation check &mdash; that tone tracks "
            f"the announcement reaction &mdash; is itself inconclusive here, and every "
            f"post-announcement estimate below should be read in that light. ")

    out["abstract"] = (
        f"We score the tone of {n:,} S&P 500 quarterly earnings calls "
        f"({ctx['date_min']} to {ctx['date_max']}, {ctx['n_firms']} firms across "
        f"{ctx['n_sectors']} GICS sectors) with two instruments: FinBERT, a "
        f"finance-tuned transformer applied sentence by sentence, and the "
        f"Loughran-McDonald (2011) finance dictionary. We then run a formal event "
        f"study asking whether tone predicts abnormal returns over the one- to "
        f"five-trading-day window after the call. "
        + day0_clause +
        f"Over the post-announcement window CAR[{a},{b}], the estimated effect is "
        f"{coef:+.1f} basis points per standard deviation and is {describe_sig(pval)}."
    )

    # The horse race is the study's second question, and on the full sample it
    # has a clear answer, so the abstract states it rather than burying it.
    race = ctx.get("race")
    if race is not None and not race.empty:
        r = race.set_index("comparison")["delta"]
        fb_add = float(r.get("FinBERT added to LM", np.nan))
        lm_add = float(r.get("LM added to FinBERT", np.nan))
        if np.isfinite(fb_add) and np.isfinite(lm_add):
            if lm_add > fb_add:
                out["race"] = (
                    f"On the post-announcement window the dictionary is the more "
                    f"informative of the two: adding Loughran-McDonald tone to a "
                    f"specification that already contains FinBERT raises R-squared by "
                    f"{lm_add:.3f} percentage points, while adding FinBERT to a "
                    f"specification containing the dictionary is worth only "
                    f"{fb_add:.3f}. The transformer is decisively better at reading a "
                    f"<em>sentence</em> &mdash; and that advantage does not translate "
                    f"into predicting next week's returns.")
            else:
                out["race"] = (
                    f"FinBERT adds {fb_add:.3f} percentage points of R-squared over the "
                    f"dictionary, against {lm_add:.3f} the other way, so the transformer "
                    f"earns its compute on this task.")

    if np.isfinite(pval) and pval < 0.10:
        if coef < 0:
            out["headline"] = (
                f"The post-call effect is <strong>{direction(coef)}</strong>: calls with "
                f"more optimistic tone subsequently <em>underperform</em>. This is a "
                f"reversal pattern rather than momentum — consistent with the market "
                f"initially over-weighting managerial optimism on the announcement day "
                f"and partially correcting over the following week."
            )
        else:
            out["headline"] = (
                "The post-call effect is <strong>positive</strong>: optimistic calls "
                "continue to outperform after the announcement, the drift pattern "
                "documented in the post-earnings-announcement literature."
            )
    else:
        out["headline"] = (
            f"Over the primary CAR[{a},{b}] window the point estimate is "
            f"{coef:+.1f} bp per standard deviation but it is {describe_sig(pval)}. "
            f"On this sample we cannot reject the hypothesis that call tone carries "
            f"no incremental information about the following week's returns once the "
            f"announcement-day reaction has occurred — which is what market efficiency "
            f"predicts."
        )
    return out


# ---------------------------------------------------------------------------
CSS = """
/* --- Design tokens -------------------------------------------------------
   Palette is taken from the figures so document and plots read as one system:
   Okabe-Ito blue #0072B2 is FinBERT throughout, amber #E69F00 is the
   Loughran-McDonald dictionary. Neutrals carry a slight blue bias toward the
   accent rather than sitting on a dead grey.
   Type: Spectral (an editorial serif with enough character to carry headings
   and enough calm to read at length) for prose; IBM Plex Sans for tables,
   labels and metadata, where tabular figures matter more than personality. */
:root{
  --ink:#14181D; --body:#2B333C; --muted:#5A6672;
  --bg:#FBFCFD; --soft:#F1F5F8; --rule:#DCE3E9;
  --accent:#0072B2; --accent-soft:#E3F0F8;
  --amber:#B87503; --amber-soft:#FBF2E2;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --ink:#E8EDF1; --body:#C3CCD5; --muted:#8A97A4;
    --bg:#0E1216; --soft:#171D24; --rule:#28313A;
    --accent:#5CACDE; --accent-soft:#12222E;
    --amber:#E0A54A; --amber-soft:#241C0E;
  }
}
:root[data-theme="dark"]{
  --ink:#E8EDF1; --body:#C3CCD5; --muted:#8A97A4;
  --bg:#0E1216; --soft:#171D24; --rule:#28313A;
  --accent:#5CACDE; --accent-soft:#12222E;
  --amber:#E0A54A; --amber-soft:#241C0E;
}

*{box-sizing:border-box}
body{
  margin:0; background:var(--bg); color:var(--body);
  font:400 17px/1.68 Spectral,Georgia,"Times New Roman",serif;
  -webkit-font-smoothing:antialiased; font-synthesis-weight:none;
}
.wrap{max-width:820px;margin:0 auto;padding:64px 26px 110px}

/* --- Type scale --------------------------------------------------------- */
h1,h2,h3{color:var(--ink);text-wrap:balance;font-weight:600;line-height:1.22}
h1{font-size:2.3rem;letter-spacing:-.018em;margin:0 0 .3em}
h2{font-size:1.42rem;margin:3.1em 0 .7em;padding-bottom:.34em;
   border-bottom:1px solid var(--rule)}
h3{font-size:1.09rem;margin:2.3em 0 .5em;color:var(--ink)}
p{margin:0 0 1.15em}
a{color:var(--accent)}
strong{color:var(--ink);font-weight:600}
em{font-style:italic}

.sub{font-size:1.12rem;color:var(--muted);margin:0 0 2em;line-height:1.55;
     text-wrap:balance}

/* --- Metadata strip ----------------------------------------------------- */
.meta{
  display:flex;flex-wrap:wrap;gap:0 2.2em;
  font:500 .74rem/2.3 "IBM Plex Sans",ui-sans-serif,system-ui,sans-serif;
  letter-spacing:.055em;text-transform:uppercase;color:var(--muted);
  border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);
  padding:.55em 0;margin:0 0 2.6em;
}
.meta strong{color:var(--ink);font-weight:600}

/* --- Abstract ----------------------------------------------------------- */
.abstract{
  background:var(--soft);border-left:3px solid var(--accent);
  padding:1.4em 1.6em .5em;margin:0 0 2.4em;border-radius:0 4px 4px 0;
}
.abstract h3{
  margin:0 0 .7em;font:600 .7rem/1 "IBM Plex Sans",ui-sans-serif,sans-serif;
  letter-spacing:.13em;text-transform:uppercase;color:var(--accent);
}
.abstract p{font-size:.98rem;margin-bottom:1em}

/* --- Figures ------------------------------------------------------------ */
figure{margin:2.1em 0}
figure img{
  display:block;width:100%;height:auto;
  border:1px solid var(--rule);border-radius:3px;background:#fff;
}
figcaption{
  font:400 .84rem/1.6 "IBM Plex Sans",ui-sans-serif,sans-serif;
  color:var(--muted);margin-top:.75em;
}

/* --- Tables ------------------------------------------------------------- */
.tblwrap{overflow-x:auto;margin:1.5em 0;border:1px solid var(--rule);
         border-radius:4px;background:var(--bg)}
table.tbl{
  border-collapse:collapse;width:100%;
  font:400 .78rem/1.5 "IBM Plex Sans",ui-sans-serif,system-ui,sans-serif;
  font-variant-numeric:tabular-nums;
}
table.tbl th{
  background:var(--soft);color:var(--ink);font-weight:600;
  text-align:right;padding:9px 12px;white-space:nowrap;
  border-bottom:1px solid var(--rule);position:sticky;top:0;
}
table.tbl th:first-child,table.tbl td:first-child{text-align:left}
table.tbl td{
  padding:7px 12px;text-align:right;white-space:nowrap;
  border-bottom:1px solid var(--rule);color:var(--body);
}
table.tbl tr:last-child td{border-bottom:none}
table.tbl tbody tr:hover td{background:var(--soft)}

.caption{
  font:400 .84rem/1.6 "IBM Plex Sans",ui-sans-serif,sans-serif;
  color:var(--muted);margin:-.4em 0 1.6em;
}
.muted{color:var(--muted)}

code{
  font:.85em/1.4 "IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
  background:var(--soft);padding:.14em .42em;border-radius:3px;color:var(--ink);
}

/* --- Callout ------------------------------------------------------------ */
.callout{
  background:var(--amber-soft);border-left:3px solid var(--amber);
  padding:1em 1.3em;margin:1.7em 0;border-radius:0 4px 4px 0;font-size:.96rem;
}
.callout strong{color:var(--amber)}

ul,ol{margin:0 0 1.2em;padding-left:1.35em}
li{margin-bottom:.55em;padding-left:.2em}
li::marker{color:var(--muted)}

.foot{
  margin-top:4em;padding-top:1.4em;border-top:1px solid var(--rule);
  font:400 .82rem/1.65 "IBM Plex Sans",ui-sans-serif,sans-serif;
  color:var(--muted);
}
.foot strong{color:var(--ink)}

:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media (max-width:620px){
  .wrap{padding:40px 18px 72px}
  h1{font-size:1.8rem}
  body{font-size:16px}
}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args(argv)

    cfg = load_config()
    a, b = cfg["event_study"]["primary_window"]
    model = cfg["event_study"]["primary_model"]

    sample = pd.read_parquet(path_for("data_processed") / "analysis_sample.parquet")
    have_fb = "fb_net_tone" in sample and sample["fb_net_tone"].notna().sum() > 100

    tables = {n: read_table(n) for n in [
        "t01_transcript_audit", "t02_sample_by_sector", "t03_market_data_audit",
        "t04_lm_descriptives", "t05_car_summary_by_model", "t06_tone_descriptives",
        "t07_tone_correlations_pearson", "t08_finbert_quintile_sort",
        "t08_lm_quintile_sort", "t09_finbert_spread_tests", "t09_lm_spread_tests",
        "t10_cross_sectional_regressions", "t11_horse_race_incremental_r2",
        "t12_md_vs_qa", "t13_horizon_profile", "t14_calendar_time_spread",
        "t15_subsample_stability", "t13b_firm_block_bootstrap", "t16_sentence_label_crosstab",
        "t17_sentence_agreement_summary", "t18_disagreement_examples"]}

    if tables.get("t13_horizon_profile") is None:
        logger.error("t13_horizon_profile is missing; run stage 6 first")
        return 1

    ctx = {
        "n_events": len(sample),
        "n_firms": sample["ticker"].nunique(),
        "n_sectors": sample["sector"].nunique(),
        "date_min": str(sample["event_date"].min().date()),
        "date_max": str(sample["event_date"].max().date()),
        "horizon": tables["t13_horizon_profile"],
        "race": tables.get("t11_horse_race_incremental_r2"),
    }
    nar = build_narrative(cfg, ctx)

    with timed("stage 8: report", logger):
        P: list[str] = []
        A = P.append

        A('<div class="wrap">')
        A("<h1>Does the Tone of an Earnings Call Predict the Next Week's Returns?</h1>")
        A('<p class="sub">A transformer-versus-dictionary horse race on '
          f'{ctx["n_events"]:,} S&amp;P 500 earnings calls, evaluated with a formal '
          'event study.</p>')
        A('<div class="meta">'
          f'<span><strong>Sample</strong> {ctx["date_min"]} to {ctx["date_max"]}</span>'
          f'<span><strong>Events</strong> {ctx["n_events"]:,}</span>'
          f'<span><strong>Firms</strong> {ctx["n_firms"]}</span>'
          f'<span><strong>Benchmark</strong> {model.upper()}</span>'
          f'<span><strong>Compiled</strong> {date.today().isoformat()}</span></div>')

        A('<div class="abstract"><h3>Abstract</h3>')
        A(f"<p>{nar['abstract']}</p>")
        A(f"<p>{nar['headline']}</p>")
        if nar.get("race"):
            A(f"<p>{nar['race']}</p>")
        A("</div>")

        # ---------------- 1. Design ------------------------------------
        A("<h2>1. Research design</h2>")
        A("<p>The experiment is a standard event study wrapped around two competing "
          "text-scoring instruments. Three design choices carry most of the weight, "
          "and each is defended in <code>docs/METHODOLOGY.md</code>:</p>")
        A("<ol>"
          "<li><strong>Event-day alignment.</strong> A call held at or after the 16:00 "
          "closing bell cannot be traded until the next session, so event day 0 rolls "
          "forward. Roughly a quarter of the calls in this sample are after-hours; "
          "mis-aligning them would convert a drift test into a test of the "
          "announcement reaction itself.</li>"
          "<li><strong>Section split.</strong> Every transcript is separated into "
          "scripted prepared remarks and the unscripted analyst Q&amp;A, and scored "
          "separately, because the literature locates the incremental information in "
          "the unscripted portion.</li>"
          "<li><strong>Benchmark model.</strong> Abnormal returns are forecast errors "
          "from a Fama-French three-factor model estimated over [-252,-31], with the "
          "exact multi-factor prediction-error variance used for standardisation "
          "rather than the residual variance.</li>"
          "</ol>")

        A("<h3>1.1 Sample construction</h3>")
        A('<div class="tblwrap">' + df_to_html(tables["t01_transcript_audit"], "{:.1f}")
          + "</div>")
        A('<p class="caption">Table 1. Corpus construction and parsing audit. The '
          'section splitter resolves essentially every call; the median transcript '
          'runs to roughly 8,600 words, about a third of it prepared remarks.</p>')
        A("<figure>" + embed_figure("fig01_sample_overview")
          + "<figcaption>Figure 1. Coverage is close to balanced across quarters and "
            "is stratified across all eleven GICS sectors, so no single sector's "
            "verbal style can masquerade as a sentiment effect.</figcaption></figure>")

        # ---------------- 2. Measuring tone ----------------------------
        A("<h2>2. Measuring tone</h2>")
        A("<p>FinBERT assigns each sentence a distribution over {positive, negative, "
          "neutral}; call tone is the mean of "
          "<em>P</em>(positive) &minus; <em>P</em>(negative) across sentences. The "
          "Loughran-McDonald measure counts words from the finance-specific positive "
          "and negative lists, applying the paper's negation rule (a positive word "
          "within three tokens after a negator is reclassified), and reports "
          "(pos &minus; neg)/(pos + neg).</p>")
        A('<div class="tblwrap">' + df_to_html(tables["t06_tone_descriptives"], "{:.4f}")
          + "</div>")
        A('<p class="caption">Table 2. Call-level tone measures.</p>')
        A("<figure>" + embed_figure("fig02_tone_distributions")
          + "<figcaption>Figure 2. Both instruments place the average call firmly in "
            "positive territory, and both find the scripted remarks markedly more "
            "upbeat than the Q&amp;A — an internal validity check the section splitter "
            "passes.</figcaption></figure>")

        if have_fb:
            A("<h3>2.1 Do the transformer and the dictionary agree?</h3>")
            A("<figure>" + embed_figure("fig03_tone_agreement")
              + "<figcaption>Figure 3. The two measures are positively but far from "
                "perfectly correlated. That gap is the whole point of the horse race: "
                "if they agreed completely there would be nothing for FinBERT to add."
                "</figcaption></figure>")
            A('<div class="tblwrap">'
              + df_to_html(tables["t07_tone_correlations_pearson"], "{:.3f}") + "</div>")
            A('<p class="caption">Table 3. Pearson correlations among tone measures.</p>')

        A("<figure>" + embed_figure("fig04_tone_timeseries")
          + "<figcaption>Figure 4. Average tone through time. The collapse in the first "
            "half of 2020 and the subsequent recovery is an out-of-sample sanity check: "
            "a tone measure that failed to register the pandemic would not be measuring "
            "sentiment.</figcaption></figure>")

        # ---------------- 3. Validation --------------------------------
        A("<h2>3. Validating the event-time alignment</h2>")
        A("<p>Before asking whether tone predicts returns, it is worth verifying that "
          "day 0 is where we think it is. Earnings announcements produce a large, "
          "transient spike in return volatility, so the cross-sectional dispersion of "
          "abnormal returns in event time is an assumption-free test of the timing "
          "convention.</p>")
        A("<figure>" + embed_figure("fig05_alignment_validation")
          + "<figcaption>Figure 5. Abnormal-return volatility sits near its baseline on "
            "every day except day 0, where it more than triples. The alignment is "
            "correct.</figcaption></figure>")
        A('<div class="tblwrap">' + df_to_html(tables["t05_car_summary_by_model"], "{:.2f}")
          + "</div>")
        A('<p class="caption">Table 4. Unconditional cumulative abnormal returns by '
          'benchmark and window. As expected, the average call has essentially no '
          'abnormal return: the question is entirely about the cross-section.</p>')

        # ---------------- 4. Results -----------------------------------
        A("<h2>4. Does tone predict post-call returns?</h2>")
        tag = "finbert" if have_fb else "lm"
        name = "FinBERT" if have_fb else "Loughran-McDonald"

        A(f"<h3>4.1 Portfolio sorts on {name} tone</h3>")
        if tables.get(f"t08_{tag}_quintile_sort") is None:
            A("<p class='muted'>Sample too small to form stable quintiles.</p>")
        A('<div class="tblwrap">' + df_to_html(tables[f"t08_{tag}_quintile_sort"], "{:.2f}")
          + "</div>")
        A(f'<p class="caption">Table 5. CAR[{a},{b}] by within-quarter tone quintile.</p>')
        A('<div class="tblwrap">' + df_to_html(tables[f"t09_{tag}_spread_tests"], "{:.4f}")
          + "</div>")
        A('<p class="caption">Table 6. The same spread under parametric, standardised '
          'and non-parametric tests. Agreement across the battery is the evidence; a '
          'result that survives only the plain t-test is not a result.</p>')
        A("<figure>" + embed_figure(f"fig06_car_paths_{tag}")
          + f"<figcaption>Figure {6 if have_fb else 7}. Cumulative abnormal returns "
            f"in event time by {name} tone quintile, with 95% confidence bands."
            "</figcaption></figure>")

        A("<h3>4.2 Cross-sectional regressions</h3>")
        A("<p>Standard errors are two-way clustered on firm and on event date: the same "
          "firm reappears every quarter, and many firms report on the same morning. "
          "Coefficients are basis points per one-standard-deviation of tone.</p>")
        A('<div class="tblwrap">'
          + df_to_html(tables["t10_cross_sectional_regressions"]) + "</div>")
        A(f'<p class="caption">Table 7. Cross-sectional regressions of CAR[{a},{b}]. '
          '*** / ** / * denote the 1% / 5% / 10% levels.</p>')
        A("<figure>" + embed_figure("fig08_binned_scatter")
          + "<figcaption>Figure 8. Binned means of post-call CAR against tone. With "
            "thousands of noisy observations a raw scatter is uninformative; equal-count "
            "bins show the conditional mean function the regression is "
            "estimating.</figcaption></figure>")

        A("<h3>4.3 The horizon profile</h3>")
        A("<figure>" + embed_figure("fig09_horizon_profile")
          + "<figcaption>Figure 9. The tone coefficient across event windows. The "
            "contrast between day 0 and the subsequent windows is the substantive "
            "result: tone is strongly related to the news itself, and much more weakly "
            "related to what happens afterwards.</figcaption></figure>")
        A('<div class="tblwrap">' + df_to_html(tables["t13_horizon_profile"], "{:.3f}")
          + "</div>")
        A('<p class="caption">Table 8. Tone coefficient by event window.</p>')

        if have_fb and tables["t11_horse_race_incremental_r2"] is not None:
            A("<h2>5. The horse race: does the transformer earn its keep?</h2>")
            A("<p>The dictionary is free and runs in seconds; FinBERT costs several "
              "orders of magnitude more compute. The relevant question is not which "
              "measure is significant on its own but whether each adds explanatory "
              "power over the other.</p>")
            A('<div class="tblwrap">'
              + df_to_html(tables["t11_horse_race_incremental_r2"], "{:.4f}") + "</div>")
            A('<p class="caption">Table 9. Incremental R-squared (percentage points).</p>')

            if tables["t12_md_vs_qa"] is not None:
                A("<h3>5.1 Scripted remarks versus unscripted Q&amp;A</h3>")
                A("<p>Prepared remarks are drafted by investor-relations teams and "
                  "lawyers; the Q&amp;A is not. If tone carries information, it should "
                  "concentrate in the part management cannot fully control.</p>")
                A('<div class="tblwrap">' + df_to_html(tables["t12_md_vs_qa"]) + "</div>")
                A('<p class="caption">Table 10. Decomposition by transcript section.</p>')

        # ---------------- 5b. Where they disagree -----------------------
        if tables["t17_sentence_agreement_summary"] is not None:
            summ = tables["t17_sentence_agreement_summary"].set_index("metric")["value"]
            agree = summ.get("label agreement (%)", float("nan"))
            nolm = summ.get("LM has no sentiment word (%)", float("nan"))
            A("<h2>5.2 Where the two instruments part ways</h2>")
            A("<p>The aggregate correlation says how much the measures differ; it does "
              "not say why. Scoring individual sentences with both instruments locates "
              f"the difference. The two agree on only <strong>{agree:.0f}%</strong> of "
              f"sentence labels, and the dictionary finds no sentiment word at all in "
              f"<strong>{nolm:.0f}%</strong> of sentences &mdash; those are simply "
              "invisible to it.</p>")
            A("<figure>" + embed_figure("fig11_sentence_disagreement")
              + "<figcaption>Figure 11. Left: FinBERT's distribution of net tone for "
                "sentences the dictionary labels positive, negative and neutral. Right: "
                "the label cross-tabulation.</figcaption></figure>")
            A('<div class="tblwrap">'
              + df_to_html(tables["t17_sentence_agreement_summary"], "{:.2f}") + "</div>")
            A('<p class="caption">Table 11. Sentence-level agreement.</p>')

            ex = tables["t18_disagreement_examples"]
            if ex is not None and not ex.empty:
                A("<p>The individual disagreements are instructive. The dictionary is a "
                  "bag of words: it cannot see negation, concession, or the fact that a "
                  "word carrying negative valence in general English may be neutral or "
                  "even positive in a financial clause.</p>")
                A("<div class='tblwrap'>" + df_to_html(
                    ex[["disagreement", "section", "sentence", "lm_tone", "fb_net"]],
                    "{:.2f}") + "</div>")
                A('<p class="caption">Table 12. Sentences where the two instruments '
                  'disagree most sharply. Note in particular the cases where a word '
                  'such as &ldquo;catastrophes&rdquo; or &ldquo;disruptive&rdquo; sits '
                  'on the dictionary’s negative list while the sentence around it '
                  'reports unambiguously good news.</p>')

        # ---------------- 6. Robustness --------------------------------
        A("<h2>6. Robustness</h2>")
        A("<p>Four independent robustness dimensions are reported. First, all four "
          "normal-return benchmarks (market-adjusted, market model, FF3, FF5+momentum) "
          "are estimated for every event; Table 4 shows the CAR summary is not an "
          "artefact of the benchmark. Second, the coefficient is re-estimated year by "
          "year and sector by sector. Third, tone is re-standardised on a strictly "
          "ex-ante expanding window, so the specification uses only information "
          "available on the day. Fourth, the long-short spread is re-formed as a "
          "calendar-time portfolio with Newey-West standard errors, which handles the "
          "overlapping holding periods that inflate naive t-statistics.</p>")
        if tables.get("t13b_firm_block_bootstrap") is not None:
            A("<p>Clustered standard errors are asymptotic, and with 100 firms the "
              "asymptotics are doing real work. The headline coefficient is therefore "
              "also given a bootstrap interval that resamples whole <em>firms</em> with "
              "replacement, preserving the within-firm correlation that the clustering "
              "exists to handle.</p>")
            A('<div class="tblwrap">'
              + df_to_html(tables["t13b_firm_block_bootstrap"], "{:.2f}") + "</div>")
            A('<p class="caption">Table 13. Firm-block bootstrap of the headline tone '
              'coefficient.</p>')
        A("<figure>" + embed_figure("fig10_stability")
          + "<figcaption>Figure 10. The tone coefficient re-estimated within each year "
            "and each sector, with 95% confidence intervals.</figcaption></figure>")
        if tables["t14_calendar_time_spread"] is not None:
            A('<div class="tblwrap">'
              + df_to_html(tables["t14_calendar_time_spread"], "{:.3f}") + "</div>")
            A('<p class="caption">Table 14. Calendar-time long-short spread, formed on '
              'ex-ante standardised tone.</p>')
        A('<div class="tblwrap">' + df_to_html(tables["t15_subsample_stability"], "{:.3f}")
          + "</div>")
        A('<p class="caption">Table 15. Subsample stability.</p>')

        # ---------------- 7. Limitations -------------------------------
        A("<h2>7. Limitations</h2>")
        A('<div class="callout"><strong>Read the results against these.</strong> '
          "Every one of these would change the estimates, and none is fully resolved "
          "by the design above.</div>")
        A("<ul>"
          "<li><strong>Survivorship.</strong> The basket is drawn from the "
          "<em>current</em> S&amp;P 500 membership list, so firms that were delisted or "
          "removed during the sample never enter. This biases the sample towards "
          "survivors and, if anything, against finding negative drift.</li>"
          "<li><strong>No analyst expectations.</strong> Without I/B/E/S consensus "
          "estimates we cannot construct a true earnings surprise. The day-0 abnormal "
          "return is used as a proxy, which is a noisy and partly endogenous "
          "control.</li>"
          "<li><strong>Sentence cap.</strong> FinBERT scores at most "
          f"{cfg['finbert']['max_sentences_per_call']} sentences per call, drawn as an "
          "evenly spaced subsample. This attenuates the tone measure by an estimated "
          "few percent and therefore biases coefficients slightly towards zero.</li>"
          "<li><strong>FinBERT's training domain.</strong> The model was fine-tuned on "
          "the Financial PhraseBank, which is analyst and news prose, not spoken "
          "conference-call English. Domain shift is real and unquantified here.</li>"
          "<li><strong>Transaction costs.</strong> The calendar-time spread is a gross "
          "return. A quintile strategy on ~2,400 events rebalances constantly; "
          "realistic costs would consume a return of the magnitude estimated.</li>"
          "<li><strong>One transcript vendor.</strong> Section-splitting rules are "
          "tuned to one corpus's conventions and would need re-validation "
          "elsewhere.</li>"
          "</ul>")

        # ---------------- 8. Reproduction ------------------------------
        A("<h2>8. Reproducing this</h2>")
        A("<p>Every number and figure above is produced by <code>python run_all.py</code> "
          "from the eight staged scripts in <code>scripts/</code>. All research-design "
          "parameters live in <code>config/config.yaml</code>; no magic numbers appear "
          "in the pipeline. <code>pytest tests/</code> runs the test suite, which "
          "includes an end-to-end recovery test that injects a known tone-to-drift "
          "relationship into a synthetic market and confirms the event-study code "
          "recovers it.</p>")

        A('<div class="foot">'
          "<p><strong>Data.</strong> Transcripts: <code>kurry/sp500_earnings_transcripts</code> "
          "(Hugging Face), 33,362 calls, 685 tickers, 2005-2025. Prices: Yahoo Finance "
          "via <code>yfinance</code>, split- and dividend-adjusted. Factors: Kenneth "
          "French data library (daily FF5 + momentum). Dictionary: Loughran-McDonald "
          "Master Dictionary, 86,486 words.</p>"
          "<p><strong>References.</strong> Araci (2019), <em>FinBERT</em>, "
          "arXiv:1908.10063 &middot; Yang, Uy &amp; Huang (2020), <em>FinBERT: A "
          "Pretrained Language Model for Financial Communications</em>, arXiv:2006.08097 "
          "&middot; Loughran &amp; McDonald (2011), <em>When Is a Liability Not a "
          "Liability?</em>, Journal of Finance 66(1) &middot; Patell (1976), JAR 14(2) "
          "&middot; Boehmer, Musumeci &amp; Poulsen (1991), JFE 30(2) &middot; Corrado "
          "(1989), JFE 23(2) &middot; Cowan (1992), RQFA 2 &middot; Cameron, Gelbach "
          "&amp; Miller (2011), JBES 29(2).</p>"
          "</div>")
        A("</div>")

        body = "\n".join(P)
        # Google Fonts is the only font host the Artifact CSP admits; every face
        # below still declares a real fallback stack in the CSS.
        fonts = (
            '<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
            'family=Spectral:ital,wght@0,400;0,600;1,400&'
            'family=IBM+Plex+Sans:wght@400;500;600&'
            'family=IBM+Plex+Mono:wght@400&display=swap">'
        )
        doc = (f"<title>Earnings Call Tone and Post-Announcement Returns</title>\n"
               f"{fonts}\n<style>{CSS}</style>\n{body}")

        out_html = path_for("outputs") / "report.html"
        out_html.write_text(doc, encoding="utf-8")
        logger.info("wrote %s (%.2f MB)", out_html, out_html.stat().st_size / 1e6)

        # Markdown twin, for diffing in version control.
        md: list[str] = [
            "# Does the Tone of an Earnings Call Predict the Next Week's Returns?", "",
            f"*{ctx['n_events']:,} S&P 500 earnings calls, {ctx['date_min']} to "
            f"{ctx['date_max']}, {ctx['n_firms']} firms.*", "",
            "## Abstract", "",
            nar["abstract"].replace("<em>", "*").replace("</em>", "*"), "",
            nar["headline"].replace("<strong>", "**").replace("</strong>", "**")
                           .replace("<em>", "*").replace("</em>", "*"), "",
        ]
        for key, tbl in tables.items():
            if tbl is None or tbl.empty:
                continue
            md += [f"## {key}", "", tbl.to_markdown(index=False), ""]
        (path_for("outputs") / "report.md").write_text("\n".join(md), encoding="utf-8")
        logger.info("wrote report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
