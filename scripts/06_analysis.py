"""Stage 6 -- the results: sorts, tests, regressions, and the FinBERT/LM horse race.

Produces every table in the paper. The logic is organised around one question
asked four ways, because a single specification is never persuasive:

1. **Portfolio sorts.** Do quintiles formed on call tone separate post-event
   CARs monotonically, and is the top-minus-bottom spread significant under
   parametric *and* non-parametric tests?
2. **Cross-sectional regressions.** Does tone survive controls for the
   announcement-day reaction, size, momentum, volatility and abnormal volume,
   with two-way clustered standard errors?
3. **The horse race.** Does FinBERT add explanatory power over the
   Loughran-McDonald dictionary, and does the dictionary add anything over
   FinBERT?
4. **Calendar-time portfolios.** Would the signal have produced a tradable
   return series, with Newey-West standard errors on overlapping holdings?

Run:  python scripts/06_analysis.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.stats_tests import (bmp_test, corrado_rank_test, generalized_sign_test,  # noqa: E402
                              newey_west_mean, patell_z, t_test, two_way_cluster_ols)
from ecsa.utils import (cross_sectional_rank, get_logger, save_table,  # noqa: E402
                        stars, timed, zscore)

logger = get_logger("ecsa.analysis")

# The tone measures that carry the argument. Everything else is robustness.
TONE_MEASURES = {
    "fb_net_tone": "FinBERT net tone",
    "fb_polarity": "FinBERT polarity",
    "fb_md_net_tone": "FinBERT tone (prepared remarks)",
    "fb_qa_net_tone": "FinBERT tone (Q&A)",
    "lm_tone": "LM tone",
    "lm_net": "LM net proportion",
    "lm_md_tone": "LM tone (prepared remarks)",
    "lm_qa_tone": "LM tone (Q&A)",
}
PRIMARY_FB = "fb_net_tone"
PRIMARY_LM = "lm_tone"

CONTROLS = ["car_0_0", "size_proxy", "mom_short", "mom_long", "ivol_pre", "abn_volume"]
CONTROL_LABELS = {
    "car_0_0": "CAR[0,0] (announcement reaction)",
    "size_proxy": "Size (log dollar volume)",
    "mom_short": "Momentum [-60,-2]",
    "mom_long": "Momentum [-252,-61]",
    "ivol_pre": "Idiosyncratic volatility",
    "abn_volume": "Abnormal volume",
}


def win(a: int, b: int, model: str, prefix: str = "car") -> str:
    return f"{prefix}_{a}_{b}__{model}".replace("-", "m")


# ---------------------------------------------------------------------------
def prepare(df: pd.DataFrame, model: str, cfg) -> pd.DataFrame:
    """Standardise tone measures and attach the primary CAR columns."""
    a, b = cfg["event_study"]["primary_window"]
    out = df.copy()

    out["car"] = out[win(a, b, model)]
    out["scar"] = out[win(a, b, model, "scar")]
    out["car_0_0"] = out[win(0, 0, model)]
    out["n_est"] = out[f"n_est__{model}"]
    out["frac_pos_est"] = out[f"frac_pos_est__{model}"]

    # Standardise each tone measure *within calendar quarter*. Tone drifts with
    # the business cycle (everyone is gloomy in 2020Q2), and that common
    # component is not a cross-sectional signal an investor could trade. Ranking
    # within quarter isolates the relative optimism of one firm versus its peers
    # reporting at the same time.
    for m in TONE_MEASURES:
        if m not in out:
            continue
        out[f"{m}_z"] = zscore(out[m])
        out[f"{m}_qz"] = out.groupby("year_quarter")[m].transform(
            lambda s: (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 0 else s * 0)
        out[f"{m}_rank"] = cross_sectional_rank(out[m], out["year_quarter"])

        # Strictly ex-ante standardisation. The within-quarter z-score above
        # uses the full quarter's cross-section, which is fine as a time fixed
        # effect in a regression but is NOT information an investor had on the
        # day. For any claim about tradability we instead standardise each
        # observation against the distribution of all calls that had already
        # happened -- an expanding window, lagged by construction.
        o = out.sort_values("event_date")
        exp_mean = o[m].expanding(min_periods=50).mean().shift(1)
        exp_std = o[m].expanding(min_periods=50).std(ddof=1).shift(1)
        out[f"{m}_ex"] = ((o[m] - exp_mean) / exp_std).reindex(out.index)

        # Tone relative to the FIRM's own norm. Some managements are
        # chronically upbeat and some chronically flat, and that level
        # difference is a fixed firm attribute, not news. Demeaning within firm
        # asks the sharper question: does a call that is unusually positive
        # *for this company* predict returns?
        out[f"{m}_fz"] = out.groupby("ticker")[m].transform(
            lambda s: (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 0 else s * 0)
    return out


def quantile_sort(df: pd.DataFrame, tone: str, n_q: int,
                  resid_store: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort events into tone quantiles and test the top-minus-bottom spread."""
    d = df.dropna(subset=[tone, "car"]).copy()
    if len(d) < n_q * 10:
        # Too few events to form stable quantiles; the caller skips the table.
        return pd.DataFrame(), pd.DataFrame()
    # Quantiles are formed within quarter so the portfolios are implementable:
    # an investor at quarter t only knows the tone of contemporaneous calls.
    d["q"] = (d.groupby("year_quarter")[tone]
              .transform(lambda s: pd.qcut(s.rank(method="first"), n_q, labels=False) + 1
                         if s.notna().sum() >= n_q else np.nan))
    d = d.dropna(subset=["q"])
    if d.empty or d["q"].nunique() < n_q:
        return pd.DataFrame(), pd.DataFrame()
    d["q"] = d["q"].astype(int)

    rows = []
    for q, g in d.groupby("q"):
        r = t_test(g["car"].to_numpy())
        rows.append({"quantile": int(q), "n": r["n"], "mean_car_bp": 1e4 * r["mean"],
                     "t": r["stat"], "p": r["p"],
                     "median_bp": 1e4 * g["car"].median(),
                     f"mean_{tone}": g[tone].mean()})
    table = pd.DataFrame(rows).sort_values("quantile")

    hi = d[d["q"] == n_q]["car"].to_numpy()
    lo = d[d["q"] == 1]["car"].to_numpy()
    spread = hi.mean() - lo.mean()
    se = np.sqrt(hi.var(ddof=1) / len(hi) + lo.var(ddof=1) / len(lo))
    from scipy import stats as _st
    tstat = spread / se if se > 0 else np.nan
    dof = min(len(hi), len(lo)) - 1

    tests = [{"test": "Top-minus-bottom (Welch t)", "estimate_bp": 1e4 * spread,
              "stat": tstat, "p": 2 * _st.t.sf(abs(tstat), df=dof), "n": len(hi) + len(lo)}]

    # The same spread, subjected to the standardised and non-parametric tests.
    hi_d = d[d["q"] == n_q]
    lo_d = d[d["q"] == 1]
    for name, sub in (("top quintile", hi_d), ("bottom quintile", lo_d)):
        r = bmp_test(sub["scar"].to_numpy())
        tests.append({"test": f"BMP, {name}", "estimate_bp": 1e4 * sub["car"].mean(),
                      "stat": r["stat"], "p": r["p"], "n": r["n"]})
        r = patell_z(sub["scar"].to_numpy(), sub["n_est"].to_numpy())
        tests.append({"test": f"Patell Z, {name}", "estimate_bp": 1e4 * sub["car"].mean(),
                      "stat": r["stat"], "p": r["p"], "n": r["n"]})
        r = generalized_sign_test(sub["car"].to_numpy(), sub["frac_pos_est"].to_numpy())
        tests.append({"test": f"Generalised sign, {name}",
                      "estimate_bp": 1e4 * sub["car"].mean(),
                      "stat": r["stat"], "p": r["p"], "n": r["n"]})

    if resid_store:
        for name, sub in (("top quintile", hi_d), ("bottom quintile", lo_d)):
            ev = {cid: arr for cid, arr in resid_store.get("event", {}).items()
                  if cid in set(sub["call_id"])}
            es = {cid: arr for cid, arr in resid_store.get("estimation", {}).items()
                  if cid in ev}
            if ev:
                r = corrado_rank_test(ev, es)
                tests.append({"test": f"Corrado rank, {name}",
                              "estimate_bp": 1e4 * sub["car"].mean(),
                              "stat": r["stat"], "p": r["p"], "n": r["n"]})

    return table, pd.DataFrame(tests)


def regression_table(df: pd.DataFrame, specs: list[tuple[str, list[str]]],
                     dep: str = "car") -> pd.DataFrame:
    """Estimate a list of specifications and format them as one table.

    Every column is OLS on the same dependent variable with standard errors
    two-way clustered on firm and event date.
    """
    all_vars: list[str] = []
    for _, xs in specs:
        for v in xs:
            if v not in all_vars:
                all_vars.append(v)

    results = []
    for label, xs in specs:
        cols = [dep] + xs + ["ticker", "event_date"]
        d = df[cols].dropna()
        if len(d) < 50:
            logger.warning("spec %s has only %d obs; skipped", label, len(d))
            continue
        X = np.column_stack([np.ones(len(d))] + [d[v].to_numpy() for v in xs])
        r = two_way_cluster_ols(d[dep].to_numpy(), X, d["ticker"].to_numpy(),
                                d["event_date"].to_numpy())
        results.append((label, xs, r, len(d)))

    rows = []
    for v in all_vars:
        stem = v
        for suffix in ("_qz", "_ex", "_rank", "_z"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        label = CONTROL_LABELS.get(v) or TONE_MEASURES.get(stem, v)
        if v.endswith("_ex"):
            label += " (ex-ante)"
        row = {"variable": label}
        for label, xs, r, n in results:
            if v in xs:
                i = xs.index(v) + 1
                row[label] = f"{1e4*r['beta'][i]:.1f}{stars(r['p'][i])}"
                row[f"{label} (se)"] = f"({1e4*r['se'][i]:.1f})"
            else:
                row[label] = ""
                row[f"{label} (se)"] = ""
        rows.append(row)

    for key, fmt in (("N", "{:d}"), ("adj. R2 (%)", "{:.2f}"), ("Firm clusters", "{:d}"),
                     ("Date clusters", "{:d}")):
        row = {"variable": key}
        for label, xs, r, n in results:
            val = {"N": n, "adj. R2 (%)": 100 * r["adj_r2"],
                   "Firm clusters": r["n_clusters"][0],
                   "Date clusters": r["n_clusters"][1]}[key]
            row[label] = fmt.format(val)
            row[f"{label} (se)"] = ""
        rows.append(row)

    # Interleave coefficient and standard-error rows.
    out = pd.DataFrame(rows)
    ordered = ["variable"]
    for label, _, _, _ in results:
        ordered += [label, f"{label} (se)"]
    return out[ordered]


def incremental_r2(df: pd.DataFrame, dep: str, base: list[str],
                   added: list[str]) -> dict[str, float]:
    """R-squared gain from adding variables to a base specification."""
    cols = [dep] + base + added
    d = df[cols].dropna()
    if len(d) < 50:
        return {"n": len(d), "r2_base": np.nan, "r2_full": np.nan, "delta": np.nan}

    def _r2(xs: list[str]) -> float:
        X = np.column_stack([np.ones(len(d))] + [d[v].to_numpy() for v in xs]) \
            if xs else np.ones((len(d), 1))
        y = d[dep].to_numpy()
        beta = np.linalg.pinv(X.T @ X) @ X.T @ y
        res = y - X @ beta
        return 1 - (res @ res) / (((y - y.mean()) ** 2).sum())

    r2b, r2f = _r2(base), _r2(base + added)
    return {"n": len(d), "r2_base": 100 * r2b, "r2_full": 100 * r2f,
            "delta": 100 * (r2f - r2b)}


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="Normal-return model to analyse.")
    args = ap.parse_args(argv)

    cfg = load_config()
    model = args.model or cfg["event_study"]["primary_model"]
    n_q = int(cfg["portfolios"]["n_quantiles"])
    a, b = cfg["event_study"]["primary_window"]

    panel = pd.read_parquet(path_for("data_processed") / "event_panel.parquet")
    df = prepare(panel, model, cfg)

    # Availability threshold scales with the sample so that a smoke run (tens of
    # calls) exercises the same code path as the full study (thousands).
    min_obs = max(10, min(100, len(df) // 10))
    have_fb = PRIMARY_FB in df and df[PRIMARY_FB].notna().sum() >= min_obs
    tone_cols = [m for m in TONE_MEASURES if m in df and df[m].notna().sum() >= min_obs]
    if not tone_cols:
        logger.error("no tone measure has >= %d observations; nothing to analyse", min_obs)
        return 1
    logger.info("model=%s  events=%d  tone measures available: %s", model, len(df), tone_cols)

    # The estimation sample: events with a CAR and at least the LM measure.
    sample = df.dropna(subset=["car", PRIMARY_LM]).copy()
    if have_fb:
        sample = sample.dropna(subset=[PRIMARY_FB])
    logger.info("estimation sample: %d events, %d firms, %s to %s",
                len(sample), sample["ticker"].nunique(),
                sample["event_date"].min().date(), sample["event_date"].max().date())

    with timed("stage 6: analysis", logger):
        # --- T6: descriptive statistics of tone -------------------------
        desc = (sample[tone_cols].describe().T
                .reset_index().rename(columns={"index": "measure"}))
        desc["label"] = desc["measure"].map(TONE_MEASURES)
        desc = desc[["measure", "label", "count", "mean", "std", "min",
                     "25%", "50%", "75%", "max"]]
        save_table(desc, "t06_tone_descriptives", caption=
                   "Descriptive statistics for call-level tone measures")
        print("\n=== Tone descriptives ===")
        print(desc.round(4).to_string(index=False))

        # --- T7: correlations between the two families ------------------
        corr_p = sample[tone_cols].corr(method="pearson").round(3)
        corr_s = sample[tone_cols].corr(method="spearman").round(3)
        save_table(corr_p.reset_index().rename(columns={"index": "measure"}),
                   "t07_tone_correlations_pearson", index=False,
                   caption="Pearson correlations among tone measures")
        save_table(corr_s.reset_index().rename(columns={"index": "measure"}),
                   "t07b_tone_correlations_spearman", index=False,
                   caption="Spearman correlations among tone measures")
        print("\n=== Tone correlations (Pearson) ===")
        print(corr_p.to_string())

        # --- residual stores for the Corrado test -----------------------
        resid_store = None
        npz = path_for("data_interim") / "estimation_residuals.npz"
        paths_p = path_for("data_processed") / "ar_paths.parquet"
        if npz.exists() and paths_p.exists() and model == cfg["event_study"]["primary_model"]:
            z = np.load(npz)
            ar_paths = pd.read_parquet(paths_p)
            evt = ar_paths[(ar_paths["rel_day"] >= a) & (ar_paths["rel_day"] <= b)]
            ev_map = {cid: g.sort_values("rel_day")["ar"].to_numpy()
                      for cid, g in evt.groupby("call_id")}
            resid_store = {"estimation": {k: z[k] for k in z.files}, "event": ev_map}
            logger.info("Corrado inputs ready: %d events", len(ev_map))

        # --- T8/T9: quantile sorts --------------------------------------
        sort_targets = [(PRIMARY_FB, "finbert")] if have_fb else []
        sort_targets.append((PRIMARY_LM, "lm"))
        for tone, tag in sort_targets:
            tbl, tests = quantile_sort(sample, f"{tone}_qz", n_q, resid_store)
            if tbl.empty:
                logger.warning("sample too small for %d-way sort on %s; skipped",
                               n_q, tone)
                continue
            save_table(tbl, f"t08_{tag}_quintile_sort", caption=
                       f"CAR[{a},{b}] by within-quarter quintile of {TONE_MEASURES[tone]}")
            save_table(tests, f"t09_{tag}_spread_tests", caption=
                       f"Significance of the {TONE_MEASURES[tone]} quintile spread")
            print(f"\n=== Quintile sort: {TONE_MEASURES[tone]} ===")
            print(tbl.round(3).to_string(index=False))
            print(tests.round(4).to_string(index=False))

        # --- T10: cross-sectional regressions ---------------------------
        specs: list[tuple[str, list[str]]] = []
        if have_fb:
            specs.append(("(1) FinBERT", [f"{PRIMARY_FB}_qz"]))
        specs.append((f"({len(specs)+1}) LM", [f"{PRIMARY_LM}_qz"]))
        if have_fb:
            specs.append((f"({len(specs)+1}) Both", [f"{PRIMARY_FB}_qz", f"{PRIMARY_LM}_qz"]))
            specs.append((f"({len(specs)+1}) Both + controls",
                          [f"{PRIMARY_FB}_qz", f"{PRIMARY_LM}_qz"] + CONTROLS))
        else:
            specs.append((f"({len(specs)+1}) LM + controls", [f"{PRIMARY_LM}_qz"] + CONTROLS))
        # Ex-ante standardised tone: the specification an investor could
        # actually have run in real time.
        ex_vars = [f"{PRIMARY_FB}_ex"] if have_fb else []
        ex_vars.append(f"{PRIMARY_LM}_ex")
        specs.append((f"({len(specs)+1}) Ex-ante tone + controls", ex_vars + CONTROLS))
        fz_vars = [f"{PRIMARY_FB}_fz"] if have_fb else []
        fz_vars.append(f"{PRIMARY_LM}_fz")
        specs.append((f"({len(specs)+1}) Firm-demeaned tone + controls", fz_vars + CONTROLS))

        reg = regression_table(sample, specs)
        save_table(reg, "t10_cross_sectional_regressions", caption=
                   f"Cross-sectional regressions of CAR[{a},{b}] on call tone "
                   "(coefficients in basis points per one standard deviation; "
                   "two-way clustered standard errors)")
        print(f"\n=== Cross-sectional regressions, CAR[{a},{b}] ===")
        print(reg.to_string(index=False))

        # --- T11: the horse race ----------------------------------------
        if have_fb:
            race = []
            race.append({"comparison": "FinBERT added to LM",
                         **incremental_r2(sample, "car", [f"{PRIMARY_LM}_qz"],
                                          [f"{PRIMARY_FB}_qz"])})
            race.append({"comparison": "LM added to FinBERT",
                         **incremental_r2(sample, "car", [f"{PRIMARY_FB}_qz"],
                                          [f"{PRIMARY_LM}_qz"])})
            race.append({"comparison": "FinBERT added to controls",
                         **incremental_r2(sample, "car", CONTROLS, [f"{PRIMARY_FB}_qz"])})
            race.append({"comparison": "LM added to controls",
                         **incremental_r2(sample, "car", CONTROLS, [f"{PRIMARY_LM}_qz"])})
            race_df = pd.DataFrame(race)
            save_table(race_df, "t11_horse_race_incremental_r2", caption=
                       "Incremental explanatory power (R-squared, %) of each tone measure")
            print("\n=== Horse race: incremental R2 ===")
            print(race_df.round(4).to_string(index=False))

            # --- T12: MD vs QA decomposition ----------------------------
            md_qa = [c for c in ["fb_md_net_tone_qz", "fb_qa_net_tone_qz",
                                 "lm_md_tone_qz", "lm_qa_tone_qz"] if c in sample]
            if md_qa:
                specs2 = [("(1) Prepared remarks", [c for c in md_qa if "_md_" in c]),
                          ("(2) Q&A", [c for c in md_qa if "_qa_" in c]),
                          ("(3) Both sections", md_qa),
                          ("(4) Both + controls", md_qa + CONTROLS)]
                reg2 = regression_table(sample, specs2)
                save_table(reg2, "t12_md_vs_qa", caption=
                           "Does the information come from the scripted or the "
                           "unscripted part of the call?")
                print("\n=== Prepared remarks vs Q&A ===")
                print(reg2.to_string(index=False))

        # --- T13: horizon profile ---------------------------------------
        prim = f"{PRIMARY_FB}_qz" if have_fb else f"{PRIMARY_LM}_qz"
        rows = []
        for (wa, wb) in [tuple(w) for w in cfg["event_study"]["car_windows"]]:
            col = win(wa, wb, model)
            if col not in sample:
                continue
            d = sample[[col, prim, "ticker", "event_date"]].dropna()
            X = np.column_stack([np.ones(len(d)), d[prim].to_numpy()])
            r = two_way_cluster_ols(d[col].to_numpy(), X, d["ticker"].to_numpy(),
                                    d["event_date"].to_numpy())
            rows.append({"window": f"[{wa},{wb}]", "n": len(d),
                         "coef_bp": 1e4 * r["beta"][1], "se_bp": 1e4 * r["se"][1],
                         "t": r["t"][1], "p": r["p"][1], "sig": stars(r["p"][1]),
                         "adj_r2_pct": 100 * r["adj_r2"]})
        horizon = pd.DataFrame(rows)
        save_table(horizon, "t13_horizon_profile", caption=
                   "Tone coefficient by event window (basis points per standard deviation)")
        print("\n=== Horizon profile ===")
        print(horizon.round(3).to_string(index=False))

        # --- T13b: firm-block bootstrap of the headline coefficient -----
        # Clustered standard errors are asymptotic. With 100 firms the
        # asymptotics are doing real work, so the headline coefficient is also
        # given a bootstrap interval that resamples whole FIRMS (preserving the
        # within-firm correlation the clustering is there to handle).
        reps = int(cfg["inference"]["bootstrap_reps"])
        d = sample[["car", prim, "ticker"]].dropna()
        firms = d["ticker"].unique()
        if len(d) < 50 or len(firms) < 5:
            logger.warning("sample too small for the firm-block bootstrap; skipped")
            reps = 0
        by_firm = {t: g for t, g in d.groupby("ticker")}
        rng = np.random.default_rng(cfg["project"]["random_seed"])
        boot = np.empty(max(reps, 0))
        for i in range(reps):
            pick = rng.choice(firms, size=len(firms), replace=True)
            bs = pd.concat([by_firm[t] for t in pick], ignore_index=True)
            x, y = bs[prim].to_numpy(), bs["car"].to_numpy()
            xm = x - x.mean()
            denom = float(xm @ xm)
            boot[i] = float(xm @ (y - y.mean()) / denom) if denom > 0 else np.nan
        boot = boot[np.isfinite(boot)]
        if len(boot) < 20:
            lo = hi = np.nan
            pt = np.polyfit(d[prim], d["car"], 1)[0] if len(d) > 2 else np.nan
        else:
            pt = np.polyfit(d[prim], d["car"], 1)[0]
            lo, hi = np.percentile(boot, [2.5, 97.5])
        bt = pd.DataFrame([{
            "statistic": f"Tone coefficient on CAR[{a},{b}] (bp per SD)",
            "point_estimate": 1e4 * pt,
            "boot_mean": 1e4 * float(boot.mean()) if len(boot) else np.nan,
            "ci_lower_2.5": 1e4 * lo, "ci_upper_97.5": 1e4 * hi,
            "boot_se": 1e4 * float(boot.std(ddof=1)) if len(boot) > 1 else np.nan,
            "share_same_sign": (float((np.sign(boot) == np.sign(pt)).mean())
                                if len(boot) else np.nan),
            "replications": len(boot), "firms_resampled": len(firms),
        }])
        save_table(bt, "t13b_firm_block_bootstrap", caption=
                   "Firm-block bootstrap of the headline tone coefficient "
                   f"({reps} replications, resampling whole firms with replacement)")
        print("\n=== Firm-block bootstrap ===")
        print(bt.round(3).to_string(index=False))

        # --- T14: calendar-time portfolio -------------------------------
        # Portfolios are formed on the EX-ANTE standardised tone so the
        # strategy is implementable; using the within-quarter z-score here
        # would quietly assume knowledge of the whole quarter's cross-section.
        prim_ex = prim.replace("_qz", "_ex")
        prim_ex = prim_ex if prim_ex in sample else prim
        d = sample.dropna(subset=[prim_ex, "car"]).copy()
        d["q"] = d.groupby("year_quarter")[prim_ex].transform(
            lambda s: pd.qcut(s.rank(method="first"), n_q, labels=False) + 1
            if s.notna().sum() >= n_q else np.nan)
        d = d.dropna(subset=["q"])
        daily = (d.groupby(["event_date", "q"])["car"].mean().unstack())
        if n_q in daily and 1 in daily:
            spread = (daily[n_q] - daily[1]).dropna()
            nw = newey_west_mean(spread.to_numpy(), lags=int(cfg["inference"]["newey_west_lags"]))
            ct = pd.DataFrame([{
                "portfolio": f"Q{n_q} minus Q1, CAR[{a},{b}] (ex-ante ranking)",
                "n_event_days": nw["n"],
                "mean_bp": 1e4 * nw["mean"], "nw_se_bp": 1e4 * nw["se"],
                "t_nw": nw["t"], "p_nw": nw["p"],
                "share_positive_days": float((spread > 0).mean()),
            }])
            save_table(ct, "t14_calendar_time_spread", caption=
                       "Calendar-time long-short spread with Newey-West standard errors")
            print("\n=== Calendar-time spread ===")
            print(ct.round(4).to_string(index=False))

        # --- T15: subperiod and sector stability ------------------------
        rows = []
        for key, grouper in (("year", sample["year"]), ("sector", sample["sector"])):
            for g, sub in sample.groupby(grouper):
                d = sub[["car", prim, "ticker", "event_date"]].dropna()
                if len(d) < 60:
                    continue
                X = np.column_stack([np.ones(len(d)), d[prim].to_numpy()])
                r = two_way_cluster_ols(d["car"].to_numpy(), X, d["ticker"].to_numpy(),
                                        d["event_date"].to_numpy())
                rows.append({"split": key, "group": str(g), "n": len(d),
                             "coef_bp": 1e4 * r["beta"][1], "t": r["t"][1],
                             "p": r["p"][1], "sig": stars(r["p"][1])})
        stab = pd.DataFrame(rows)
        save_table(stab, "t15_subsample_stability", caption=
                   "Tone coefficient by year and by GICS sector")
        print("\n=== Subsample stability ===")
        print(stab.round(3).to_string(index=False))

        sample.to_parquet(path_for("data_processed") / "analysis_sample.parquet", index=False)
        logger.info("wrote analysis sample: %d rows", len(sample))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
