"""Stage 5 -- align calls to trading days and compute abnormal returns.

Builds the master event panel: one row per earnings call, carrying the FinBERT
and Loughran-McDonald tone measures alongside cumulative abnormal returns over
every configured window, estimated under four normal-return benchmarks.

Run:  python scripts/05_event_study.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.eventstudy import (EventStudy, assign_event_days,  # noqa: E402
                             build_return_panel, firm_characteristics)
from ecsa.utils import get_logger, save_table, timed, winsorize  # noqa: E402

logger = get_logger("ecsa.event_study")


def win_name(a: int, b: int, prefix: str = "car") -> str:
    return f"{prefix}_{a}_{b}".replace("-", "m")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=None,
                    help="Override the normal-return models to estimate.")
    args = ap.parse_args(argv)

    cfg = load_config()
    es_cfg = cfg["event_study"]
    interim = path_for("data_interim")

    calls = pd.read_parquet(interim / "calls.parquet", columns=[
        "call_id", "ticker", "company", "sector", "industry", "call_datetime",
        "fiscal_year", "fiscal_quarter", "n_words", "n_words_md", "n_words_qa",
        "n_sent_md", "n_sent_qa", "split_method"])
    prices = pd.read_parquet(interim / "prices.parquet")
    market = pd.read_parquet(interim / "market.parquet")
    factors = pd.read_parquet(interim / "factors.parquet")

    lm = pd.read_parquet(interim / "lm_scores.parquet")
    fb_path = interim / "finbert_scores.parquet"
    fb = pd.read_parquet(fb_path) if fb_path.exists() else pd.DataFrame(columns=["call_id"])
    logger.info("calls=%d  lm=%d  finbert=%d", len(calls), len(lm), len(fb))

    with timed("stage 5: event study", logger):
        panel = build_return_panel(prices, market, factors)
        trading_days = pd.DatetimeIndex(sorted(panel["date"].unique()))
        logger.info("return panel: %d rows, %d trading days, %s to %s",
                    len(panel), len(trading_days),
                    trading_days.min().date(), trading_days.max().date())

        events = assign_event_days(
            calls, trading_days,
            cutoff_hour=int(str(es_cfg["after_hours_cutoff"]).split(":")[0]))
        events = events.dropna(subset=["event_date"])
        logger.info("events aligned: %d (after-close %.1f%%, ambiguous timestamp %d)",
                    len(events), 100 * events["after_close"].mean(),
                    int(events["timing_ambiguous"].sum()))

        car_windows = [tuple(w) for w in es_cfg["car_windows"]]
        models = args.models or list(es_cfg["models"])

        all_cars: dict[str, pd.DataFrame] = {}
        primary = es_cfg["primary_model"]
        paths_primary = pd.DataFrame()

        for model in models:
            es = EventStudy(panel, model=model,
                            estimation_start=es_cfg["estimation_start"],
                            estimation_end=es_cfg["estimation_end"],
                            min_estimation_obs=es_cfg["min_estimation_obs"])
            cars, paths = es.run(events, car_windows,
                                 collect_residuals=(model == primary))
            all_cars[model] = cars
            if model == primary:
                paths_primary = paths
                # Estimation residuals feed the Corrado rank test in stage 6.
                np.savez_compressed(interim / "estimation_residuals.npz",
                                    **{k: v for k, v in es.residuals_.items()})
                logger.info("stored estimation residuals for %d events", len(es.residuals_))

        chars = firm_characteristics(panel, events)
        logger.info("firm characteristics computed for %d events (%d complete)",
                    len(chars), int(chars["size_proxy"].notna().sum()))

        # --- assemble the master panel ----------------------------------
        base = events.merge(chars, on="call_id", how="left")
        base = base.merge(lm, on="call_id", how="left")
        if len(fb):
            base = base.merge(fb, on="call_id", how="left")

        car_cols_all: list[str] = []
        for model, cars in all_cars.items():
            keep = ["call_id"] + [c for c in cars.columns
                                  if c.startswith(("car_", "scar_", "sdcar_"))
                                  or c in ("n_est", "sd_est", "r2_est", "frac_pos_est",
                                           "alpha")]
            suffixed = cars[keep].rename(
                columns={c: f"{c}__{model}" for c in keep if c != "call_id"})
            base = base.merge(suffixed, on="call_id", how="left")
            car_cols_all += [f"{win_name(a, b)}__{model}" for a, b in car_windows]

        # Winsorise CARs. Fat tails in daily returns mean a handful of events
        # would otherwise drive the cross-sectional means.
        p = float(es_cfg["winsorize"])
        for c in car_cols_all:
            if c in base:
                base[c + "_raw"] = base[c]
                base[c] = winsorize(base[c], p)

        base["year"] = base["event_date"].dt.year
        base["year_quarter"] = base["event_date"].dt.to_period("Q").astype(str)
        base = base.copy()  # de-fragment after the wide merges

        out = path_for("data_processed") / "event_panel.parquet"
        base.to_parquet(out, index=False)
        paths_primary.to_parquet(path_for("data_processed") / "ar_paths.parquet", index=False)
        logger.info("wrote %s: %d events x %d columns", out, len(base), base.shape[1])

        # --- summary of raw CARs by model -------------------------------
        rows = []
        for model in models:
            for a, b in car_windows:
                col = f"{win_name(a, b)}__{model}"
                if col not in base:
                    continue
                x = base[col].dropna()
                rows.append({
                    "model": model, "window": f"[{a},{b}]", "n": len(x),
                    "mean_bp": 1e4 * x.mean(), "median_bp": 1e4 * x.median(),
                    "sd_bp": 1e4 * x.std(),
                    "t": x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan,
                })
        summ = pd.DataFrame(rows)
        save_table(summ, "t05_car_summary_by_model", float_fmt="%.2f",
                   caption="Cumulative abnormal returns by benchmark model and window "
                           "(basis points)")
        print(summ.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
