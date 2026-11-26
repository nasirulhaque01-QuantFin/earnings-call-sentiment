"""Stage 2 -- daily prices, market proxy, and Fama-French factors.

Produces three artefacts in ``data/interim``:

* ``prices.parquet``   -- adjusted daily returns for every basket ticker
* ``market.parquet``   -- the market proxy (SPY) daily return
* ``factors.parquet``  -- Fama-French 5 factors + momentum + the risk-free rate

Returns are simple (arithmetic) daily returns computed from split- and
dividend-adjusted closes, which is what an event study's abnormal-return
algebra assumes.

Run:  python scripts/02_collect_prices.py
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecsa.config import load_config, path_for  # noqa: E402
from ecsa.utils import get_logger, save_table, timed  # noqa: E402

logger = get_logger("ecsa.prices")


# ---------------------------------------------------------------------------
def download_prices(tickers: list[str], start: str, end: str,
                    batch: int = 25) -> pd.DataFrame:
    """Adjusted daily closes from Yahoo Finance, long format."""
    import yfinance as yf

    frames: list[pd.DataFrame] = []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        logger.info("downloading prices %d-%d of %d", i + 1, i + len(chunk), len(tickers))
        raw = yf.download(chunk, start=start, end=end, auto_adjust=True,
                          progress=False, threads=True, group_by="column")
        if raw is None or raw.empty:
            logger.warning("empty response for %s", chunk)
            continue
        def _long(field: str, name: str) -> pd.DataFrame:
            x = raw[field] if isinstance(raw.columns, pd.MultiIndex) else raw[[field]]
            if isinstance(x, pd.Series):
                x = x.to_frame(chunk[0])
            return (x.stack(future_stack=True).rename(name).reset_index()
                    .rename(columns={"level_0": "date", "Date": "date",
                                     "level_1": "ticker", "Ticker": "ticker"}))

        long = _long("Close", "close")
        # Volume is carried so that stage 5 can build a dollar-volume size proxy
        # and a turnover control; both are standard PEAD conditioning variables.
        try:
            long = long.merge(_long("Volume", "volume"), on=["date", "ticker"], how="left")
        except Exception as exc:
            logger.warning("volume unavailable (%s)", exc)
            long["volume"] = np.nan
        frames.append(long)

    px = pd.concat(frames, ignore_index=True).dropna(subset=["close"])
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None).dt.normalize()
    px = px.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"])
    px["ret"] = px.groupby("ticker")["close"].pct_change()
    return px


def download_ff_factors(cfg) -> pd.DataFrame:
    """Ken French daily 5-factor file plus the daily momentum factor.

    Returns percentages in the source; we convert to decimals to match the
    price-based returns. Getting this wrong by a factor of 100 is the classic
    way to produce alphas that look spectacular and are meaningless.
    """
    m = cfg["market"]

    def _read_zip(url: str) -> pd.DataFrame:
        r = requests.get(url, headers={"User-Agent": "ecsa-research/1.0"}, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            name = z.namelist()[0]
            raw = z.read(name).decode("latin-1")
        lines = raw.splitlines()
        # The header sits after a block of prose; the data block starts at the
        # first line whose first field is an 8-digit date.
        start = next(i for i, ln in enumerate(lines)
                     if ln.strip()[:8].isdigit() and len(ln.strip()[:8]) == 8)
        header = lines[start - 1]
        cols = [c.strip() for c in header.split(",") if c.strip()]
        rows = []
        for ln in lines[start:]:
            parts = [p.strip() for p in ln.split(",")]
            if not parts or not parts[0][:8].isdigit() or len(parts[0]) != 8:
                break
            rows.append(parts)
        df = pd.DataFrame(rows, columns=["date"] + cols[: len(rows[0]) - 1])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        for c in df.columns[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
        return df

    logger.info("downloading Fama-French 5 factors (daily)")
    ff = _read_zip(m["ff_daily_url"])
    ff = ff.rename(columns={"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml",
                            "RMW": "rmw", "CMA": "cma", "RF": "rf"})

    logger.info("downloading momentum factor (daily)")
    try:
        mom = _read_zip(m["mom_daily_url"])
        mom.columns = ["date"] + ["mom" if "Mom" in c else c for c in mom.columns[1:]]
        ff = ff.merge(mom[["date", "mom"]], on="date", how="left")
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("momentum factor unavailable (%s); ff5_mom will fall back to ff5", exc)
        ff["mom"] = np.nan

    return ff.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="Re-download even if cached.")
    args = ap.parse_args(argv)

    cfg = load_config()
    m, s = cfg["market"], cfg["sample"]
    interim = path_for("data_interim")

    calls = pd.read_parquet(interim / "calls.parquet", columns=["ticker", "call_datetime"])
    tickers = sorted(calls["ticker"].unique())

    start = (pd.Timestamp(s["start_date"])
             - pd.Timedelta(days=int(m["price_pad_days_before"]))).strftime("%Y-%m-%d")
    end = (pd.Timestamp(s["end_date"])
           + pd.Timedelta(days=int(m["price_pad_days_after"]))).strftime("%Y-%m-%d")
    logger.info("price window %s to %s for %d tickers + %s",
                start, end, len(tickers), m["market_proxy"])

    with timed("stage 2: market data", logger):
        px_path = interim / "prices.parquet"
        if px_path.exists() and not args.force:
            px = pd.read_parquet(px_path)
            logger.info("prices cached: %d rows", len(px))
        else:
            px = download_prices(tickers, start, end)
            px.to_parquet(px_path, index=False)
            logger.info("wrote %s: %d rows, %d tickers", px_path, len(px), px["ticker"].nunique())

        mkt_path = interim / "market.parquet"
        if mkt_path.exists() and not args.force:
            mkt = pd.read_parquet(mkt_path)
        else:
            mkt = download_prices([m["market_proxy"]], start, end)
            mkt = mkt[["date", "ret"]].rename(columns={"ret": "mkt_ret"})
            mkt.to_parquet(mkt_path, index=False)
        logger.info("market proxy: %d days", len(mkt))

        ff_path = interim / "factors.parquet"
        if ff_path.exists() and not args.force:
            ff = pd.read_parquet(ff_path)
        else:
            ff = download_ff_factors(cfg)
            ff.to_parquet(ff_path, index=False)
        logger.info("factors: %d days, %s to %s, columns %s",
                    len(ff), ff["date"].min().date(), ff["date"].max().date(),
                    [c for c in ff.columns if c != "date"])

        # --- coverage audit ---------------------------------------------
        cov = (px.groupby("ticker")["date"]
               .agg(first="min", last="max", n_days="size").reset_index())
        missing = sorted(set(tickers) - set(px["ticker"]))
        audit = pd.DataFrame({
            "metric": ["tickers requested", "tickers returned", "tickers missing",
                       "median trading days per ticker", "price start", "price end",
                       "market proxy days", "factor days",
                       "mean daily mkt_rf (bp)", "mean daily rf (bp)"],
            "value": [len(tickers), px["ticker"].nunique(), len(missing),
                      int(cov["n_days"].median()), str(px["date"].min().date()),
                      str(px["date"].max().date()), len(mkt), len(ff),
                      round(ff["mkt_rf"].mean() * 1e4, 2), round(ff["rf"].mean() * 1e4, 2)],
        })
        save_table(audit, "t03_market_data_audit", float_fmt="%.2f",
                   caption="Market data coverage audit")
        print(audit.to_string(index=False))
        if missing:
            logger.warning("no price data for: %s", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
