"""Event-study machinery: event-day alignment, normal-return models, and CARs.

The design follows the standard Brown-Warner / MacKinlay template:

1. Align every call to an *event day 0* on the trading calendar, respecting the
   fact that a call held after the close cannot be traded on until tomorrow.
2. Estimate a normal-return model on a clean pre-event window ([-252, -31]).
3. Take abnormal returns as realised minus predicted over the event window, and
   cumulate them into CARs.

The one piece worth reading closely is :func:`_prediction_variance`. Abnormal
returns are *out-of-sample forecast errors*, so their variance exceeds the
residual variance of the estimation regression by the leverage of the event-day
factor realisations. Ignoring that -- as a naive cross-sectional t-test does --
overstates significance, which is exactly the failure mode Patell (1976) and
Boehmer, Musumeci & Poulsen (1991) were written to fix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import get_logger

logger = get_logger("ecsa.eventstudy")

# Factor sets available as normal-return benchmarks.
MODEL_FACTORS: dict[str, list[str]] = {
    # Beta is *imposed* at 1 and alpha at 0, so nothing is estimated: this is
    # the assumption-light benchmark, included because it cannot overfit.
    "market_adjusted": ["mkt_ret"],
    "market_model": ["mkt_ret"],
    "ff3": ["mkt_rf", "smb", "hml"],
    "ff5_mom": ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"],
}
# Models whose coefficients are imposed rather than estimated.
CONSTRAINED_MODELS = {"market_adjusted"}
# Models expressed in excess-return space need the risk-free rate subtracted.
EXCESS_RETURN_MODELS = {"ff3", "ff5_mom"}


# ---------------------------------------------------------------------------
# Event-day alignment
# ---------------------------------------------------------------------------

def assign_event_days(calls: pd.DataFrame, trading_days: pd.DatetimeIndex,
                      cutoff_hour: int = 16, datetime_col: str = "call_datetime"
                      ) -> pd.DataFrame:
    """Map each call to the first trading day on which its news is tradable.

    A call that starts at or after ``cutoff_hour`` (16:00 ET, the closing bell)
    is assigned to the *next* trading session. A call during or before the
    session is assigned to that session. Calls landing on a weekend or holiday
    roll forward. Getting this wrong shifts the whole event window by a day and
    silently converts a post-announcement drift test into a test of the
    announcement reaction itself.
    """
    out = calls.copy()
    dt = pd.to_datetime(out[datetime_col])
    cal = pd.DatetimeIndex(sorted(pd.unique(trading_days))).normalize()

    day = dt.dt.normalize()
    after_close = dt.dt.hour >= cutoff_hour
    # Roll an after-close call forward by one calendar day before snapping to
    # the calendar; the snap then lands on the next session.
    target = day + pd.to_timedelta(after_close.astype(int), unit="D")

    pos = cal.searchsorted(target.values, side="left")
    valid = pos < len(cal)
    event_date = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    event_date.loc[valid] = cal[pos[valid]]

    out["event_date"] = event_date
    out["after_close"] = after_close.values
    out["timing_ambiguous"] = dt.dt.hour.isin([0]).values  # midnight = no time given
    return out


# ---------------------------------------------------------------------------
# Panel construction
# ---------------------------------------------------------------------------

def build_return_panel(prices: pd.DataFrame, market: pd.DataFrame,
                       factors: pd.DataFrame) -> pd.DataFrame:
    """Merge ticker returns with the market proxy and the factor returns."""
    keep = [c for c in ["date", "ticker", "ret", "close", "volume"] if c in prices.columns]
    px = prices[keep].copy()
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    mkt = market.copy()
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
    ff = factors.copy()
    ff["date"] = pd.to_datetime(ff["date"]).dt.normalize()

    panel = (px.merge(mkt, on="date", how="left")
               .merge(ff, on="date", how="left")
               .sort_values(["ticker", "date"])
               .reset_index(drop=True))
    panel["exret"] = panel["ret"] - panel["rf"]
    return panel


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def _prediction_variance(X_est: np.ndarray, X_evt: np.ndarray,
                         s2: np.ndarray | float) -> tuple[np.ndarray, float]:
    """Forecast-error variances for event-window abnormal returns.

    Parameters
    ----------
    X_est : (L, p) estimation-window design matrix (intercept included)
    X_evt : (K, p) event-window design matrix
    s2    : residual variance from the estimation regression

    Returns
    -------
    var_ar : (K,) per-day forecast error variance
    var_car_unit : scalar such that Var(CAR over all K days) = s2 * var_car_unit

    Notes
    -----
    For an out-of-sample day t, ``Var(AR_t) = s2 * (1 + h_t)`` with
    ``h_t = x_t' (X'X)^-1 x_t``. Cumulating over the window the cross terms do
    not vanish, so ``Var(CAR) = s2 * (K + 1' X_evt (X'X)^-1 X_evt' 1)``. This is
    the exact multi-factor generalisation of Patell's (1976) scalar adjustment.
    """
    XtX_inv = np.linalg.pinv(X_est.T @ X_est)
    h = np.einsum("ij,jk,ik->i", X_evt, XtX_inv, X_evt)
    var_ar = np.asarray(s2) * (1.0 + h)
    ones = np.ones(X_evt.shape[0])
    cross = float(ones @ X_evt @ XtX_inv @ X_evt.T @ ones)
    var_car_unit = X_evt.shape[0] + cross
    return var_ar, var_car_unit


def estimate_event(y_est: np.ndarray, X_est: np.ndarray,
                   y_evt: np.ndarray, X_evt: np.ndarray) -> dict:
    """OLS normal-return model plus event-window abnormal returns."""
    beta, *_ = np.linalg.lstsq(X_est, y_est, rcond=None)
    resid = y_est - X_est @ beta
    dof = max(len(y_est) - X_est.shape[1], 1)
    s2 = float(resid @ resid / dof)

    ar = y_evt - X_evt @ beta
    var_ar, var_car_unit = _prediction_variance(X_est, X_evt, s2)

    ss_tot = float(((y_est - y_est.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan

    return {"beta": beta, "ar": ar, "s2": s2, "sd": np.sqrt(s2),
            "var_ar": var_ar, "var_car_unit": var_car_unit,
            "r2": r2, "n_est": len(y_est), "resid_est": resid}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

class EventStudy:
    """Runs the event study for one normal-return model over all events."""

    def __init__(self, panel: pd.DataFrame, model: str = "ff3",
                 estimation_start: int = -252, estimation_end: int = -31,
                 min_estimation_obs: int = 120,
                 plot_window: tuple[int, int] = (-10, 25)):
        if model not in MODEL_FACTORS:
            raise ValueError(f"unknown model {model!r}; choose from {list(MODEL_FACTORS)}")
        self.model = model
        self.factors = MODEL_FACTORS[model]
        self.excess = model in EXCESS_RETURN_MODELS
        self.constrained = model in CONSTRAINED_MODELS
        self.est_start = int(estimation_start)
        self.est_end = int(estimation_end)
        self.min_obs = int(min_estimation_obs)
        self.plot_window = plot_window

        self.panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
        self._by_ticker: dict[str, dict] = {}
        for tkr, g in self.panel.groupby("ticker", sort=False):
            g = g.reset_index(drop=True)
            self._by_ticker[tkr] = {
                "dates": g["date"].values.astype("datetime64[ns]"),
                "y": (g["exret"] if self.excess else g["ret"]).to_numpy(dtype=float),
                "F": (g[self.factors].to_numpy(dtype=float)
                      if self.factors else np.empty((len(g), 0))),
            }

    # ------------------------------------------------------------------
    def _design(self, F: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(F)), F]) if F.size else np.ones((len(F), 1))

    def run(self, events: pd.DataFrame, car_windows: list[tuple[int, int]],
            id_col: str = "call_id", collect_residuals: bool = False
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute CARs and abnormal-return paths for every event.

        Returns ``(cars, paths)``. ``cars`` is one row per event with the CAR
        for each requested window plus model diagnostics; ``paths`` is long
        format (event, relative day, AR) for the event-time plot.
        """
        lo_plot, hi_plot = self.plot_window
        need_lo = min(self.est_start, lo_plot, min(w[0] for w in car_windows))
        need_hi = max(hi_plot, max(w[1] for w in car_windows))

        car_rows: list[dict] = []
        path_rows: list[dict] = []
        skipped: dict[str, int] = {}
        # Estimation-window residuals are what the non-parametric tests rank
        # the event-window abnormal returns against, so they are kept when
        # those tests are going to be run.
        self.residuals_: dict[str, np.ndarray] = {}

        for _, ev in events.iterrows():
            tkr, ed = ev["ticker"], ev["event_date"]
            store = self._by_ticker.get(tkr)
            if store is None or pd.isna(ed):
                skipped["no_prices"] = skipped.get("no_prices", 0) + 1
                continue

            dates = store["dates"]
            pos = int(np.searchsorted(dates, np.datetime64(ed, "ns")))
            if pos >= len(dates) or dates[pos] != np.datetime64(ed, "ns"):
                skipped["event_day_not_traded"] = skipped.get("event_day_not_traded", 0) + 1
                continue
            if pos + need_lo < 0 or pos + need_hi >= len(dates):
                skipped["window_out_of_range"] = skipped.get("window_out_of_range", 0) + 1
                continue

            est_slice = slice(pos + self.est_start, pos + self.est_end + 1)
            y_est_all = store["y"][est_slice]
            F_est_all = store["F"][est_slice]
            ok = np.isfinite(y_est_all)
            if F_est_all.size:
                ok &= np.isfinite(F_est_all).all(axis=1)
            if ok.sum() < self.min_obs:
                skipped["insufficient_estimation"] = skipped.get("insufficient_estimation", 0) + 1
                continue
            y_est, F_est = y_est_all[ok], F_est_all[ok] if F_est_all.size else F_est_all

            evt_slice = slice(pos + need_lo, pos + need_hi + 1)
            y_evt = store["y"][evt_slice]
            F_evt = store["F"][evt_slice]
            rel_days = np.arange(need_lo, need_hi + 1)
            if not np.isfinite(y_evt).all():
                skipped["missing_event_returns"] = skipped.get("missing_event_returns", 0) + 1
                continue

            X_est = self._design(F_est)
            X_evt = self._design(F_evt)

            if self.constrained:
                # AR = r - r_mkt. Nothing is fitted, so the only source of
                # sampling variance is the dispersion of the market-adjusted
                # return itself, measured over the estimation window.
                ar = y_evt - F_evt[:, 0]
                resid_est = y_est - F_est[:, 0]
                s2 = float(resid_est.var(ddof=1))
                res = {"beta": np.array([0.0, 1.0]), "ar": ar, "s2": s2,
                       "var_ar": np.full(len(ar), s2), "var_car_unit": float(len(ar)),
                       "r2": np.nan, "n_est": int(ok.sum()), "resid_est": resid_est}
            else:
                res = estimate_event(y_est, X_est, y_evt, X_evt)

            ar = res["ar"]
            ar_by_day = dict(zip(rel_days.tolist(), ar.tolist()))

            resid_est = res["resid_est"]
            row: dict = {
                id_col: ev[id_col], "ticker": tkr, "event_date": ed,
                "model": self.model, "n_est": res["n_est"],
                "sd_est": float(np.sqrt(res["s2"])), "r2_est": res["r2"],
                # Benchmark for the generalised sign test: under the null the
                # event-window sign frequency should match this.
                "frac_pos_est": float((resid_est > 0).mean()),
            }
            if collect_residuals:
                self.residuals_[ev[id_col]] = resid_est.astype(np.float32)
            row["alpha"] = float(res["beta"][0])
            for k, f in enumerate(self.factors):
                row[f"beta_{f}"] = float(res["beta"][k + 1])

            for (a, b) in car_windows:
                mask = (rel_days >= a) & (rel_days <= b)
                car = float(ar[mask].sum())
                name = f"car_{a}_{b}".replace("-", "m")
                row[name] = car
                # Patell-style standardisation using the exact multi-factor
                # forecast-error variance for this specific window.
                if self.constrained:
                    sd_car = float(np.sqrt(res["s2"] * mask.sum()))
                else:
                    X_evt_w = self._design(F_evt[mask])
                    _, unit = _prediction_variance(X_est, X_evt_w, res["s2"])
                    sd_car = float(np.sqrt(res["s2"] * unit))
                row[f"scar_{a}_{b}".replace("-", "m")] = car / sd_car if sd_car > 0 else np.nan
                row[f"sdcar_{a}_{b}".replace("-", "m")] = sd_car

            car_rows.append(row)

            for d in range(lo_plot, hi_plot + 1):
                if d in ar_by_day:
                    path_rows.append({id_col: ev[id_col], "ticker": tkr,
                                      "rel_day": d, "ar": ar_by_day[d]})

        if skipped:
            logger.info("[%s] events dropped: %s", self.model, skipped)
        cars = pd.DataFrame(car_rows)
        paths = pd.DataFrame(path_rows)
        logger.info("[%s] %d events with CARs", self.model, len(cars))
        return cars, paths


# ---------------------------------------------------------------------------
# Pre-event firm characteristics (regression controls)
# ---------------------------------------------------------------------------

def firm_characteristics(panel: pd.DataFrame, events: pd.DataFrame,
                         id_col: str = "call_id") -> pd.DataFrame:
    """Characteristics measured strictly *before* event day 0.

    Every window ends at day -2, so nothing here can be contaminated by the
    announcement itself. These are the conventional conditioning variables in
    the post-earnings-announcement-drift literature: size, momentum,
    idiosyncratic volatility and abnormal trading volume all forecast drift, so
    a tone effect that survives them is not simply one of these in disguise.
    """
    store: dict[str, dict] = {}
    for tkr, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dollar_vol = (g["close"] * g["volume"]).to_numpy(dtype=float) \
            if "volume" in g else np.full(len(g), np.nan)
        store[tkr] = {
            "dates": g["date"].values.astype("datetime64[ns]"),
            "ret": g["ret"].to_numpy(dtype=float),
            "dvol": dollar_vol,
        }

    rows: list[dict] = []
    for _, ev in events.iterrows():
        s = store.get(ev["ticker"])
        rec = {id_col: ev[id_col]}
        if s is None or pd.isna(ev["event_date"]):
            rows.append(rec)
            continue
        d = s["dates"]
        pos = int(np.searchsorted(d, np.datetime64(ev["event_date"], "ns")))
        if pos >= len(d) or d[pos] != np.datetime64(ev["event_date"], "ns") or pos < 252:
            rows.append(rec)
            continue

        def seg(a: int, b: int, arr: np.ndarray) -> np.ndarray:
            x = arr[pos + a: pos + b + 1]
            return x[np.isfinite(x)]

        r_short = seg(-60, -2, s["ret"])
        r_long = seg(-252, -61, s["ret"])
        dv_pre = seg(-60, -6, s["dvol"])
        dv_run = seg(-5, -2, s["dvol"])

        rec["size_proxy"] = float(np.log(dv_pre.mean())) if len(dv_pre) and dv_pre.mean() > 0 else np.nan
        rec["mom_short"] = float(np.prod(1 + r_short) - 1) if len(r_short) else np.nan
        rec["mom_long"] = float(np.prod(1 + r_long) - 1) if len(r_long) else np.nan
        rec["ivol_pre"] = float(r_short.std(ddof=1)) if len(r_short) > 2 else np.nan
        rec["abn_volume"] = (float(np.log(dv_run.mean() / dv_pre.mean()))
                             if len(dv_run) and len(dv_pre) and dv_pre.mean() > 0
                             and dv_run.mean() > 0 else np.nan)
        rows.append(rec)

    return pd.DataFrame(rows)
