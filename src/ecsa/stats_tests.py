"""Event-study test statistics and regression inference.

Why five tests rather than one. The plain cross-sectional t-test on CARs is
consistent but badly behaved in exactly the setting we are in: earnings events
cluster in calendar time (four "earnings seasons" a year), abnormal-return
variance *rises* around announcements, and CARs are fat tailed and skewed. Each
statistic below relaxes one of those problems, and agreement across them is the
real evidence:

* ``t_test``        -- cross-sectional t. The baseline; assumes cross-sectional
                       independence and homoskedasticity.
* ``patell``        -- standardises each CAR by its own forecast-error standard
                       deviation before averaging, so noisy small caps stop
                       dominating. Still assumes no event-induced variance.
* ``bmp``           -- Boehmer, Musumeci & Poulsen (1991): standardise, then take
                       the cross-sectional standard error of the standardised
                       values. Robust to event-induced variance changes.
* ``corrado_rank``  -- Corrado (1989): a distribution-free rank test. Immune to
                       the fat tails and skewness of daily returns.
* ``generalized_sign`` -- Cowan (1992): tests the *frequency* of positive CARs
                       against each firm's own estimation-window frequency.

For the cross-sectional regressions, standard errors are two-way clustered on
firm and on event date following Cameron, Gelbach & Miller (2011), because the
same firm recurs every quarter and many firms report on the same day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Event-study statistics
# ---------------------------------------------------------------------------

def t_test(car: np.ndarray) -> dict[str, float]:
    """Plain cross-sectional t-test that mean CAR is zero."""
    x = np.asarray(car, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"stat": np.nan, "p": np.nan, "n": n, "mean": np.nan}
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    t = mean / se if se > 0 else np.nan
    return {"stat": float(t), "p": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "n": n, "mean": float(mean), "se": float(se)}


def patell_z(scar: np.ndarray, n_est: np.ndarray) -> dict[str, float]:
    """Patell (1976) standardised residual test.

    ``scar`` are CARs already divided by their forecast-error standard
    deviation. Each has variance ``(L-2)/(L-4)`` rather than 1 because the
    scaling used an *estimated* residual variance; ignoring that correction
    inflates the statistic slightly in short estimation windows.
    """
    s = np.asarray(scar, dtype=float)
    L = np.asarray(n_est, dtype=float)
    ok = np.isfinite(s) & np.isfinite(L) & (L > 4)
    s, L = s[ok], L[ok]
    n = len(s)
    if n < 2:
        return {"stat": np.nan, "p": np.nan, "n": n}
    var_i = (L - 2.0) / (L - 4.0)
    z = s.sum() / np.sqrt(var_i.sum())
    return {"stat": float(z), "p": float(2 * stats.norm.sf(abs(z))), "n": n}


def bmp_test(scar: np.ndarray) -> dict[str, float]:
    """Boehmer-Musumeci-Poulsen (1991) standardised cross-sectional test."""
    s = np.asarray(scar, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n < 2:
        return {"stat": np.nan, "p": np.nan, "n": n}
    z = s.mean() / (s.std(ddof=1) / np.sqrt(n))
    return {"stat": float(z), "p": float(2 * stats.norm.sf(abs(z))), "n": n,
            "mean_scar": float(s.mean())}


def corrado_rank_test(event_ar: dict[str, np.ndarray],
                      estimation_resid: dict[str, np.ndarray]) -> dict[str, float]:
    """Corrado (1989) non-parametric rank test for a multi-day event window.

    For each firm the event-window abnormal returns are pooled with the
    estimation-window residuals and ranked. Under the null the event-day ranks
    are draws from a uniform distribution over the firm's own return history,
    so the demeaned average rank has a known standard error. Because ranking is
    done firm by firm, the test is invariant to differences in return volatility
    across firms -- the property that makes it robust where the t-test is not.
    """
    keys = [k for k in event_ar if k in estimation_resid]
    if not keys:
        return {"stat": np.nan, "p": np.nan, "n": 0}

    contribs: list[float] = []
    sds: list[float] = []
    n_days = None
    for k in keys:
        ev = np.asarray(event_ar[k], dtype=float)
        es = np.asarray(estimation_resid[k], dtype=float)
        pooled = np.concatenate([es, ev])
        pooled = pooled[np.isfinite(pooled)]
        if len(pooled) < 30:
            continue
        T = len(pooled)
        ranks = stats.rankdata(pooled)
        # Demeaned ranks, scaled to the unit interval.
        centred = (ranks - (T + 1) / 2.0) / T
        k_ev = centred[-len(ev):]
        contribs.append(float(k_ev.sum()))
        sds.append(float(centred.std(ddof=0)))
        n_days = len(ev)

    n = len(contribs)
    if n < 2 or not n_days:
        return {"stat": np.nan, "p": np.nan, "n": n}

    # Corrado's estimator of the standard deviation of the mean rank statistic.
    s_k = float(np.mean(sds))
    stat = (np.sum(contribs) / n) / (s_k * np.sqrt(n_days) / np.sqrt(n))
    return {"stat": float(stat), "p": float(2 * stats.norm.sf(abs(stat))),
            "n": n, "n_days": int(n_days)}


def generalized_sign_test(car: np.ndarray, frac_pos_est: np.ndarray) -> dict[str, float]:
    """Cowan (1992) generalised sign test.

    Compares the observed number of positive CARs with the number expected from
    each firm's own estimation-window frequency of positive abnormal returns,
    rather than assuming 50%. Firms with skewed residuals would otherwise
    generate spurious rejections.
    """
    x = np.asarray(car, dtype=float)
    p_hat = np.asarray(frac_pos_est, dtype=float)
    ok = np.isfinite(x) & np.isfinite(p_hat)
    x, p_hat = x[ok], p_hat[ok]
    n = len(x)
    if n < 2:
        return {"stat": np.nan, "p": np.nan, "n": n}
    p_bar = float(p_hat.mean())
    w = int((x > 0).sum())
    denom = np.sqrt(n * p_bar * (1 - p_bar))
    z = (w - n * p_bar) / denom if denom > 0 else np.nan
    return {"stat": float(z), "p": float(2 * stats.norm.sf(abs(z))), "n": n,
            "n_positive": w, "expected_positive": float(n * p_bar),
            "frac_positive": w / n}


def run_all_tests(df: pd.DataFrame, car_col: str, scar_col: str | None = None,
                  tests: tuple[str, ...] = ("t_test", "patell", "bmp",
                                            "generalized_sign")) -> pd.DataFrame:
    """Apply the requested battery to one CAR column and tabulate the results."""
    rows = []
    if "t_test" in tests:
        r = t_test(df[car_col].to_numpy())
        rows.append({"test": "Cross-sectional t", **r})
    if scar_col and scar_col in df:
        if "patell" in tests and "n_est" in df:
            r = patell_z(df[scar_col].to_numpy(), df["n_est"].to_numpy())
            rows.append({"test": "Patell Z", **r})
        if "bmp" in tests:
            r = bmp_test(df[scar_col].to_numpy())
            rows.append({"test": "BMP standardised", **r})
    if "generalized_sign" in tests and "frac_pos_est" in df:
        r = generalized_sign_test(df[car_col].to_numpy(), df["frac_pos_est"].to_numpy())
        rows.append({"test": "Generalised sign", **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Regression inference
# ---------------------------------------------------------------------------

def two_way_cluster_ols(y: np.ndarray, X: np.ndarray, cluster1: np.ndarray,
                        cluster2: np.ndarray) -> dict:
    """OLS with two-way cluster-robust covariance (Cameron-Gelbach-Miller).

    ``V = V1 + V2 - V12``: the sum of the two one-way clustered covariances less
    the covariance clustered on their intersection, which would otherwise be
    double counted. The result is corrected to the nearest positive
    semi-definite matrix if the subtraction pushes it indefinite, which can
    happen in small samples.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta

    def _meat(groups: np.ndarray) -> np.ndarray:
        codes = pd.factorize(groups)[0]
        M = np.zeros((k, k))
        u = X * resid[:, None]
        for g in np.unique(codes):
            sg = u[codes == g].sum(axis=0)
            M += np.outer(sg, sg)
        return M

    inter = pd.factorize(pd.Series(list(zip(cluster1, cluster2))))[0]
    M1, M2, M12 = _meat(cluster1), _meat(cluster2), _meat(inter)
    V = XtX_inv @ (M1 + M2 - M12) @ XtX_inv

    # Small-sample correction and PSD repair.
    g1 = len(np.unique(cluster1))
    g2 = len(np.unique(cluster2))
    g_min = min(g1, g2)
    dof_c = (g_min / (g_min - 1)) * ((n - 1) / (n - k)) if g_min > 1 else 1.0
    V = V * dof_c
    w, Vec = np.linalg.eigh((V + V.T) / 2)
    if (w < 0).any():
        w = np.clip(w, 0, None)
        V = Vec @ np.diag(w) @ Vec.T

    se = np.sqrt(np.clip(np.diag(V), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    dof = max(g_min - 1, 1)
    p = 2 * stats.t.sf(np.abs(t), df=dof)

    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k) if n > k else np.nan

    return {"beta": beta, "se": se, "t": t, "p": p, "n": n, "k": k,
            "r2": r2, "adj_r2": adj_r2, "n_clusters": (g1, g2), "resid": resid}


def newey_west_mean(x: np.ndarray, lags: int = 5) -> dict[str, float]:
    """Mean of a time series with a Newey-West HAC standard error.

    Used for calendar-time portfolio returns, where overlapping holding periods
    induce autocorrelation that would otherwise understate the standard error.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}
    e = x - x.mean()
    gamma0 = float(e @ e / n)
    var = gamma0
    for L in range(1, min(lags, n - 1) + 1):
        cov = float(e[L:] @ e[:-L] / n)
        var += 2 * (1 - L / (lags + 1)) * cov
    se = np.sqrt(max(var, 0) / n)
    t = x.mean() / se if se > 0 else np.nan
    return {"mean": float(x.mean()), "se": float(se), "t": float(t),
            "p": float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else np.nan, "n": n}
