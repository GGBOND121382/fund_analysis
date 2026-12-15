"""Per-fund horizon metrics at formation dates for selection v3.

Reads the total-return cache once per fund, evaluates all requested formation
dates in the same pass. No future data: a formation at t only uses P <= t.
Missing/insufficient history is reported, never filled.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from fundkit.selection_v3 import HORIZONS, MIN_COVERAGE, ROLL

MIN_MONTHS = 5
START_TOLERANCE_DAYS = 10


class FundArrays:
    __slots__ = ("days", "P", "monthly")

    def __init__(self, dates, values):
        d = pd.DatetimeIndex(dates)
        p = np.asarray(values, dtype=float)
        ok = np.isfinite(p) & (p > 0)
        self.days = d[ok].to_numpy().astype("datetime64[D]").astype(np.int64)
        self.P = p[ok]
        # Complete-month returns: month-end to month-end, both ends observed.
        s = pd.Series(self.P, index=pd.DatetimeIndex(d[ok]))
        me = s.groupby(s.index.to_period("M")).last()
        self.monthly = me  # Series indexed by Period[M]


def _window(days, P, t_ord, span_days):
    end = int(np.searchsorted(days, t_ord, side="right")) - 1
    if end < 0:
        return None
    start = int(np.searchsorted(days, t_ord - span_days, side="left"))
    return start, end


def metrics_at(fa: FundArrays, t, horizon, market_days, rf_monthly):
    """One fund, one formation date t (Timestamp), one horizon key."""
    hd = HORIZONS[horizon]
    t_ord = np.datetime64(t.date()).astype("datetime64[D]").astype(np.int64)
    w = _window(fa.days, fa.P, t_ord, hd)
    if w is None:
        return {"status": "NO_DATA"}
    start, end = w
    if start >= len(fa.days) or end < start:
        return {"status": "NO_DATA"}
    if fa.days[start] > t_ord - hd + START_TOLERANCE_DAYS:
        return {"status": "SHORT_HISTORY", "obs": int(end - start + 1)}
    n_obs = end - start + 1
    mk = int(((market_days > t_ord - hd) & (market_days <= t_ord)).sum())
    coverage = n_obs / mk if mk else np.nan
    P = fa.P[start:end + 1]
    days = fa.days[start:end + 1]
    cal = float(days[-1] - days[0])
    if cal < hd * .90:
        return {"status": "SHORT_SPAN", "obs": n_obs, "coverage": coverage}
    R = (P[-1] / P[0]) ** (365.2425 / cal) - 1
    D = float(np.max(1 - P / np.maximum.accumulate(P)))
    # Rolling 63-observation returns fully inside the window.
    if n_obs > ROLL:
        r = P[ROLL:] / P[:-ROLL] - 1
        span = (days[ROLL:] - days[:-ROLL]).astype(float)
        ann = (1 + r) ** (365.2425 / np.maximum(span, 1)) - 1
        M = float(np.median(ann)); A = float(np.min(r))
    else:
        M = np.nan; A = np.nan
    # L on complete months strictly inside the window.
    months = fa.monthly
    m0 = (pd.Timestamp(t) - pd.DateOffset(days=hd)).to_period("M")
    m1 = pd.Timestamp(t).to_period("M") - 1
    # Never use the eventual month-end NAV of the formation month.
    sub = months.loc[(months.index >= m0) & (months.index <= m1)]
    sub = sub.reindex(pd.period_range(m0, m1, freq="M"))
    r_m = sub / sub.shift(1) - 1
    r_m = r_m.dropna()
    # First month in window is complete only if prior month-end is observed.
    L = np.nan
    if len(r_m) >= MIN_MONTHS:
        rf = r_m.index.map(rf_monthly).astype(float)
        if np.isfinite(rf).all():
            L = float(np.sqrt(np.mean(np.minimum(r_m.to_numpy() - rf, 0) ** 2)))
    status = "OK" if (coverage >= MIN_COVERAGE and np.isfinite(M) and np.isfinite(L)) else \
        ("LOW_COVERAGE" if coverage < MIN_COVERAGE else "INSUFFICIENT_OBS")
    fmt = lambda o: str(np.datetime64(int(o), "D"))
    return {"status": status, "obs": n_obs, "coverage": coverage,
            "R": float(R), "D": D, "L": L, "M": M, "A": A,
            "window_start": fmt(days[0]), "window_end": fmt(days[-1])}
