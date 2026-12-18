"""Timing v3: per-asset take-profit / stop-loss research engine.

Spec: docs/KIMICODE_SELECTION_PARAMETER_OPTIMIZATION_20261212.md section 4.
Single-asset daily replay with fixed external daily cashflow. Prices are the
fund/index total-return series used for both signal and execution (economic
simulation, marked as such). Decision signals use the previous observed session (one calendar-session lag);
orders execute at the current observed NAV. Actual publication delays and settlement
remain proxy assumptions; this is not share-level accounting.

State machines:
  TP1 valuation: armed when position gain>0; trigger when valuation
    percentile p <= q; one shot per episode; rearm when p >= q+.15 for two
    consecutive weekly readings.
  TP2 trailing: armed when gain >= g0; track peak H while armed; trigger when
    1-P/H >= d and P < MA63 (trend-confirmed variant) or without the MA
    condition (registered alternative); sell fraction f; disarm on execution.
  SL1 trend exit: P < MA_H and M_H<0 for c consecutive fresh observations ->
    reduce f once per episode; recover when P >= MA_H for r confirmations.
  SL2 vol drawdown: D=1-P/peak_since_entry >= max(d_floor, k*sigma60*sqrt(20))
    and M63<0 for c consecutive fresh observations -> reduce f; recover when
    P>=MA63 or D<=d/2 for r confirmations.
During STOP the daily buy is scaled by a in {0,.5,1}; sale cash settles after
`settle_days` into the asset-level reserve; optional re-entry spreads the
reserve over `release_days` after recovery (REINVEST scenario).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from fundkit.lot_accounting import fifo_redeem


@dataclass
class TP1Cfg:
    q: float
    f: float
    window: int = 1260          # percentile history length in REAL observations
                                # (1260 ~ 5y for daily-published ERP; monthly
                                # factors must pass ~60)
    min_obs: int = 520          # >=104 weekly readings of real observations
                                # (5 obs/reading for daily-published factors;
                                # monthly factors pass 24 via TP1_FREQ)
    rearm_margin: float = .15
    rearm_weeks: int = 2
    obs_per_reading: int = 5    # one "weekly reading" per 5 fresh valuation
                                # observations (daily-published ERP); set 1 for
                                # monthly factors


@dataclass
class TP2Cfg:
    g0: float
    d: float
    f: float
    trend_confirm: bool = True  # require P < MA63
    k: float | None = None      # if set, d = max(d_min, k*sigma60*sqrt(20))
    d_min: float = .03


@dataclass
class SL1Cfg:
    H: int
    c: int
    f: float
    r: int = 3
    a: float = 1.


@dataclass
class SL2Cfg:
    k: float | None = 2
    d_fixed: float | None = None
    d_floor: float = .05
    c: int = 3
    f: float = .25
    r: int = 3
    a: float = 1.
    recover: str = "ma63"       # or "half_d"


@dataclass
class AssetCfg:
    code: str
    buy_daily: float | object      # scalar, or per-day array aligned to dates
    fee_buy: float = .0005
    fee_redeem: float = .0005
    settle_days: int = 3
    tp1: TP1Cfg | None = None
    tp2: TP2Cfg | None = None
    sl1: SL1Cfg | None = None
    sl2: SL2Cfg | None = None
    reinvest: bool = False
    release_days: int = 10
    tp_reentry_days: int | None = None   # v4: after a TP sell settles, spread the
                                         # proceeds back in over this many trading
                                         # days (only while not in stop state)
    tp_old: bool = False        # legacy R2 four-condition take profit
    sl_old: bool = False        # legacy R3 stop loss (engine externally driven)
    tp1_log: bool = False       # record per-day TP1 diagnostics (percentile,
                                # gain, lock, trigger/block reason)


# Valuation publication frequency -> TP1 observation-window parameters.
# Daily-published factors: 1260 obs ~ 5y; monthly factors: 60 obs ~ 5y.
# min_obs counts REAL observations converted to the required 104 weekly
# readings: daily-published factors use 5 obs per weekly reading -> 520;
# monthly factors use 24 monthly observations directly.
TP1_FREQ = {"erp": dict(window=1260, min_obs=520, obs_per_reading=5),
            "yield": dict(window=1260, min_obs=520, obs_per_reading=5),
            "yield_credit": dict(window=1260, min_obs=520, obs_per_reading=5),
            "us_market_pe_neg": dict(window=60, min_obs=24, obs_per_reading=1)}


def align_valuation(dates, val):
    """Causal alignment to the trading calendar.

    Returns (value, fresh, prior): value is the latest observation usable on
    each day (merge_asof on published+1d); fresh marks the first trading day
    each real observation became visible; prior is the list of raw
    observations strictly before dates[0] -- the warm-up history that keeps
    windowed and full replays on the identical percentile basis. Repeated
    forward-carried values are never marked fresh, so they cannot inflate
    the observation count.
    """
    aligned = pd.merge_asof(pd.DataFrame({"date": dates}), val, on="date")
    obs_idx = np.searchsorted(dates, val.date.to_numpy())
    obs_idx = obs_idx[obs_idx < len(dates)]
    fresh = np.zeros(len(dates), dtype=bool)
    fresh[np.unique(obs_idx)] = True
    prior = val.loc[val.date < dates[0], "v"].to_numpy()
    return aligned.v.to_numpy(), fresh, prior

ASSETS = {
    "csi300": {"code": "110020", "kind": "equity", "val": "erp"},
    "nasdaq100": {"code": "539001", "kind": "equity", "val": "us_market_pe_neg"},
    "sp500": {"code": "017641", "kind": "equity", "val": "us_market_pe_neg"},
    "sp500ew": {"code": "096001", "kind": "equity", "val": "us_market_pe_neg"},
    "gold": {"code": "000218", "kind": "gold", "val": None},
    "policy_bond": {"code": "008844", "kind": "bond", "val": "yield"},
    "short_bond": {"code": "003078", "kind": "bond", "val": "yield_credit"},
    "pure_bond": {"code": "460008", "kind": "bond", "val": "yield"},
    "active_eq_002849": {"code": "002849", "kind": "equity", "val": "erp"},
    "active_eq_002597": {"code": "002597", "kind": "equity", "val": "erp"},
    "active_eq_003026": {"code": "003026", "kind": "equity", "val": "erp"},
    "active_eq_004496": {"code": "004496", "kind": "equity", "val": "erp"},
}
VAL_SLEEVE = {"csi300": "csi", "nasdaq100": "nasdaq", "sp500": "sp500", "sp500ew": "spew",
              "policy_bond": "policy", "short_bond": "short", "pure_bond": "pure",
              "active_eq_002849": "csi", "active_eq_002597": "csi",
              "active_eq_003026": "csi", "active_eq_004496": "csi"}



def _ma(P, i, h):
    if i + 1 < h:
        return None
    return float(P[i - h + 1:i + 1].mean())


def _sigma(P, i, h=60):
    if i + 1 < h + 1:
        return None
    r = P[i - h + 1:i + 1] / P[i - h:i] - 1
    return float(r.std(ddof=1))


def simulate(dates, P, cfg: AssetCfg, val=None, val_fresh=None, rf_daily=None,
             val_hist=None):
    """val: optional array (aligned to dates) of RAW valuation attractiveness
    (e.g. ERP, higher = cheaper), forward-carried between publications.
    val_fresh: optional boolean array marking days when a NEW valuation
    observation became visible (causal: first trading day >= published_at+1d).
    Percentile ranks are computed inside the engine over real observations
    only -- forward-filled repetitions never count as independent samples.
    Ties use the midrank rule: p = (less + 0.5*equal)/n, so a constant series
    is neutral (p=0.5) instead of looking permanently extreme.
    val_hist: optional array of raw valuation observations strictly before
    dates[0] (warm-up). They seed the percentile window so windowed and full
    replays share the identical percentile basis; they never mark fresh
    readings and never trigger rearm counts.
    rf_daily: array of daily risk-free simple returns for the momentum hurdle.

    NaN prices mark non-trading days (fund not yet trading, QDII holiday,
    missing NAV): no order executes, signals stay inactive, the unspent daily
    amount is kept in the sleeve cash reserve (NOT redeployed later, same
    convention as portfolio_v3.replay_portfolio). Positions are valued at the
    last observed price (0 before the first observation)."""
    n = len(P)
    P = np.asarray(P, dtype=float)
    rf = np.zeros(n) if rf_daily is None else np.asarray(rf_daily, dtype=float)
    vp = None if val is None else np.asarray(val, dtype=float)
    vf = (np.zeros(n, dtype=bool) if val_fresh is None
          else np.asarray(val_fresh, dtype=bool))
    lots = []            # (qty, cost)
    cash_reserve = 0.
    pending = []         # (settle_idx, amount) — SL proceeds
    tp_pending = []      # (settle_idx, amount) — TP proceeds awaiting re-entry
    tp_schedules = []    # [start_idx, remaining, days_left]
    tp1_lock = False; tp1_rearm_count = 0
    tp1_log = [] if cfg.tp1_log else None
    # TP1 valuation observation state: real observations only (day, value).
    # Warm-up observations get day=-1 so they seed the window but are never
    # treated as fresh readings.
    if vp is not None:
        in_days = np.flatnonzero(vf & np.isfinite(vp))
        prior = ([] if val_hist is None
                 else [v for v in np.asarray(val_hist, dtype=float) if np.isfinite(v)])
        val_days = np.concatenate([np.full(len(prior), -1), in_days])
        val_vals = np.concatenate([np.asarray(prior, dtype=float), vp[in_days]])
    else:
        val_days = None
        val_vals = None
    tp1_read_count = 0   # fresh valuation observations seen since lock
    armed = False; peak = -np.inf
    # TP2 re-arm state: remember the last completed trailing peak and whether
    # the remaining position was profitable on the previous fresh observation.
    tp2_last_peak = -np.inf
    tp2_prev_gain_positive = False
    stop = False; sl_count = 0; rec_count = 0; event_open = False
    release_left = 0.; release_days_left = 0
    events = []
    wealth = []; cash_track = []
    prev_fresh = -1
    last_px = np.nan
    for i in range(n):
        px = P[i]
        tradable = np.isfinite(px)
        if tradable:
            last_px = px
        mark = last_px if np.isfinite(last_px) else 0.
        # settle redemptions
        due = sum(a for j, a in pending if j <= i)
        cash_reserve += due
        pending = [(j, a) for j, a in pending if j > i]
        if cfg.reinvest and not stop and due > 0:
            release_left += due
            release_days_left = max(release_days_left, cfg.release_days)
        for j, amt in [x for x in tp_pending if x[0] <= i]:
            if cfg.tp_reentry_days:
                tp_schedules.append([j, amt, cfg.tp_reentry_days])
            else:
                cash_reserve += amt
        tp_pending = [x for x in tp_pending if x[0] > i]
        qty = sum(q for q, _ in lots); cost = sum(c for _, c in lots)
        if cfg.tp2 and qty <= 1e-12:
            # A fully closed position starts a new TP2 episode.
            armed = False; peak = -np.inf
            tp2_last_peak = -np.inf; tp2_prev_gain_positive = False
        value = qty * mark
        j = i - 1
        signal_px = P[j] if j >= 0 else np.nan
        fresh = tradable and j >= 0 and np.isfinite(signal_px) and j != prev_fresh
        gain = qty * signal_px / cost - 1 if cost > 0 and np.isfinite(signal_px) else 0.
        scale = 1.
        sold_today = False
        # ---- stops ----
        if cfg.sl1 or cfg.sl2:
            sig = None
            H = cfg.sl1.H if cfg.sl1 else 63
            ma_h = _ma(P, j, H)
            ma63 = _ma(P, j, 63)
            if cfg.sl1:
                m_h = P[j] / P[j - H] - float(np.prod(1 + rf[j - H + 1:j + 1])) if j >= H else None
                cond = ma_h is not None and m_h is not None and signal_px < ma_h and m_h < 0
                sig = cond
                recover_ok = ma_h is not None and signal_px >= ma_h
            else:
                h_peak = float(np.nanmax(P[:j + 1])) if np.isfinite(P[:j + 1]).any() else np.nan
                D = 1 - signal_px / h_peak
                s60 = _sigma(P, j)
                if cfg.sl2.k is not None:
                    thr = max(cfg.sl2.d_floor, cfg.sl2.k * (s60 or np.inf) * np.sqrt(20))
                else:
                    thr = cfg.sl2.d_fixed
                m63 = P[j] / P[j - 63] - float(np.prod(1 + rf[j - 63 + 1:j + 1])) if j >= 63 else None
                cond = s60 is not None and m63 is not None and D >= thr and m63 < 0
                sig = cond
                if cfg.sl2.recover == "ma63":
                    recover_ok = ma63 is not None and signal_px >= ma63
                else:
                    thr_r = thr / 2
                    recover_ok = D <= thr_r
            sl_cfg = cfg.sl1 or cfg.sl2
            if fresh and not stop:
                sl_count = sl_count + 1 if sig else 0
                if sl_count >= sl_cfg.c and qty > 0 and not event_open:
                    take = qty * sl_cfg.f
                    proceeds = take * P[i] * (1 - cfg.fee_redeem)
                    lots = fifo_redeem(lots, take)
                    pending.append((i + cfg.settle_days, proceeds))
                    events.append((i, "SL_SELL", take * P[i], gain))
                    stop = True; rec_count = 0; event_open = True
                    sold_today = True
            elif fresh and stop:
                rec_count = rec_count + 1 if recover_ok else 0
                if rec_count >= sl_cfg.r:
                    stop = False; sl_count = 0; event_open = False
                    events.append((i, "SL_RECOVER", 0., gain))
                    if cfg.reinvest and cash_reserve > 1e-8:
                        release_left = cash_reserve; release_days_left = cfg.release_days
            scale = sl_cfg.a if stop else 1.
        # ---- TP1 valuation state: updates on every fresh day (even when the
        # position is unprofitable) so rearm readings stay consecutive ----
        tp1_trigger = False
        if cfg.tp1 and fresh and val_days is not None and len(val_days):
            ptr = int(np.searchsorted(val_days, j, "right"))
            if ptr > 0:
                v_now = float(val_vals[ptr - 1])
                hist = val_vals[max(0, ptr - 1 - cfg.tp1.window):ptr - 1]
                hist = hist[np.isfinite(hist)]
                if len(hist) >= cfg.tp1.min_obs:
                    p_now = (float((hist < v_now).sum())
                             + 0.5 * float((hist == v_now).sum())) / len(hist)
                    new_obs = val_days[ptr - 1] == j
                    if tp1_log is not None:
                        tp1_log.append({"i": i, "j": j, "v": v_now, "p": p_now,
                                        "hist_n": int(len(hist)),
                                        "locked": bool(tp1_lock),
                                        "gain": float(gain),
                                        "new_obs": bool(new_obs)})
                    if tp1_lock:
                        if new_obs:
                            tp1_read_count += 1
                            if tp1_read_count % cfg.tp1.obs_per_reading == 0:
                                if p_now >= cfg.tp1.q + cfg.tp1.rearm_margin:
                                    tp1_rearm_count += 1
                                    if tp1_rearm_count >= cfg.tp1.rearm_weeks:
                                        tp1_lock = False
                                        tp1_rearm_count = 0; tp1_read_count = 0
                                else:
                                    tp1_rearm_count = 0  # must be consecutive
                    elif p_now <= cfg.tp1.q:  # attractiveness pct: low = expensive
                        tp1_trigger = True
                elif tp1_log is not None:
                    tp1_log.append({"i": i, "j": j, "v": v_now, "p": None,
                                    "hist_n": int(len(hist)),
                                    "locked": bool(tp1_lock),
                                    "gain": float(gain), "new_obs": False,
                                    "block": "warmup_min_obs"})
        # ---- take profits (only when not in stop and profitable) ----
        if fresh and not stop and qty > 0 and gain > 0:
            sell_frac = 0.; tp_kind = None
            if tp1_trigger:
                sell_frac = max(sell_frac, cfg.tp1.f); tp_kind = "TP1"
                tp1_lock = True; tp1_rearm_count = 0; tp1_read_count = 0
            if cfg.tp2 and tradable:
                if not armed:
                    first_arm = (not np.isfinite(tp2_last_peak) and gain >= cfg.tp2.g0)
                    higher_peak_rearm = (np.isfinite(tp2_last_peak)
                                         and signal_px > tp2_last_peak + 1e-12
                                         and gain >= cfg.tp2.g0)
                    profit_recovery_rearm = (np.isfinite(tp2_last_peak)
                                             and not tp2_prev_gain_positive and gain > 0)
                    if first_arm or higher_peak_rearm or profit_recovery_rearm:
                        armed = True; peak = signal_px
                if armed:
                    peak = max(peak, signal_px)
                    dd = 1 - signal_px / peak
                    ma63 = _ma(P, j, 63)
                    if cfg.tp2.k is not None:
                        s60 = _sigma(P, j)
                        thr = max(cfg.tp2.d_min, cfg.tp2.k * (s60 or np.inf) * np.sqrt(20))
                    else:
                        thr = cfg.tp2.d
                    ok_trend = (ma63 is not None and signal_px < ma63) if cfg.tp2.trend_confirm else True
                    if dd >= thr and ok_trend:
                        sell_frac = max(sell_frac, cfg.tp2.f)
                        tp_kind = "TP2" if tp_kind is None else "TP1+TP2"
                        tp2_last_peak = max(tp2_last_peak, peak)
                        armed = False; peak = -np.inf
            if sell_frac > 0 and tradable:
                take = qty * sell_frac
                proceeds = take * px * (1 - cfg.fee_redeem)
                lots = fifo_redeem(lots, take)
                tp_pending.append((i + cfg.settle_days, proceeds))
                events.append((i, "TP_SELL_" + tp_kind, take * px, gain))
                sold_today = True
        # Update the profit-state transition only on fresh observations. A
        # same-drawdown partial sale cannot re-arm merely because gain remains
        # above g0; re-arm requires a new high above the previous TP2 peak or
        # a complete non-profitable -> profitable transition.
        if cfg.tp2 and fresh and qty > 0:
            tp2_prev_gain_positive = gain > 0
        # ---- daily buy ----
        daily_amt = (cfg.buy_daily[i] if isinstance(cfg.buy_daily, np.ndarray)
                     else cfg.buy_daily)
        buy = 0. if sold_today else daily_amt * scale
        cash_reserve += daily_amt - buy  # uninvested external flow remains an asset
        if tradable and not stop and not sold_today and release_days_left > 0:
            extra = release_left / release_days_left
            usable = min(extra, cash_reserve)
            buy += usable
            cash_reserve -= usable; release_left -= usable; release_days_left -= 1
        # TP re-entry schedules: spread settled TP proceeds back in over K days
        # (paused while in stop state or on non-trading days)
        if tradable and not stop and not sold_today:
            for sch in tp_schedules:
                if sch[0] <= i and sch[2] > 0 and sch[1] > 1e-10:
                    chunk = sch[1] / sch[2]
                    buy += chunk
                    sch[1] -= chunk; sch[2] -= 1
            tp_schedules[:] = [s for s in tp_schedules if s[2] > 0 and s[1] > 1e-10]
        if buy > 1e-10:
            if tradable:
                lots.append((buy * (1 - cfg.fee_buy) / px, buy))
            else:
                # fund not trading this day: keep the money in sleeve cash
                # (not redeployed later; same convention as portfolio_v3)
                cash_reserve += buy
        if fresh:
            prev_fresh = j
        qty = sum(q for q, _ in lots)
        wealth.append(qty * mark + cash_reserve + sum(a for _, a in pending)
                      + sum(a for _, a in tp_pending) + sum(s[1] for s in tp_schedules))
        cash_track.append(cash_reserve + sum(a for _, a in pending)
                          + sum(a for _, a in tp_pending) + sum(s[1] for s in tp_schedules))
    return {
        "wealth": np.asarray(wealth), "cash": np.asarray(cash_track),
        "events": [(int(i), k, float(a), float(g)) for i, k, a, g in events],
        "tp1_log": tp1_log,
    }


def perf_stats(dates, wealth, buy_daily, rf_annual=0.0):
    w = np.asarray(wealth, dtype=float)
    days = pd.DatetimeIndex(dates)
    n = len(w)
    flows = np.full(n, buy_daily)
    years = (days - days[0]).days / 365.2425
    unit = 1.; prev = 0.; peak = 1.; mdd = 0.
    twr_units = []
    for i in range(n):
        unit *= w[i] / (prev + flows[i]) if prev + flows[i] > 0 else 1.
        prev = w[i]; peak = max(peak, unit); mdd = max(mdd, 1 - unit / peak)
        twr_units.append(unit)
    twr = float(unit ** (1 / years[-1]) - 1) if years[-1] > 0 else np.nan
    # XIRR on external flows
    from scipy.optimize import brentq
    def f(r):
        return float(w[-1] / (1 + r) ** years[-1] - np.sum(flows / (1 + r) ** years))
    try:
        xirr = float(brentq(f, -.999, 100.))
    except (ValueError, ZeroDivisionError):
        xirr = np.nan
    return {"twr_cagr": twr, "xirr": xirr, "mdd": float(mdd),
            "final": float(w[-1]), "invested": float(flows.sum()),
            "calmar": twr / mdd if mdd > 0 else np.nan,
            "units": np.asarray(twr_units)}
