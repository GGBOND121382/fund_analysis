"""Final executable investment system (V3-V7 consolidated).

Frozen plan: fixed 305 CNY/day core + 400 CNY/day new money (705 total;
2026-12 core-satellite revision, see reports/final_revision/REPORT.md).
The ONLY active trading rule is a valuation-anchored partial take-profit on
the CSI300 sleeve (110020). Every parameter is inherited from prior
experiments or is a standard economic threshold; nothing is curve-fit here.

Rule rationale (evidence base, see reports/final/REPORT.md):
- Extreme valuation: trailing-5y ERP percentile <= -0.8 (bottom decile of
  cheapness = top-decile expensiveness). Decile is a standard economic
  threshold; on 2018-2026 data it fires only in the 2020-12..2021-03 bubble.
- Profit gate >= +10%: take-profit requires profit (V4 TP2 winner g0=0.10).
- Partial sell 25%: keeps rebound exposure (V4 TP2 winner f=0.25; V6 exit
  attribution showed full exits destroy value).
- Scheduled re-entry over 10 sessions: solves give-back-then-miss-rebound
  (V4 H4: scheduled re-entry beats parking cash; csi300 tp_reentry_days=10).
- Re-arm hysteresis at -0.6: no repeated selling while valuation stays
  extreme; re-arms only after a 10pp normalization band.
- NO stop-loss: all V4-V6 evidence (depth->forward-return mean reversion,
  TSMOM gates, event attribution) rejects stop-loss boundaries for CSI300.
  Deep drawdowns raise a WARNING for manual review instead.
- Daily buy continues through everything (fixed plan is never interrupted).

Decisions use yesterday's signal and yesterday's marks; execution at today's
observed NAV. Total-return proxy, not share-level accounting.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

# ---- frozen final plan (CNY per trading day) ----
# FIXED305 core: CSI300 100 / NASDAQ100 45 / S&P500 10 / S&P500EW 50 / gold 100.
FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
# New money (2026-12 revision, core-satellite):
# - Active equity 200 = 4 x 50, capped at/below the broad-index total (205).
#   All four beat CSI300 on 3y rolling excess (hit 68%-100%) and each reduces
#   portfolio MDD marginally; equal weights, no evidence to differentiate.
# - Bonds 200 = policy-bank 75 / short bond 75 / active pure bond 50:
#   negative equity correlation (-0.14..-0.21), three distinct managers; the
#   active pure bond gets less for its higher historical drawdown (3.1%).
NEW_MONEY = {"008844": 75.0, "003078": 75.0, "460008": 50.0,
             "002849": 50.0, "002597": 50.0, "003026": 50.0, "004496": 50.0}
FINAL_PLAN = {**FIXED305, **NEW_MONEY}  # 705 CNY/day total
CSI300_CODE = "110020"

WARNING_DRAWDOWN = 0.15  # manual-review alert on sleeve drawdown; never auto-sells


@dataclass
class TakeProfitCfg:
    score_threshold: float = -0.8   # trailing-5y ERP percentile (cheapness), top-decile expensive
    rearm_threshold: float = -0.6   # hysteresis band: re-arm after 10pp normalization
    gain_min: float = 0.10          # take-profit only with >=10% position gain
    sell_frac: float = 0.25         # partial sell, keeps rebound exposure
    reentry_days: int = 10          # scheduled re-entry of proceeds
    fee_buy: float = 0.0005
    fee_redeem: float = 0.0005
    cap: float = np.inf             # static scenario cap on the daily buy


def replay_csi300(dates, P, score, daily_buy, cfg: TakeProfitCfg | None = None):
    """Single-sleeve replay of the fixed daily buy + valuation take-profit.

    dates: DatetimeIndex; P: execution NAV array (NaN = not tradable that day);
    score: causal valuation attractiveness in [-1,1] (NaN = unavailable);
    daily_buy: scalar or array aligned to dates.
    Decisions at day i use index j=i-1 (signal and marks); execution at P[i].
    Returns dict(wealth, events, buys, unit, drawdown, warnings).
    """
    cfg = cfg or TakeProfitCfg()
    n = len(dates)
    P = np.asarray(P, float)
    score = np.asarray(score, float)
    buys_amt = np.full(n, float(daily_buy)) if np.isscalar(daily_buy) else np.asarray(daily_buy, float)
    lots = []          # (qty, cost)
    cash = 0.
    locked = False
    reentry_left = 0.
    reentry_days_left = 0
    wealth, unit_hist, dd_hist, events, warnings, exec_buys = [], [], [], [], [], []
    unit = peak = 1.
    prev = 0.
    for i in range(n):
        j = i - 1
        qty = sum(q for q, _ in lots)
        cost = sum(c for _, c in lots)
        # ---- take-profit decision on yesterday's information ----
        sell_amt = 0.
        if (not locked) and j >= 0 and np.isfinite(P[j]) and np.isfinite(score[j]) and qty > 0:
            gain = qty * P[j] / cost - 1. if cost > 0 else 0.
            if score[j] <= cfg.score_threshold and gain >= cfg.gain_min:
                sell_amt = cfg.sell_frac * qty * (P[i] if np.isfinite(P[i]) else P[j])
                locked = True
        elif locked and j >= 0 and np.isfinite(score[j]) and score[j] >= cfg.rearm_threshold:
            locked = False
        # ---- executions at today's NAV ----
        if sell_amt > 0 and np.isfinite(P[i]):
            qty_sell = sell_amt / P[i]
            left = qty_sell
            newlots = []
            for q, c in lots:  # FIFO
                take = min(q, left)
                if take > 0:
                    left -= take
                    if q - take > 1e-15:
                        newlots.append((q - take, c * (q - take) / q))
                else:
                    newlots.append((q, c))
            lots = newlots
            proceeds = sell_amt * (1 - cfg.fee_redeem)
            cash += proceeds
            reentry_left += proceeds
            reentry_days_left = cfg.reentry_days
            events.append({"date": dates[i], "kind": "TP_SELL", "amount": sell_amt,
                           "score": float(score[j]), "gain": float(gain)})
        cash += buys_amt[i]  # external inflow
        planned = buys_amt[i] + (reentry_left / reentry_days_left if reentry_days_left > 0 else 0.)
        exec_amt = min(planned, cfg.cap, cash)
        if exec_amt > 1e-10 and np.isfinite(P[i]):
            cash -= exec_amt
            lots.append((exec_amt * (1 - cfg.fee_buy) / P[i], exec_amt))
            re_used = max(0., exec_amt - buys_amt[i])
            reentry_left = max(0., reentry_left - min(re_used, reentry_left))
            if reentry_days_left > 0:
                reentry_days_left -= 1
            exec_buys.append(exec_amt)
        else:
            exec_buys.append(0.)
        # ---- marks ----
        qty = sum(q for q, _ in lots)
        mark = P[i] if np.isfinite(P[i]) else (P[j] if j >= 0 and np.isfinite(P[j]) else np.nan)
        total = qty * mark + cash if np.isfinite(mark) else prev + buys_amt[i]
        unit *= total / (prev + buys_amt[i]) if prev + buys_amt[i] > 0 else 1.
        peak = max(peak, unit)
        prev = total
        wealth.append(total)
        unit_hist.append(unit)
        dd_hist.append(1 - unit / peak)
        if dd_hist[-1] >= WARNING_DRAWDOWN:
            warnings.append({"date": dates[i], "kind": "DD_WARNING", "drawdown": dd_hist[-1]})
    invested = float(buys_amt.sum())
    return {"wealth": np.asarray(wealth), "unit": np.asarray(unit_hist),
            "drawdown": np.asarray(dd_hist), "events": events, "warnings": warnings,
            "buys": np.asarray(exec_buys), "flows": np.asarray(buys_amt),
            "invested": invested,
            "final": float(prev), "locked_end": locked}


def summarize(result, dates):
    yrs = (dates[-1] - dates[0]).days / 365.2425
    twr = float(result["unit"][-1] ** (1 / yrs) - 1)
    mdd = float(np.max(result["drawdown"]))
    from scipy.optimize import brentq
    t = np.asarray((dates - dates[0]).days) / 365.2425
    flows = np.asarray(result["flows"])  # external cash inflows
    try:
        xirr = float(brentq(lambda r: result["final"] / (1 + r) ** t[-1]
                            - np.sum(flows / (1 + r) ** t), -.999, 100.))
    except Exception:
        xirr = np.nan
    return {"twr_cagr": twr, "mdd": mdd, "xirr": xirr,
            "final": result["final"], "invested": result["invested"],
            "n_tp_sells": len(result["events"]), "n_warnings": len(result["warnings"])}
