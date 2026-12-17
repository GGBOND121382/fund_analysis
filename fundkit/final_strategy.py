"""Final executable investment system (V3-V7 consolidated).

Frozen plan: fixed 305 CNY/day core + 1195 CNY/day new money (1500
total; original allocation retained by the 2026-12 joint optimization, see
reports/joint_grid/REPORT.md). The active CSI300-sleeve rule is now the V4
SL1 fast-recovery trend stop (S2): it is the only timing rule with
consistently non-negative evidence across the sleeve long history (TWR
+0.54pp, MDD -4.8pp) and every joint-grid window (never worse, small
positive). The valuation take-profit (S1) is DEMOTED to a warning-only
input: it never triggered after 2021-08 and its long-history effect is
slightly negative; S3 (S1+S2) is strictly worse than S2 alone.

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
# New money (final, 2026-12 joint optimization): original 1500/day plan.
# The 705 core-satellite revision is SUPERSEDED: the 641-config joint grid
# (reports/joint_grid/) found configs dominating it, and the improvement of
# the act500-600/bond800-900 superweight family over this plan is robust in
# direction but thin in the longest window (Sortino +0.03) while tripling
# active-equity concentration -> not substantial enough per the task's
# materiality rule, so the original allocation is retained.
# Optional upgrades are documented in reports/joint_grid/REPORT.md.
NEW_MONEY = {"008844": 260.0, "003078": 260.0, "460008": 225.0,
             "002849": 112.5, "002597": 112.5, "003026": 112.5, "004496": 112.5}
FINAL_PLAN = {**FIXED305, **NEW_MONEY}  # 1500 CNY/day total
CSI300_CODE = "110020"

WARNING_DRAWDOWN = 0.15  # manual-review alert on sleeve drawdown; never auto-sells

# Active CSI300 rule (final): S2 = V4 SL1 fast-recovery trend stop.
CSI300_STRATEGY = "S0"  # V8: S2 research only until revalidated
from fundkit.timing_v3 import SL1Cfg as _SL1Cfg  # noqa: E402
SL1_V4 = _SL1Cfg(H=252, c=1, f=0.25, r=1, a=1.0)
SL1_SETTLE_DAYS = 3       # scenario assumption (real settlement unverifiable)
SL1_RELEASE_DAYS = 20     # V4 H1: fast scheduled re-entry after recovery
# S1 (valuation TP) remains available below for reference/backtests but is
# NOT part of the executable plan; its ERP reading is a manual warning only.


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


# ---------------------------------------------------------------------------
# S3: combined valuation take-profit (S1) + SL1 trend stop (S2) replay.
# S1 is the frozen replay_csi300 algorithm above; S2 is the frozen V4 SL1
# variant (H=252 c=1 f=.25 r=1 a=1, reinvest, release 20d) whose reference
# implementation is fundkit/timing_v3.simulate. replay_csi300_combo merges the
# two state machines with explicit conflict rules; with only one rule enabled
# it reproduces the corresponding reference implementation exactly (pinned by
# tests in tests/test_joint_timing.py).
#
# Conflict rules (documented per task spec):
#  1. SL has priority: if an SL sell triggers on day i, the TP evaluation is
#     skipped that day -> never two sells the same day.
#  2. During stop no TP sell can trigger (TP requires not-stop). The TP
#     locked/rearm bookkeeping keeps reading the score so the hysteresis state
#     stays current.
#  3. TP re-entry schedule pauses during stop and resumes on recovery
#     (timing_v3 tp_reentry convention); SL release starts after recovery and
#     draws from the shared cash bucket.
#  4. Recovery and a TP trigger may coincide on the same day (recovery is not
#     a sell); SL proceeds always settle after settle_days before use.
# ---------------------------------------------------------------------------
from fundkit.timing_v3 import SL1Cfg  # noqa: E402  (frozen V4 config dataclass)


def _ma(P, i, h):
    if i + 1 < h:
        return None
    return float(P[i - h + 1:i + 1].mean())


def replay_csi300_combo(dates, P, score, daily_buy,
                        tp_cfg: TakeProfitCfg | None = None,
                        sl1_cfg: SL1Cfg | None = None,
                        settle_days: int = 3, release_days: int = 20,
                        reinvest: bool = True, rf_daily=None, execution_cfg=None):
    """Combined single-sleeve replay (S0/S1/S2/S3).

    With tp_cfg=None and sl1_cfg=None this is the static sleeve (S0).
    With tp_cfg only: identical to replay_csi300 (S1).
    With sl1_cfg only: identical to timing_v3.simulate SL1 (S2).
    With both: S3 with the conflict rules documented above.

    daily_buy: scalar or array aligned to dates. Decisions at day i use index
    j=i-1; executions at P[i]. Fees/cap come from tp_cfg (S1 frozen source);
    for S2/S3 pass the same fee/cap values to stay comparable.
    """
    execution = execution_cfg or tp_cfg or TakeProfitCfg()
    fee_buy, fee_redeem, cap = execution.fee_buy, execution.fee_redeem, execution.cap
    n = len(dates)
    P = np.asarray(P, float)
    score = np.asarray(score, float)
    buys_amt = np.full(n, float(daily_buy)) if np.isscalar(daily_buy) else np.asarray(daily_buy, float)
    if sl1_cfg is not None and rf_daily is None:
        raise ValueError("SL1 requires explicit causal risk-free series")
    rf = np.zeros(n) if rf_daily is None else np.asarray(rf_daily, dtype=float)
    if rf.shape != (n,) or not np.isfinite(rf).all() or np.any(rf <= -1):
        raise ValueError("invalid risk-free series")
    last_mark = np.nan
    lots = []                 # (qty, cost)
    cash = 0.                 # single shared cash bucket (both parents' convention)
    pending = []              # (settle_idx, amount) SL proceeds in transit
    # TP state (S1 frozen)
    locked = False
    reentry_left = 0.
    reentry_days_left = 0
    # SL state (V4 SL1 frozen)
    stop = False
    sl_count = 0
    rec_count = 0
    event_open = False
    release_left = 0.
    release_days_left = 0
    prev_fresh = -1
    wealth, unit_hist, dd_hist, events, warnings, exec_buys = [], [], [], [], [], []
    cash_hist = []
    unit = peak = 1.
    prev = 0.
    for i in range(n):
        j = i - 1
        tradable = np.isfinite(P[i])
        # ---- settle SL proceeds (cannot be used before arrival) ----
        due = sum(a for jj, a in pending if jj <= i)
        cash += due
        pending = [(jj, a) for jj, a in pending if jj > i]
        if reinvest and not stop and due > 0:
            release_left += due
            release_days_left = max(release_days_left, release_days)
        qty = sum(q for q, _ in lots)
        cost = sum(c for _, c in lots)
        gain = qty * P[j] / cost - 1. if (j >= 0 and cost > 0 and np.isfinite(P[j])) else 0.
        # ---- SL1 decision (priority over TP; timing_v3 semantics) ----
        sl_sell = 0.
        fresh = tradable and j >= 0 and np.isfinite(P[j]) and j != prev_fresh
        if sl1_cfg is not None:
            ma_h = _ma(P, j, sl1_cfg.H)
            m_h = (P[j] / P[j - sl1_cfg.H] - np.prod(1 + rf[j - sl1_cfg.H + 1:j + 1])) if j >= sl1_cfg.H else None
            cond = (ma_h is not None and m_h is not None
                    and P[j] < ma_h and m_h < 0)
            recover_ok = ma_h is not None and P[j] >= ma_h
            if fresh and not stop:
                sl_count = sl_count + 1 if cond else 0
                if sl_count >= sl1_cfg.c and qty > 0 and not event_open:
                    sl_sell = sl1_cfg.f * qty * P[i]
                    stop = True
                    rec_count = 0
                    event_open = True
            elif fresh and stop:
                rec_count = rec_count + 1 if recover_ok else 0
                if rec_count >= sl1_cfg.r:
                    stop = False
                    sl_count = 0
                    event_open = False
                    events.append({"date": dates[i], "kind": "SL_RECOVER",
                                   "amount": 0., "gain": float(gain)})
                    if reinvest and cash > 1e-8:
                        release_left = cash
                        release_days_left = release_days
        # ---- TP decision (S1 frozen; skipped on SL-sell day and during stop) ----
        tp_sell = 0.
        tp_arm = False
        if tp_cfg is not None:
            if (not locked) and not stop and sl_sell <= 0 and j >= 0 \
                    and np.isfinite(P[j]) and np.isfinite(score[j]) and qty > 0:
                if score[j] <= tp_cfg.score_threshold and gain >= tp_cfg.gain_min:
                    tp_sell = tp_cfg.sell_frac * qty * P[i]
                    tp_arm = True  # lock only upon execution (no fill, no lock)
            elif locked and j >= 0 and np.isfinite(score[j]) and score[j] >= tp_cfg.rearm_threshold:
                locked = False
        # ---- executions at today's NAV ----
        if sl_sell > 0 and tradable:
            take = sl1_cfg.f * qty
            ratio = take / qty
            lots = [(q - q * ratio, c * (1 - ratio)) for q, c in lots if q - q * ratio > 1e-15]
            proceeds = take * P[i] * (1 - fee_redeem)
            pending.append((i + settle_days, proceeds))
            events.append({"date": dates[i], "kind": "SL_SELL",
                           "amount": float(take * P[i]), "gain": float(gain)})
        if tp_sell > 0 and tradable:
            locked = locked or tp_arm
            qty_sell = tp_sell / P[i]
            left = qty_sell
            newlots = []
            for q, c in lots:  # FIFO (S1 frozen accounting)
                tk = min(q, left)
                if tk > 0:
                    left -= tk
                    if q - tk > 1e-15:
                        newlots.append((q - tk, c * (q - tk) / q))
                else:
                    newlots.append((q, c))
            lots = newlots
            proceeds = tp_sell * (1 - fee_redeem)
            cash += proceeds
            reentry_left += proceeds
            reentry_days_left = tp_cfg.reentry_days
            events.append({"date": dates[i], "kind": "TP_SELL", "amount": tp_sell,
                           "score": float(score[j]), "gain": float(gain)})
        # ---- daily buy + re-entries ----
        scale = (sl1_cfg.a if (sl1_cfg is not None and stop) else 1.)
        daily_exec = buys_amt[i] * scale
        cash += buys_amt[i] - daily_exec   # withheld part stays in the bucket
        cash += daily_exec                 # external inflow (single bucket)
        tp_chunk = 0.
        if tp_cfg is not None and reentry_days_left > 0 and not stop:
            tp_chunk = reentry_left / reentry_days_left
        sl_chunk = 0.
        if tradable and not stop and release_days_left > 0 and sl_sell <= 0 and tp_sell <= 0:
            sl_chunk = min(release_left / release_days_left, cash)
        planned = 0. if (sl_sell > 0 or tp_sell > 0) else daily_exec + tp_chunk + sl_chunk
        exec_amt = min(planned, cap, cash)
        if exec_amt > 1e-10 and tradable:
            cash -= exec_amt
            lots.append((exec_amt * (1 - fee_buy) / P[i], exec_amt))
            # allocate spend: daily first, then TP re-entry, then SL release
            re_used = max(0., exec_amt - daily_exec)
            tp_used = min(re_used, tp_chunk, reentry_left)
            sl_used = min(max(0., re_used - tp_used), sl_chunk, release_left)
            reentry_left -= tp_used
            release_left -= sl_used
            if tp_chunk > 0 and tp_used >= tp_chunk - 1e-9:
                reentry_days_left -= 1
            if sl_chunk > 0 and sl_used >= sl_chunk - 1e-9:
                release_days_left -= 1
            exec_buys.append(exec_amt)
        else:
            exec_buys.append(0.)
        if fresh:
            prev_fresh = j
        # ---- marks ----
        qty = sum(q for q, _ in lots)
        if tradable:
            last_mark = P[i]
        mark = last_mark
        cash_hist.append(cash + sum(a for _, a in pending))
        total = qty * mark + cash + sum(a for _, a in pending) if np.isfinite(mark) \
            else prev + buys_amt[i]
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
            "cash": np.asarray(cash_hist),
            "invested": invested, "final": float(prev), "locked_end": locked,
            "stop_end": stop}


# ---------------------------------------------------------------------------
# Daily-signal stepper: single-day transition of the combined machine, used by
# scripts/daily_signal.py. Mirrors replay_csi300_combo's loop body exactly so
# that stepping day-by-day reproduces the batch replay (pinned by tests).
# ---------------------------------------------------------------------------

def combo_initial_state():
    return {"lots": [], "cash": 0., "pending": [], "locked": False,
            "reentry_left": 0., "reentry_days_left": 0,
            "stop": False, "sl_count": 0, "rec_count": 0, "event_open": False,
            "release_left": 0., "release_days_left": 0,
            "prev_fresh": None, "hist": [], "prev_total": 0.,
            "unit": 1., "peak": 1., "date": None}


def combo_step(state, date, P_i, P_j, score_j, daily_buy,
               tp_cfg=None, sl1_cfg=None, settle_days=3, release_days=20,
               reinvest=True, rf_window=None, execution_cfg=None):
    """Advance one session. P_i: today's NAV (NaN if untradable); P_j,
    score_j: yesterday's NAV and valuation score. Returns (advice, state).
    advice carries orders and reasons; state is updated in place-compatible
    (a new dict is returned; the input is not mutated).
    """
    execution = execution_cfg or tp_cfg or TakeProfitCfg()
    fee_buy, fee_redeem, cap = execution.fee_buy, execution.fee_redeem, execution.cap
    if state.get("date") is not None and pd.Timestamp(date) <= pd.Timestamp(state["date"]):
        raise ValueError("state must advance strictly; CLI handles cached same-day advice")
    if sl1_cfg is not None and rf_window is None:
        raise ValueError("SL1 requires explicit causal risk-free window")
    s = {k: (list(v) if isinstance(v, list) else v) for k, v in state.items()}
    s["lots"] = [list(l) for l in state["lots"]]
    s["pending"] = [list(p) for p in state["pending"]]
    tradable = np.isfinite(P_i)
    # settle SL proceeds due today
    # Research scenario: settlement counted in observed calendar sessions, not calendar days.
    session = s.get("session", -1) + 1
    if any(not isinstance(d, int) for d, _ in s["pending"]):
        raise ValueError("legacy state: restart shadow replay with a new state file")
    due = sum(a for d, a in s["pending"] if d <= session)
    s["cash"] += due
    s["pending"] = [[d, a] for d, a in s["pending"] if d > session]
    s["session"] = session
    if reinvest and not s["stop"] and due > 0:
        s["release_left"] += due
        s["release_days_left"] = max(s["release_days_left"], release_days)
    qty = sum(q for q, _ in s["lots"])
    cost = sum(c for _, c in s["lots"])
    gain = qty * P_j / cost - 1. if (cost > 0 and np.isfinite(P_j)) else 0.
    hist = list(s["hist"])  # calendar-aligned recent prices (incl. NaN)
    # SL1 decision (priority)
    advice = {"date": str(date), "buy": 0., "sell": 0., "sell_kind": None,
              "release": 0., "reasons": [], "warning": None, "stop": s["stop"]}
    sl_sell = 0.
    fresh = tradable and np.isfinite(P_j) and s.get("_last_signal_date") != str(date)
    if sl1_cfg is not None:
        H = sl1_cfg.H
        w = hist[-H:] if len(hist) >= H else None
        ma_h = float(np.mean(w)) if w is not None else None
        rfw = np.asarray(rf_window, dtype=float)
        if rfw.ndim != 1 or not np.isfinite(rfw).all() or np.any(rfw <= -1):
            raise ValueError("invalid risk-free window")
        m_h = (P_j / hist[-H - 1] - np.prod(1 + rfw[-H:])) if len(hist) >= H + 1 and len(rfw) >= H else None
        cond = (ma_h is not None and m_h is not None
                and np.isfinite(ma_h) and np.isfinite(m_h)
                and P_j < ma_h and m_h < 0)
        recover_ok = ma_h is not None and np.isfinite(ma_h) and P_j >= ma_h
        if fresh and not s["stop"]:
            s["sl_count"] = s["sl_count"] + 1 if cond else 0
            if s["sl_count"] >= sl1_cfg.c and qty > 0 and not s["event_open"]:
                sl_sell = sl1_cfg.f * qty * P_i
                s["stop"] = True
                s["rec_count"] = 0
                s["event_open"] = True
        elif fresh and s["stop"]:
            s["rec_count"] = s["rec_count"] + 1 if recover_ok else 0
            if s["rec_count"] >= sl1_cfg.r:
                s["stop"] = False
                s["sl_count"] = 0
                s["event_open"] = False
                advice["reasons"].append("SL_RECOVER")
                if reinvest and s["cash"] > 1e-8:
                    s["release_left"] = s["cash"]
                    s["release_days_left"] = release_days
    # TP decision (skipped on SL-sell day and during stop)
    tp_sell = 0.
    tp_arm = False
    if tp_cfg is not None:
        if (not s["locked"]) and not s["stop"] and sl_sell <= 0 \
                and np.isfinite(P_j) and np.isfinite(score_j) and qty > 0:
            if score_j <= tp_cfg.score_threshold and gain >= tp_cfg.gain_min:
                tp_sell = tp_cfg.sell_frac * qty * P_i
                tp_arm = True
                advice["reasons"].append(
                    f"TP trigger: score={score_j:.2f}<={tp_cfg.score_threshold}, "
                    f"gain={gain:.1%}>={tp_cfg.gain_min:.0%}")
        elif s["locked"] and np.isfinite(score_j) and score_j >= tp_cfg.rearm_threshold:
            s["locked"] = False
            advice["reasons"].append("TP re-armed")
    # executions
    if sl_sell > 0 and tradable:
        take = sl1_cfg.f * qty
        ratio = take / qty
        s["lots"] = [[q - q * ratio, c * (1 - ratio)] for q, c in s["lots"]
                     if q - q * ratio > 1e-15]
        proceeds = take * P_i * (1 - fee_redeem)
        s["pending"].append([session + settle_days, proceeds])
        advice["sell"] = float(take * P_i)
        advice["sell_kind"] = "SL_SELL"
        advice["reasons"].append(
            f"SL1: price below MA{sl1_cfg.H} with negative momentum "
            f"({sl1_cfg.c} confirmation); sell {sl1_cfg.f:.0%}")
    if tp_sell > 0 and tradable:
        s["locked"] = s["locked"] or tp_arm
        qty_sell = tp_sell / P_i
        left = qty_sell
        newlots = []
        for q, c in s["lots"]:
            tk = min(q, left)
            if tk > 0:
                left -= tk
                if q - tk > 1e-15:
                    newlots.append([q - tk, c * (q - tk) / q])
            else:
                newlots.append([q, c])
        s["lots"] = newlots
        proceeds = tp_sell * (1 - fee_redeem)
        s["cash"] += proceeds
        s["reentry_left"] += proceeds
        s["reentry_days_left"] = tp_cfg.reentry_days
        advice["sell"] = float(tp_sell)
        advice["sell_kind"] = "TP_SELL"
    scale = (sl1_cfg.a if (sl1_cfg is not None and s["stop"]) else 1.)
    daily_exec = daily_buy * scale
    s["cash"] += daily_buy
    tp_chunk = 0.
    if tp_cfg is not None and s["reentry_days_left"] > 0 and not s["stop"]:
        tp_chunk = s["reentry_left"] / s["reentry_days_left"]
    sl_chunk = 0.
    if tradable and not s["stop"] and s["release_days_left"] > 0 and sl_sell <= 0 and tp_sell <= 0:
        sl_chunk = min(s["release_left"] / s["release_days_left"], s["cash"])
    planned = 0. if (sl_sell > 0 or tp_sell > 0) else daily_exec + tp_chunk + sl_chunk
    exec_amt = min(planned, cap, s["cash"])
    if exec_amt > 1e-10 and tradable:
        s["cash"] -= exec_amt
        s["lots"].append([exec_amt * (1 - fee_buy) / P_i, exec_amt])
        re_used = max(0., exec_amt - daily_exec)
        tp_used = min(re_used, tp_chunk, s["reentry_left"])
        sl_used = min(max(0., re_used - tp_used), sl_chunk, s["release_left"])
        s["reentry_left"] -= tp_used
        s["release_left"] -= sl_used
        if tp_chunk > 0 and tp_used >= tp_chunk - 1e-9:
            s["reentry_days_left"] -= 1
        if sl_chunk > 0 and sl_used >= sl_chunk - 1e-9:
            s["release_days_left"] -= 1
    if fresh:
        s["prev_fresh"] = str(date)
    s["_last_signal_date"] = str(date)
    # marks
    qty = sum(q for q, _ in s["lots"])
    if tradable:
        s["last_mark"] = float(P_i)
    mark = s.get("last_mark", np.nan)
    total = qty * mark + s["cash"] + sum(a for _, a in s["pending"]) \
        if np.isfinite(mark) else s["prev_total"] + daily_buy
    s["unit"] *= total / (s["prev_total"] + daily_buy) \
        if s["prev_total"] + daily_buy > 0 else 1.
    s["peak"] = max(s["peak"], s["unit"])
    s["prev_total"] = total
    hist.append(P_i if np.isfinite(P_i) else float("nan"))
    s["hist"] = hist[-(sl1_cfg.H + 1 if sl1_cfg else 64):]
    s["date"] = str(date)
    advice["buy"] = float(exec_amt if tradable else 0.)
    advice["release"] = float(sl_used if exec_amt > 1e-10 and tradable else 0.)
    advice["stop"] = s["stop"]
    dd = 1 - s["unit"] / s["peak"]
    if dd >= WARNING_DRAWDOWN:
        advice["warning"] = f"DD_WARNING {dd:.1%} >= {WARNING_DRAWDOWN:.0%}"
    if not advice["reasons"]:
        advice["reasons"].append("normal daily buy")
    return advice, s
