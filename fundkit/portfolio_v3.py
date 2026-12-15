"""Portfolio v3: configurable daily DCA replay for selection/parameter studies.

Static and dynamic variants over an arbitrary fund set. Unlike the frozen
long_dca R-series, this engine is parameterized by an explicit Portfolio spec
so the v3 selection/allocation/timing experiments can run on new funds.

Prices: total-return series, used for both signal and execution (economic
simulation; PROXY, not share-level unit-nav accounting).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from fundkit.timing_v3 import AssetCfg, TP1Cfg, TP2Cfg, SL1Cfg, SL2Cfg


@dataclass
class FundLeg:
    code: str
    daily: float                 # fixed protected daily amount (0 for dynamic legs)
    sleeve: str
    group: str                   # bond/china/foreign/gold
    cap: float = np.inf          # static scenario cap, documented per run
    timing: AssetCfg | None = None   # TP/SL config (buy_daily unused there)
    val: np.ndarray | None = None    # attractiveness series aligned to calendar


@dataclass
class RebalanceCfg:
    """Existing-holdings threshold rebalancing (sells allowed).
    Decision uses lagged marks only; sells execute at the current observed NAV,
    proceeds settle to cash after settle_days and are redeployed by the normal
    new-money gap logic. New money is always used first (cash-flow correction);
    a sleeve is only sold when it remains overweight after today's buys."""
    mode: str = "off"            # off | sell_threshold
    threshold: float = np.inf    # relative deviation trigger, e.g. 0.20 = 20% of target
    max_sell_frac: float = 1.0   # per-event cap on the excess reduction
    check_interval: int = 1      # sessions between checks (21 ~ monthly)


@dataclass
class PortfolioCfg:
    legs: list
    budget: float                # external daily inflow B (includes fixed 305)
    dynamic_lambda: float = 0.   # 0 = static targets for new-money legs
    dyn_weights: dict | None = None   # sleeve -> base weight of NEW money
    dyn_scores: dict | None = None    # sleeve -> np.ndarray aligned to calendar
    risk_mode: str = "off"       # off | old (8/10/12) | target (2/4) | flow
    risk_dd: float = .04         # flow mode: trigger drawdown, recover at risk_dd/2
    rebalance: bool = False      # gap waterfill to base weights even at lambda=0
    allocation_mode: str = "gap" # gap | direct; direct isolates valuation-only new-money allocation
    mark_lag: int = 1            # decision mark lag in calendar sessions; QDII needs publication-aware lag
    fee_buy: float = .0005
    fee_redeem: float = .0005
    fee_map: dict | None = None  # per-code buy fee override (decimal); else fee_buy
    settle_days: int = 3
    rebalance_cfg: RebalanceCfg | None = None  # existing-holdings rebalancing
    target_weights_t: dict | None = None       # sleeve -> per-day causal target weight array
    record_weights: bool = False               # record end-of-day sleeve weights (measurement only)


def _risk_level(dd, mode):
    if mode == "old":
        return 3 if dd >= .12 else 2 if dd >= .10 else 1 if dd >= .08 else 0
    if mode == "target":
        return 2 if dd >= .04 else 1 if dd >= .02 else 0
    return 0


def replay_portfolio(calendar, prices: dict, cfg: PortfolioCfg):
    """prices: code -> np.ndarray aligned to calendar (NaN -> no buy that day).
    Valuation uses forward-filled marks; buys only on observed days.
    Returns (summary, daily frame, events)."""
    if cfg.allocation_mode not in ("gap", "direct") or cfg.mark_lag < 1:
        raise ValueError("causal mark_lag >= 1 and allocation_mode gap/direct required")
    n = len(cal := pd.DatetimeIndex(calendar))
    marks = {c: pd.Series(np.asarray(p, dtype=float)).ffill().to_numpy()
             for c, p in prices.items()}
    cash = 0.; lots = {l.code: [] for l in cfg.legs}
    pending = []
    unit = 1.; peak = 1.; prev = 0.; flows = 0.
    risk = 0; rec = 0
    flow_on = False
    events = []
    rows = []
    legs = cfg.legs
    dyn_sleeves = list((cfg.dyn_weights or {}).keys())
    for i in range(n):
        cash += sum(a for j, a in pending if j <= i)
        pending = [(j, a) for j, a in pending if j > i]
        # Order decisions use known marks, never today's execution NAV.
        j = i - cfg.mark_lag
        value = {l.code: (sum(q for q, _ in lots[l.code]) * marks[l.code][j] if j >= 0 else 0.) for l in legs}
        dd = 1 - unit / peak
        # ---- portfolio risk state ----
        tgt = _risk_level(dd, cfg.risk_mode)
        if tgt > risk: risk, rec = tgt, 0
        elif tgt < risk:
            rec += 1
            if rec >= (10 if cfg.risk_mode == "old" else 5):
                risk -= 1; rec = 0
        else:
            rec = 0
        risk_mult = (1., .90, .75, .50)[risk] if cfg.risk_mode == "old" else \
                    ((1., .75, .50, .25)[risk] if cfg.risk_mode == "target" else 1.)
        # flow mode: new-money-only drawdown control (no selling).
        # trigger at dd >= risk_dd (yesterday's unit), recover at dd <= risk_dd/2
        if cfg.risk_mode == "flow":
            if not flow_on and dd >= cfg.risk_dd:
                flow_on = True
            elif flow_on and dd <= cfg.risk_dd / 2:
                flow_on = False
        # ---- timing sells per leg are handled outside this engine (sleeve-level
        # timing_v3 sims combined additively for fixed-allocation variants) ----
        sold_today = set()
        # ---- dynamic weights ----
        cash += cfg.budget; flows += cfg.budget
        buys = {l.code: l.daily for l in legs}
        if cfg.risk_mode in ("old", "target") and risk > 0:
            for l in legs:
                if l.group != "bond":
                    buys[l.code] *= risk_mult
        # dynamic new-money allocation: sleeves in dyn_weights drop their static
        # daily amount and receive today's new-money budget by gap waterfill.
        # rebalance=True runs the same waterfill at lambda=0 (explicit
        # flow-based rebalancing to base weights).
        if dyn_sleeves and (cfg.dynamic_lambda > 0 or cfg.rebalance):
            fixed_daily = sum(l.daily for l in legs if l.sleeve not in dyn_sleeves)
            dyn_budget = max(0., cfg.budget - fixed_daily)
            for l in legs:
                if l.sleeve in dyn_sleeves:
                    buys[l.code] = 0.
            scores = {s: float(cfg.dyn_scores[s][i]) for s in dyn_sleeves}
            # Predeclared fallback: scores unavailable -> neutral (lambda=0 that day),
            # money still deploys at base weights.
            scores = {k: (0. if not np.isfinite(v) else v) for k, v in scores.items()}
            if True:
                if cfg.target_weights_t is not None:
                    # per-day causal targets (built by the caller from lagged data)
                    base = pd.Series({s: (cfg.target_weights_t[s][i]
                                          if np.isfinite(cfg.target_weights_t[s][i])
                                          else cfg.dyn_weights[s])
                                      for s in dyn_sleeves}, dtype=float)
                else:
                    base = pd.Series(cfg.dyn_weights, dtype=float)
                raw = base * (1 + cfg.dynamic_lambda * pd.Series(scores))
                if (raw > 0).all():
                    w = raw / raw.sum()
                    dyn_value = sum(value[l.code] for l in legs
                                    if l.sleeve in dyn_sleeves and np.isfinite(value[l.code]))
                    T = dyn_value + dyn_budget
                    gaps = {}
                    for s in dyn_sleeves:
                        sleeve_legs = [l for l in legs if l.sleeve == s]
                        cur = sum(value[l.code] for l in sleeve_legs if np.isfinite(value[l.code]))
                        gaps[s] = max(0., w[s] * T - cur)
                    gsum = sum(gaps.values())
                    for s in dyn_sleeves:
                        alloc = dyn_budget * (w[s] if cfg.allocation_mode == "direct" else
                                              (gaps[s] / gsum if gsum > 1e-12 else w[s]))
                        sleeve_legs = [l for l in legs if l.sleeve == s]
                        for l in sleeve_legs:
                            buys[l.code] += alloc / len(sleeve_legs)
        if cfg.risk_mode == "flow" and flow_on:
            # redirect NEW-money non-bond sleeves to new-money bond sleeves
            # (fixed 305 legs keep buying; no existing holding is sold)
            nb = [l for l in legs if l.group != "bond" and not l.sleeve.startswith("fixed_")]
            bd = [l for l in legs if l.group == "bond" and not l.sleeve.startswith("fixed_")]
            bw = sum(buys[l.code] for l in bd)
            redir = sum(buys[l.code] for l in nb)
            for l in nb:
                buys[l.code] = 0.
            if bw > 1e-12:
                for l in bd:
                    buys[l.code] += redir * buys[l.code] / bw
        planned = sum(buys.values())
        if planned > cash + 1e-9:
            scale = cash / planned
            buys = {k: v * scale for k, v in buys.items()}
        spent = 0.
        exec_buys = {}
        for l in legs:
            b = min(buys.get(l.code, 0.), l.cap)
            p = prices[l.code][i]
            if b > 1e-10 and np.isfinite(p) and l.code not in sold_today:
                cash -= b; spent += b
                exec_buys[l.code] = b
                fee = cfg.fee_map.get(l.code, cfg.fee_buy) if cfg.fee_map else cfg.fee_buy
                lots[l.code].append((b * (1 - fee) / p, b))
        # ---- existing-holdings threshold rebalancing (sells) ----
        rc = cfg.rebalance_cfg
        if rc is not None and rc.mode == "sell_threshold" and i % max(1, rc.check_interval) == 0:
            tgt_w = cfg.target_weights_t or cfg.dyn_weights
            if tgt_w:
                # decision values at lagged marks, after today's buys
                dv = {l.code: sum(q for q, _ in lots[l.code]) * marks[l.code][j]
                      if j >= 0 else 0. for l in legs}
                dtot = sum(v for v in dv.values() if np.isfinite(v)) + cash + sum(a for _, a in pending)
                if dtot > 0:
                    sleeve_val = {}
                    for l in legs:
                        if np.isfinite(dv[l.code]):
                            sleeve_val[l.sleeve] = sleeve_val.get(l.sleeve, 0.) + dv[l.code]
                    for s in tgt_w:
                        if cfg.target_weights_t is not None:
                            arr = np.asarray(cfg.target_weights_t[s], dtype=float)
                            w_s = float(arr[i]) if np.isfinite(arr[i]) else float((cfg.dyn_weights or {}).get(s, 0.))
                        else:
                            w_s = float(tgt_w[s])
                        cur = sleeve_val.get(s, 0.)
                        if w_s <= 0 or cur <= dtot * w_s * (1 + rc.threshold):
                            continue
                        excess = (cur - dtot * w_s) * rc.max_sell_frac
                        for l in [l for l in legs if l.sleeve == s]:
                            p = prices[l.code][i]
                            lv = dv[l.code]
                            if not np.isfinite(p) or not np.isfinite(lv) or lv <= 0 or excess <= 1e-10:
                                continue
                            amt = excess * lv / cur  # pro-rata across sleeve legs
                            qty_sell = amt / p
                            left = qty_sell
                            newlots = []
                            for q, c in lots[l.code]:  # FIFO redemption
                                take = min(q, left)
                                if take > 0:
                                    left -= take
                                    if q - take > 1e-15:
                                        newlots.append((q - take, c * (q - take) / q))
                                else:
                                    newlots.append((q, c))
                            lots[l.code] = newlots
                            proceeds = amt * (1 - cfg.fee_redeem)
                            pending.append((i + cfg.settle_days, proceeds))
                            events.append({"date": cal[i], "kind": "REBAL_SELL",
                                           "code": l.code, "amount": amt,
                                           "proceeds": proceeds, "sleeve": s,
                                           "weight": cur / dtot, "target": w_s})
                            sold_today.add(l.code)
        value = {l.code: sum(q for q, _ in lots[l.code]) * marks[l.code][i] for l in legs}
        total = sum(v for v in value.values() if np.isfinite(v)) + cash + sum(a for _, a in pending)
        unit *= total / (prev + cfg.budget) if prev + cfg.budget > 0 else 1.
        peak = max(peak, unit); prev = total
        row = {"date": cal[i], "value": total, "unit": unit,
               "drawdown": 1 - unit / peak, "cash": cash,
               "risk_level": (int(flow_on) if cfg.risk_mode == "flow" else risk)}
        row.update({f"buy_{k}": v for k, v in exec_buys.items()})
        if cfg.record_weights and total > 0:
            sw = {}
            for l in legs:
                if np.isfinite(value[l.code]):
                    sw[l.sleeve] = sw.get(l.sleeve, 0.) + value[l.code]
            row.update({f"w_{k}": v / total for k, v in sw.items()})
        rows.append(row)
    frame = pd.DataFrame(rows)
    events = pd.DataFrame(events)
    years = (cal[-1] - cal[0]).days / 365.2425
    twr = float(unit ** (1 / years) - 1)
    mdd = float(frame.drawdown.max())
    from scipy.optimize import brentq
    yrs = (cal - cal[0]).days / 365.2425
    fl = np.full(n, cfg.budget)
    try:
        xirr = float(brentq(lambda r: float(prev / (1 + r) ** yrs[-1] - np.sum(fl / (1 + r) ** yrs)), -.999, 100.))
    except Exception:
        xirr = np.nan
    summary = {"twr_cagr": twr, "xirr": xirr, "mdd": mdd, "final": float(prev),
               "invested": float(flows), "calmar": twr / mdd if mdd > 0 else np.nan,
               "mean_cash_share": float((frame.cash / frame.value).mean()),
               "risk_days": int((frame.risk_level > 0).sum()),
               "n_rebal_sells": int((events.kind == "REBAL_SELL").sum()) if len(events) else 0,
               "rebal_sell_amount": float(events.loc[events.kind == "REBAL_SELL", "amount"].sum()) if len(events) else 0.}
    return summary, frame, events
