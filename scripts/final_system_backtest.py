#!/usr/bin/env python3
"""Final system backtest: frozen plan + CSI300 valuation take-profit.

Comparisons (identical cashflows, real fees/caps from the current snapshot):
  S0 static          : frozen plan (sum(FINAL_PLAN)/day), no trading rule
  S1 take_profit     : S0 + valuation take-profit on the CSI300 sleeve only
Also reports the CSI300 sleeve standalone (TP vs static) and deep-drawdown
manual warnings. Other assets: static, warning-only (V3-V7 evidence).
Windows: full common history (2021-08-09, 008844 inception = first date
all plan funds are tradable) plus V6/V7 train/test segments for reference.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.final_strategy import (FINAL_PLAN, FIXED305, CSI300_CODE,
                                    TakeProfitCfg, replay_csi300, summarize)
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from scripts.selection_v4_dynamic import V_SRC, factor_score

TOTAL = float(sum(FINAL_PLAN.values()))

TRAIN = ("2024-04-15", "2025-06-30")
TEST = ("2025-07-01", "2026-12-11")


def load(code, data_dir):
    t = pd.read_csv(data_dir / f"{code}.csv")
    s = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                  index=pd.DatetimeIndex(pd.to_datetime(t.date)))
    return s[(s > 0) & np.isfinite(s)].sort_index().groupby(level=0).last()


def combine_sleeve(static_frame, st_res, tp_res):
    """Sleeve-additive combination: static portfolio + (TP sleeve - static sleeve)."""
    return static_frame["value"].to_numpy() - st_res["wealth"] + tp_res["wealth"]


def xirr_of(dates, final, flows):
    t = np.asarray((dates - dates[0]).days) / 365.2425
    try:
        return float(brentq(lambda r: final / (1 + r) ** t[-1] - np.sum(flows / (1 + r) ** t), -.999, 100.))
    except Exception:
        return np.nan


def unit_metrics(values, dates, budget):
    values = np.asarray(values, float)
    unit = 1.; peak = 1.; prev = 0.; dds = []
    for i, v in enumerate(values):
        unit *= v / (prev + budget) if prev + budget > 0 else 1.
        peak = max(peak, unit); prev = v
        dds.append(1 - unit / peak)
    yrs = (dates[-1] - dates[0]).days / 365.2425
    return {"twr_cagr": float(unit ** (1 / yrs) - 1), "mdd": float(np.max(dds))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    caps = pd.read_csv(a.caps, dtype={"code": str}).drop_duplicates("code").set_index("code")
    daily = pd.read_csv(a.daily)
    daily.date = pd.to_datetime(daily.date)
    daily = daily[daily.csi300_price_index.notna()].drop_duplicates("date").set_index("date").sort_index()
    cal_full = daily.index
    fac = pd.read_csv(a.factors)
    score_full = factor_score(fac, *V_SRC["active_new"], cal_full)
    series = {c: load(c, a.data_dir) for c in FINAL_PLAN}

    fee_map = {}
    for c in FINAL_PLAN:
        f = pd.to_numeric(caps.loc[c].front_fee, errors="coerce") if c in caps.index else np.nan
        fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005
    cap_of = {}
    for c in FINAL_PLAN:
        v = pd.to_numeric(caps.loc[c].daily_cap, errors="coerce") if c in caps.index else np.nan
        cap_of[c] = float(v) if np.isfinite(v) and v > 0 else np.inf

    rows, events_all, warn_all = [], [], []
    for seg, (s0, e0) in (("train", TRAIN), ("test", TEST),
                          ("full", ("2021-08-09", "2026-12-11"))):
        cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
        if len(cal) < 60:
            continue
        P = {c: series[c].reindex(cal).to_numpy() for c in FINAL_PLAN}
        if not np.isfinite(P[CSI300_CODE]).any():
            continue
        score = score_full[(cal_full >= s0) & (cal_full <= e0)]
        # --- static portfolio replay (whole plan) ---
        legs = [FundLeg(code=c, daily=v, sleeve=c, group="china", cap=cap_of[c])
                for c, v in FINAL_PLAN.items()]
        summ, frame, _ = replay_portfolio(cal, P, PortfolioCfg(legs=legs, budget=TOTAL, fee_map=fee_map))
        # --- CSI300 sleeve: static vs take-profit ---
        tp_cfg = TakeProfitCfg(fee_buy=fee_map[CSI300_CODE], fee_redeem=.0005,
                               cap=cap_of[CSI300_CODE])
        tp = replay_csi300(cal, P[CSI300_CODE], score, 100., tp_cfg)
        st = replay_csi300(cal, P[CSI300_CODE], score, 100.,
                           TakeProfitCfg(fee_buy=fee_map[CSI300_CODE], fee_redeem=.0005,
                                         cap=cap_of[CSI300_CODE], score_threshold=-np.inf))
        s_tp, s_st = summarize(tp, cal), summarize(st, cal)
        # --- combined portfolio: static + sleeve delta ---
        combined = combine_sleeve(frame, st, tp)
        m_comb = unit_metrics(combined, cal, TOTAL)
        flows = np.full(len(cal), TOTAL)
        rows.append(dict(segment=seg, strategy="S0_static", twr_cagr=summ["twr_cagr"],
                         mdd=summ["mdd"], xirr=summ["xirr"], final=summ["final"],
                         invested=summ["invested"]))
        rows.append(dict(segment=seg, strategy="S1_take_profit", twr_cagr=m_comb["twr_cagr"],
                         mdd=m_comb["mdd"], xirr=xirr_of(cal, combined[-1], flows),
                         final=float(combined[-1]), invested=float(flows.sum())))
        rows.append(dict(segment=seg, strategy="sleeve_csi300_static", **s_st))
        rows.append(dict(segment=seg, strategy="sleeve_csi300_take_profit", **s_tp))
        for e in tp["events"]:
            events_all.append(dict(segment=seg, **e))
        for w in tp["warnings"]:
            warn_all.append(dict(segment=seg, **w))
        print(seg, "static TWR=%.4f MDD=%.4f | TP TWR=%.4f MDD=%.4f | sleeve sells=%d"
              % (summ["twr_cagr"], summ["mdd"], m_comb["twr_cagr"], m_comb["mdd"], s_tp["n_tp_sells"]), flush=True)
    pd.DataFrame(rows).to_csv(a.out / "final_backtest.csv", index=False)
    pd.DataFrame(events_all).to_csv(a.out / "take_profit_events.csv", index=False)
    pd.DataFrame(warn_all).to_csv(a.out / "drawdown_warnings.csv", index=False)
    plan = pd.DataFrame([dict(code=c, daily_cny=v,
                              group=("fixed305" if c in FIXED305 else "new_money"),
                              role=("csi300_take_profit" if c == CSI300_CODE else "static"))
                         for c, v in FINAL_PLAN.items()])
    plan.to_csv(a.out / "final_daily_plan.csv", index=False)
    (a.out / "manifest.json").write_text(json.dumps(dict(
        status="SEEN_HISTORY_RESEARCH", train=TRAIN, test=TEST,
        plan=FINAL_PLAN,
        take_profit=dict(vars(TakeProfitCfg()),
                         evidence="V4 TP2 winner g0/f + H4 scheduled re-entry + decile valuation threshold; NO stop-loss (V4-V6 rejection evidence)"),
        notes=["Sleeve-additive combination (V4 P5 convention).",
               "Fees from caps_asof snapshot; redemption fee 0.05% flat scenario.",
               "All 2024+ results are seen history (pseudo-OOS).",
               "No stop-loss anywhere; deep drawdowns raise manual warnings only."]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
