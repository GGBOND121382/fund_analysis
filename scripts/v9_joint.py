#!/usr/bin/env python3
"""V9 Phase-5: joint portfolio check of CSI300 timing strategies.

Status: RESEARCH_ONLY diagnostics. The single-asset run
(reports/selection_research_v9/timing_csi300) is EXPLORATORY_ONLY (only 2
inner folds after fail-closed RF trimming; TP1 fired zero times inside the
inner validation folds), so NO strategy here is validated or promoted.

R0..R6 compare the frozen 1500/day plan with different CSI300-sleeve rules.
Configs are predeclared (grid centers / the historically frozen SL1 variant),
not re-optimized. Other legs remain static with unchanged amounts. Sleeve
additive combination is the same validated method as final_system_backtest
(consistency <= 1e-9 in V7/V8).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.final_strategy import FINAL_PLAN, CSI300_CODE
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from fundkit.timing_v3 import (AssetCfg, TP1Cfg, TP2Cfg, SL1Cfg, SL2Cfg,
                               simulate, align_valuation)
from scripts.final_system_backtest import load, unit_metrics, xirr_of

TOTAL = float(sum(FINAL_PLAN.values()))
BUY_CSI300 = 100.

# Predeclared strategy configs (NOT re-selected on this run's results)
STRATS = {
    "R0": dict(),
    "R_TP1": dict(tp1=TP1Cfg(q=.10, f=.25, window=1260, min_obs=104,
                            obs_per_reading=5)),
    "R_TP2": dict(tp2=TP2Cfg(g0=.20, d=.10, f=.25)),
    "R_SL1": dict(sl1=SL1Cfg(H=252, c=1, f=.25, r=1, a=1.)),
    "R_SL2": dict(sl2=SL2Cfg(k=2, c=1, f=.25, r=1, a=1.)),
    "R_TP1_SL1": dict(tp1=TP1Cfg(q=.10, f=.25, window=1260, min_obs=104,
                                 obs_per_reading=5),
                      sl1=SL1Cfg(H=252, c=1, f=.25, r=1, a=1.)),
    "R_TP2_SL1": dict(tp2=TP2Cfg(g0=.20, d=.10, f=.25),
                      sl1=SL1Cfg(H=252, c=1, f=.25, r=1, a=1.)),
}
WINDOWS = (("train", "2024-04-15", "2025-06-30"),
           ("test", "2025-07-01", "2026-12-11"),
           ("full", "2021-08-09", "2026-12-11"))


def cdar95(values, dates, budget):
    v = np.asarray(values, float)
    unit = 1.; peak = 1.; prev = 0.; dds = []
    for x in v:
        unit *= x / (prev + budget) if prev + budget > 0 else 1.
        peak = max(peak, unit); prev = x
        dds.append(1 - unit / peak)
    dds = np.asarray(dds)
    thr = np.quantile(dds, .95)
    return float(dds[dds >= thr].mean()) if (dds >= thr).any() else float(thr)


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
    rf_full = pd.to_numeric(daily.risk_free_daily, errors="coerce")
    series = {c: load(c, a.data_dir) for c in FINAL_PLAN}
    fee_map = {}
    for c in FINAL_PLAN:
        f = pd.to_numeric(caps.loc[c].front_fee, errors="coerce") if c in caps.index else np.nan
        fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005
    cap_of = {}
    for c in FINAL_PLAN:
        v = pd.to_numeric(caps.loc[c].daily_cap, errors="coerce") if c in caps.index else np.nan
        cap_of[c] = float(v) if np.isfinite(v) and v > 0 else np.inf

    # CSI300 ERP raw observations -> causal alignment per window
    fac = pd.read_csv(a.factors)
    erp = fac[(fac.sleeve == "csi") & (fac.factor == "erp")].copy()
    erp_val = pd.DataFrame({
        "date": pd.to_datetime(erp.published_at).dt.tz_localize(None).dt.normalize()
                + pd.Timedelta(days=1),
        "v": pd.to_numeric(erp.value, errors="coerce")}).dropna().sort_values("date")

    rows, events_all = [], []
    for seg, s0, e0 in WINDOWS:
        cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
        if len(cal) < 60:
            continue
        P = {c: series[c].reindex(cal).to_numpy() for c in FINAL_PLAN}
        if not np.isfinite(P[CSI300_CODE]).any():
            continue
        rf = rf_full.reindex(cal).to_numpy()
        if not np.isfinite(rf).all():
            raise ValueError(f"risk-free history missing in window {seg}")
        val, val_fresh, val_prior = align_valuation(cal, erp_val)
        legs = [FundLeg(code=c, daily=v, sleeve=c, group="china", cap=cap_of[c])
                for c, v in FINAL_PLAN.items()]
        summ, frame, _ = replay_portfolio(cal, P, PortfolioCfg(legs=legs, budget=TOTAL,
                                                               fee_map=fee_map))
        sleeves = {}
        for name, kw in STRATS.items():
            cfg = AssetCfg(code=CSI300_CODE, buy_daily=BUY_CSI300,
                           fee_buy=fee_map[CSI300_CODE], fee_redeem=.0005,
                           reinvest=True, release_days=20, **kw)
            sleeves[name] = simulate(cal, P[CSI300_CODE], cfg, val=val,
                                     val_fresh=val_fresh, rf_daily=rf, val_hist=val_prior)
        st = sleeves["R0"]
        flows = np.full(len(cal), TOTAL)
        rows.append(dict(segment=seg, strategy="R0", twr_cagr=summ["twr_cagr"],
                         mdd=summ["mdd"], xirr=summ["xirr"],
                         cdar95=cdar95(frame["value"].to_numpy(), cal, TOTAL),
                         calmar=(summ["twr_cagr"] / summ["mdd"] if summ["mdd"] > 0 else np.nan),
                         final=summ["final"], invested=summ["invested"],
                         avg_cash_share=float(np.mean(st["cash"] / np.maximum(st["wealth"], 1e-9))),
                         n_tp=0, n_sl=0, fees=np.nan))
        for name in list(STRATS)[1:]:
            sl = sleeves[name]
            combined = frame["value"].to_numpy() - st["wealth"] + sl["wealth"]
            m = unit_metrics(combined, cal, TOTAL)
            n_tp = sum(1 for e in sl["events"] if e[1].startswith("TP_SELL"))
            n_sl = sum(1 for e in sl["events"] if e[1] == "SL_SELL")
            rows.append(dict(segment=seg, strategy=name, twr_cagr=m["twr_cagr"],
                             mdd=m["mdd"], xirr=xirr_of(cal, combined[-1], flows),
                             cdar95=cdar95(combined, cal, TOTAL),
                             calmar=(m["twr_cagr"] / m["mdd"] if m["mdd"] > 0 else np.nan),
                             final=float(combined[-1]), invested=float(flows.sum()),
                             avg_cash_share=float(np.mean(sl["cash"] / np.maximum(sl["wealth"], 1e-9))),
                             n_tp=n_tp, n_sl=n_sl, fees=np.nan))
            for e in sl["events"]:
                events_all.append(dict(segment=seg, strategy=name, i=int(e[0]),
                                       date=str(cal[e[0]].date()), kind=e[1],
                                       amount=float(e[2]), gain=float(e[3])))
        print(seg, "done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(a.out / "joint_comparison.csv", index=False)
    pd.DataFrame(events_all).to_csv(a.out / "joint_events.csv", index=False)
    (a.out / "manifest.json").write_text(json.dumps(dict(
        status="RESEARCH_ONLY_SEEN_HISTORY",
        reason="single-asset csi300 timing run is EXPLORATORY_ONLY (2 inner folds); "
               "no strategy validated; configs predeclared grid centers / frozen SL1",
        windows=WINDOWS, plan=FINAL_PLAN,
        strategies={k: str(v) for k, v in STRATS.items()},
        notes=["sleeve-additive combination; other legs static; amounts unchanged",
               "fees from caps_asof snapshot; redeem fee 0.05% scenario",
               "all results pseudo-OOS / seen history"]), indent=2))
    print(res.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
