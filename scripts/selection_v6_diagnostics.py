#!/usr/bin/env python3
"""Run V6 diagnostic research before selecting a trading rule.
Run on the local original total-return and factor cache, never on summary CSVs.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fundkit.economic_v6 import forward_samples, walk_forward, forecast_metrics, event_study, risk_frontier, scale_to_defensive, path_metrics
from scripts.selection_v4_dynamic import V_SRC

# sign restrictions from economic hypotheses, not fitted on 2024-26:
# ERP/yield higher -> higher expected return hypothesis; trend higher -> continuation.
SPECS={
 "csi300":("110020","csi","erp",1),
 "nasdaq100":("539001","nasdaq","us_market_pe",-1),
 "sp500":("017641","sp500","us_market_pe",-1),
 "sp500ew":("096001","spew","us_market_pe",-1),
 "policy_old":("009615","policy","yield",1),
 "policy_new":("008844","policy","yield",1),
 "short_old":("016662","short","yield",1),
 "short_new":("003078","short","yield",1),
 "pure_old":("002175","pure","yield",1),
 "pure_new":("460008","pure","yield",1),
 "active_002849":("002849","csi","erp",1),
 "active_001069":("001069","csi","erp",1),
 "active_002597":("002597","csi","erp",1),
 "active_003026":("003026","csi","erp",1),
 "active_004496":("004496","csi","erp",1),
 "active_001148":("001148","csi","erp",1),
 "gold":("000218",None,None,0),
}
HORIZONS=(1,3,6,12)
LOOKBACKS=(63,126,252) # approximately 3,6,12 months: TSMOM literature anchors
MIN_TRAINS=(24,36) # engineering sensitivity, not an optimized trading parameter
CUTOFF=pd.Timestamp("2024-01-01") # known previously inspected interval; NEVER label genuine OOS


def load_nav(data,code):
    df=pd.read_csv(data/f"{code}.csv")
    s=pd.Series(pd.to_numeric(df.nav,errors="coerce").to_numpy(),index=pd.to_datetime(df.date))
    return s[(s>0)&np.isfinite(s)].sort_index().groupby(level=0).last()


def factor_series(fac,sleeve,factor):
    g=fac[(fac.sleeve==sleeve)&(fac.factor==factor)].copy()
    dates=pd.to_datetime(g.published_at,utc=True,errors="coerce").dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()+pd.Timedelta(days=1)
    s=pd.Series(pd.to_numeric(g.value,errors="coerce").to_numpy(),index=dates)
    return s[~s.index.isna()].sort_index().groupby(level=0).last().dropna()


def lag_to_calendar(series,cal,lag):
    # Only the last known observation is used; lag=2 is conservative QDII proxy.
    out=series.reindex(series.index.union(cal)).sort_index().ffill().reindex(cal)
    return out.shift(lag).dropna()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=ROOT/"data/all_funds/total_return")
    p.add_argument("--daily",type=Path,default=ROOT/"data/factors/daily.csv")
    p.add_argument("--factors",type=Path,default=ROOT/"data/long_dca/factors_augmented.csv")
    p.add_argument("--configs",type=Path,default=ROOT/"reports/selection_parameter_v4/joint_configs.json")
    p.add_argument("--events",type=Path,default=ROOT/"reports/selection_parameter_v4/timing/timing_events.csv")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cutoff",default="2024-01-01")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cutoff=pd.Timestamp(a.cutoff)
    daily=pd.read_csv(a.daily)
    d=pd.to_datetime(daily.date)
    rf=pd.Series(pd.to_numeric(daily.risk_free_daily,errors="coerce").to_numpy(),index=d)
    rf=rf[daily.csi300_price_index.notna().to_numpy()].sort_index()
    cal=rf.index
    fac=pd.read_csv(a.factors)
    metrics=[]; predictions=[]; coverage=[]; cache={}
    for asset,(code,sleeve,factor,direction) in SPECS.items():
        try: nav=load_nav(a.data_dir,code)
        except FileNotFoundError:
            coverage.append(dict(asset=asset,code=code,status="NO_NAV"));continue
        cache[code]=nav
        lag=2 if asset in ("nasdaq100","sp500","sp500ew") else 1
        signals={}
        if factor:
            v=factor_series(fac,sleeve,factor)
            if not v.empty: signals["V_"+factor]=(v,direction)
            else: coverage.append(dict(asset=asset,code=code,status="NO_FACTOR",factor=factor))
        for h in LOOKBACKS:
            signals[f"M_{h}"]=(lag_to_calendar(nav.pct_change(h),cal,lag),1)
        if asset.startswith(("short_","pure_")):
            v=factor_series(fac,sleeve,"credit_spread")
            if not v.empty:
                # Spread level can represent compensation OR distress: no imposed sign.
                signals["credit_spread"]=(v,0)
                signals["credit_spread_change20"]=(v.diff(20).dropna(),-1)
            else: coverage.append(dict(asset=asset,code=code,status="NO_CREDIT_SPREAD"))
        if asset=="gold":
            coverage.append(dict(asset=asset,code=code,status="GOLD_MACRO_FACTORS_NOT_MAPPED"))
        if asset.startswith("active_"):
            # Benchmark-relative log performance as a diagnostic, not a fitted alpha claim.
            try:
                benchmark=load_nav(a.data_dir,"110020")
                z=pd.concat([nav,benchmark],axis=1,join="inner").dropna()
                rel=np.log(z.iloc[:,0]/z.iloc[:,1]).diff(126)
                signals["relative_126"]=(lag_to_calendar(rel,cal,lag),1)
            except FileNotFoundError: pass
        for name,(s,sign) in signals.items():
            for h in HORIZONS:
                sample=forward_samples(nav,s,rf,h,lag)
                for minimum in MIN_TRAINS:
                    pred=walk_forward(sample,minimum,sign)
                    for label,block in (("pre2024",pred[pred.end<cutoff]),("seen_2024plus",pred[pred.decision>=cutoff])):
                        # Embargo any labels straddling cutoff.
                        m=forecast_metrics(block)
                        metrics.append(dict(asset=asset,code=code,factor=name,horizon_months=h,
                                            min_train=minimum,segment=label,**m))
                    if not pred.empty:
                        predictions.append(pred.assign(asset=asset,code=code,factor=name,horizon_months=h,min_train=minimum))
        coverage.append(dict(asset=asset,code=code,status="NAV_OK",first=str(nav.index.min().date()),last=str(nav.index.max().date())))
    pd.DataFrame(metrics).to_csv(a.out/"factor_metrics.csv",index=False)
    pd.DataFrame(coverage).to_csv(a.out/"coverage.csv",index=False)
    if predictions: pd.concat(predictions,ignore_index=True).to_csv(a.out/"factor_predictions.csv",index=False)
    # Event attribution: the original V4 logs are historical diagnostic inputs only;
    # regenerate events with the causal P0 timing engine before making comparisons.
    if a.events.exists():
        ev=pd.read_csv(a.events)
        out=[]
        for asset,g in ev[ev.kind.str.contains("SELL",na=False)].groupby("asset"):
            if asset not in SPECS: continue
            code=SPECS[asset][0]
            if code not in cache: continue
            for trial,eg in g.groupby("trial"):
                st=event_study(cache[code],rf,eg.date,fee_buy=.0005,fee_sell=.0005)
                if not st.empty: out.append(st.assign(asset=asset,trial=trial))
        if out: pd.concat(out,ignore_index=True).to_csv(a.out/"exit_event_attribution.csv",index=False)
    # Static risk frontier: use common actual NAV dates, only historical training
    # returns, no forward-fill to construct artificial synchronous returns.
    # Newer products make complete portfolios history-short: report blocked.
    configs=json.loads(a.configs.read_text())
    frontier=[]; tests=[]
    for name,cfg in configs["configs"].items():
        legs=cfg["legs"]; codes=list(legs)
        try: series=[load_nav(a.data_dir,c).rename(c) for c in codes]
        except FileNotFoundError:
            tests.append(dict(config=name,status="NO_NAV"));continue
        navs=pd.concat(series,axis=1,join="inner").dropna().sort_index()
        # Keep only intervals spanning exactly one reference session (no compressed
        # multi-day returns). Complete-case proxy; not a real execution ledger.
        loc=cal.get_indexer(navs.index)
        R=navs.pct_change()
        good=np.r_[False,(np.diff(loc)==1)&(loc[:-1]>=0)&(loc[1:]>=0)]
        R=R.loc[good].dropna()
        w=np.array(list(legs.values()),float);w/=w.sum()
        risky=np.array([c not in {"009615","016662","002175","008844","003078","460008"} for c in codes])
        train=R[R.index<cutoff]; test=R[R.index>=cutoff]
        for risk_budget in (.04,): # user goal, not tuned
            F=risk_frontier(train.to_numpy(),w,risky,risk_budget)
            if F.empty or not F.feasible.any():
                tests.append(dict(config=name,status="DATA_BLOCKED_OR_INFEASIBLE",n_train=len(train),n_test=len(test)));continue
            F=F.assign(config=name,n_train=len(train));frontier.append(F)
            win=F[F.feasible].sort_values(["cagr","mdd"],ascending=[False,True]).iloc[0]
            target=scale_to_defensive(w,risky,float(win.scale))
            cagr,mdd=path_metrics(test.to_numpy()@target)
            b_cagr,b_mdd=path_metrics(test.to_numpy()@w)
            tests.append(dict(config=name,status="PROXY_ONLY",scale=win.scale,n_train=len(train),n_test=len(test),
                              train_cagr=win.cagr,train_mdd=win.mdd,test_cagr=cagr,test_mdd=mdd,
                              baseline_cagr=b_cagr,baseline_mdd=b_mdd))
    pd.DataFrame(tests).to_csv(a.out/"risk_frontier_test.csv",index=False)
    if frontier: pd.concat(frontier,ignore_index=True).to_csv(a.out/"risk_frontier_train.csv",index=False)
    (a.out/"manifest.json").write_text(json.dumps(dict(cutoff=str(cutoff.date()),horizons=HORIZONS,
        momentum_lookbacks=LOOKBACKS,min_train=MIN_TRAINS,status="RESEARCH_ONLY",
        notes=["Monthly overlapping labels; no independent-window claims.",
               "All 2024+ observations previously inspected; pseudo-OOS only.",
               "Static frontier is a common-date frictionless proxy, not 305-protected DCA execution.",
               "Actual credit holdings, publication delays, cash yield and fee schedule require verification.",
               "No automatic parameter promotion or trading recommendation." ]),indent=2))
if __name__=="__main__":main()
