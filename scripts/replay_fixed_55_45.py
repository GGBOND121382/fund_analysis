#!/usr/bin/env python3
"""Retrospective replay of the exact proposed 55/45 portfolio; no tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"debug_data/20261127"
OUT=ROOT/"artifacts/fixed_55_45"
WEIGHTS={"002849":.15,"001069":.15,"004496":.15,"001148":.10,
         "009615":.20,"016662":.10,"002175":.15}
START="2023-05-19"
END="2026-11-20"
FEE=.0005

def simulate(nav, rebalance):
    # Gross total-return NAV; fixed buy-and-hold or semiannual rebalance.
    weights=np.array([WEIGHTS[c] for c in nav.columns])
    amounts=weights*(1-FEE)
    dates=nav.index
    next_date=dates[0]+pd.DateOffset(months=6)
    wealth=[1.,float(amounts.sum())]
    for i in range(1,len(nav)):
        amounts*=nav.iloc[i].to_numpy()/nav.iloc[i-1].to_numpy()
        if rebalance and dates[i]>=next_date and i<len(nav)-1:
            total=amounts.sum()
            target=weights*total
            total-=FEE*np.abs(target-amounts).sum()
            amounts=weights*total
            while dates[i]>=next_date:next_date+=pd.DateOffset(months=6)
        wealth.append(float(amounts.sum())*(1-FEE if i==len(nav)-1 else 1))
    w=np.asarray(wealth)
    peak=np.maximum.accumulate(w); dd=1-w/peak
    ix=int(dd.argmax()); px=int(w[:ix+1].argmax())
    years=(dates[-1]-dates[0]).days/365.2425
    dr=w[2:]/w[1:-1]-1
    res=dict(start=str(dates[0].date()),end=str(dates[-1].date()),n=len(nav),
             cagr=float(w[-1]**(1/years)-1),total_return=float(w[-1]-1),
             mdd=float(dd.max()),peak_date=str(dates[max(px-1,0)].date()),
             trough_date=str(dates[max(ix-1,0)].date()),
             annual_vol=float(np.std(dr,ddof=1)*np.sqrt(252)),
             ending_weights={c:float(x/amounts.sum()) for c,x in zip(nav.columns,amounts)})
    return res,w[1:]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pieces=[]
    for p in sorted((DATA/"oos").glob("*_post_daily.csv.gz"))+sorted((DATA/"sample").glob("nav_shard_*.csv")):
        a=pd.read_csv(p,dtype={"code":str},usecols=["code","date","nav"])
        a=a.loc[a.code.isin(WEIGHTS)&a.date.between(START,END)]
        if len(a):pieces.append(a)
    a=pd.concat(pieces,ignore_index=True)
    if not np.isfinite(a.nav).all() or (a.nav<=0).any():raise ValueError("invalid NAV")
    g=a.groupby(["code","date"]).nav.agg(["min","max"])
    if ((g["max"]/g["min"]-1)>1e-8).any():raise ValueError("conflicting duplicate NAV")
    wide=a.drop_duplicates(["code","date"]).pivot(index="date",columns="code",values="nav").reindex(columns=list(WEIGHTS))
    wide.index=pd.to_datetime(wide.index)
    cal=pd.read_csv(DATA/"oos/market_calendar.csv")
    cal=pd.DatetimeIndex(pd.to_datetime(cal.trade_date)).unique().sort_values()
    cal=cal[(cal>=START)&(cal<=END)]
    wide=wide.reindex(cal)
    coverage={c:dict(n=int(wide[c].notna().sum()),first=str(wide[c].first_valid_index()),last=str(wide[c].last_valid_index())) for c in WEIGHTS}
    print("COVERAGE",json.dumps(coverage),flush=True)
    common=wide.dropna()
    if len(common)<2:raise ValueError("no common history")
    report=[]
    for label,start in [("3.5y",START),("3y","2023-11-20"),("1y","2025-11-20"),("6m","2026-05-20")]:
        dates=cal[cal>=start]
        nav=common.loc[common.index>=start]
        if len(nav)<2:continue
        missing=dates.difference(nav.index)
        for mode in ["buy_hold","semiannual"]:
            result,path=simulate(nav,mode=="semiannual")
            row=dict(window=label,mode=mode,**result,expected_days=len(dates),missing_days=len(missing),missing_dates=[str(d.date()) for d in missing])
            report.append(row)
            print("RESULT",json.dumps(row),flush=True)
            pd.DataFrame({"date":nav.index,"wealth":path}).to_csv(OUT/f"{label}_{mode}.csv",index=False)
    (OUT/"summary.json").write_text(json.dumps(dict(weights=WEIGHTS,coverage=coverage,results=report,
        limitations=["current picks selected with hindsight; not out-of-sample fund selection",
                     "debug snapshot ends 2026-11-20; common observed dates only; missing dates can understate drawdown",
                     "estimated fee 5bp per buy/sell, no historical trading status or settlement constraints"]),indent=2))
if __name__=="__main__":main()
