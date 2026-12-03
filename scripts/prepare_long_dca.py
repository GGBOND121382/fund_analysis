#!/usr/bin/env python3
"""Reuse local adjusted NAV cache and existing rates; all inferred timestamps are PROXY."""
import argparse,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fundkit.long_dca_rules import CODES,CODE_TO_SLEEVE,GROUP,FACTORS,STRESS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data/all_funds/total_return")
    p.add_argument("--market",default="data/factors/daily.csv")
    p.add_argument("--out",default="data/long_dca")
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for code in CODES:
        path=Path(a.cache)/(code+".csv")
        if not path.is_file():raise ValueError("missing local NAV "+code)
        f=pd.read_csv(path,usecols=["date","nav","source"])
        f["code"]=code
        f["date"]=pd.to_datetime(f.date).dt.normalize()
        # Conservative calendar-day proxy, not verified release timestamps.
        lag=3 if GROUP[CODE_TO_SLEEVE[code]]=="foreign" else 1
        f["published_at"]=f.date+pd.Timedelta(days=lag,hours=23,minutes=59)
        f["quality"]="PROXY"
        rows.append(f)
    pd.concat(rows,ignore_index=True).to_csv(out/"nav.csv",index=False)
    m=pd.read_csv(a.market)
    m["date"]=pd.to_datetime(m.date)
    m=m.sort_values("date")
    m.loc[m.csi300_price_index.notna(),["date"]].drop_duplicates().to_csv(out/"calendar.csv",index=False)
    rf=m.loc[m.risk_free_daily.notna(),["date","published_at","source","risk_free_daily"]].copy()
    rf["quality"]="PROXY"
    rf.rename(columns={"risk_free_daily":"rf_daily"}).to_csv(out/"rf.csv",index=False)
    # Existing domestic gov curves may be a proxy for policy bank yields, not fund YTM.
    base=[]
    for k,tenor in [("policy","1y"),("short","1y"),("pure","3y")]:
        x=m.loc[m["gov_yield_"+tenor].notna()].copy()
        x["y"]=x["gov_yield_"+tenor]/100 if x["gov_yield_"+tenor].median()>.2 else x["gov_yield_"+tenor]
        x["dy"]=x.y-x.y.shift(20)
        for name,col in [("yield","y"),("yield_chg20","dy")]:
            z=x.loc[x[col].notna(),["date","published_at","source",col]].copy()
            z.columns=["observed_at","published_at","source","value"]
            z["sleeve"]=k;z["factor"]=name;z["quality"]="PROXY"
            base.append(z)
    # Never overwrite collected factor observations; starter is deliberately incomplete.
    pd.concat(base,ignore_index=True).to_csv(out/"factors_starter.csv",index=False)
    required=[dict(sleeve=k,dimension=d,factor=f,direction=s) for k,ds in FACTORS.items() for d,fs in ds.items() for f,s in fs.items()]
    required += [dict(sleeve=k,dimension="stress",factor=f,direction=s) for k,fs in STRESS.items() for f,s in fs.items()]
    pd.DataFrame(required).to_csv(out/"required_factors.csv",index=False)
    print("Prepared NAV, calendar, RF and incomplete starter factors; assemble factors.csv before M2–M8.")
if __name__=="__main__":main()
