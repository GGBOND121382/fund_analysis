#!/usr/bin/env python3
"""Augment existing cache with real monthly US market observations.
No fabrication; all external series are retrospective proxies, never PIT.
"""
import argparse,json,sys
from pathlib import Path
from io import StringIO
import numpy as np
import pandas as pd
import requests

DQ="https://dqydj.com/sp-500-pe-ratio/"
DH="https://datahub.io/core/s-and-p-500/_r/-/data/data.csv"
TIPS="https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10"

def parse_dq(html):
    tables=pd.read_html(StringIO(html))
    for t in tables:
        if {"Month","Index Average","Earnings/Sh","Price/Earnings"}.issubset(t.columns):
            month=pd.to_datetime(t["Month"],format="%m-%Y",errors="coerce")
            price=pd.to_numeric(t["Index Average"].astype(str).str.replace(",",""),errors="coerce")
            eps=pd.to_numeric(t["Earnings/Sh"].astype(str).str.replace(r"[$,]","",regex=True),errors="coerce")
            return pd.DataFrame({"date":month,"price":price,"eps":eps})
    raise ValueError("no recognized S&P monthly table")

def parse_dh(body):
    t=pd.read_csv(StringIO(body))
    return pd.DataFrame({"date":pd.to_datetime(t["Date"],errors="coerce"),
                         "price":pd.to_numeric(t["SP500"],errors="coerce"),
                         "eps":pd.to_numeric(t["Earnings"],errors="coerce")})

def monthly_us(t,source,end):
    x=t.dropna().copy()
    x=x[(x.price>0)&(x.eps>0)]
    x["date"]=x.date.dt.to_period("M").dt.to_timestamp("M")
    x=x.sort_values("date").drop_duplicates("date",keep="last").set_index("date")
    # Conservative 4-month publication delay on month-end retrospective
    # earnings, including interpolated quarterly observations. Not PIT.
    x["pub"]=x.index+pd.offsets.MonthEnd(4)+pd.Timedelta(hours=23,minutes=59)
    # Verify usable coverage, not just a price-only tail.
    if len(x)<36 or x.index.max()<pd.Timestamp(end)-pd.DateOffset(months=5):
        raise ValueError("earnings history insufficient/stale")
    ref=x.eps.reindex(x.index-pd.DateOffset(years=1)+pd.offsets.MonthEnd(0))
    x["eps_yoy"]=x.eps/ref.to_numpy()-1
    x["pe"]=x.price/x.eps
    parts=[]
    for k in ("nasdaq","sp500","spew"):
        for factor,col in [("us_market_pe","pe"),("us_market_eps_yoy","eps_yoy")]:
            g=x.dropna(subset=[col])
            g=g[(g.index>=pd.Timestamp("2017-01-01")) & (g.index<=pd.Timestamp(end))]
            parts.append(pd.DataFrame({"sleeve":k,"factor":factor,
                "observed_at":g.index.strftime("%Y-%m-%d"),
                "published_at":g.pub.dt.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
                "value":g[col].to_numpy(),"source":source+"; broad US market signal; not constituent-specific",
                "quality":"PROXY"}))
    return pd.concat(parts,ignore_index=True)

def tips_rows(t,end):
    t=t.rename(columns={t.columns[0]:"date"})
    t["date"]=pd.to_datetime(t.date)
    t["v"]=pd.to_numeric(t.DFII10,errors="coerce")/100
    t=t.dropna(subset=["v"]).sort_values("date").drop_duplicates("date")
    t=t[(t.date>=pd.Timestamp("2017-01-01"))&(t.date<=pd.Timestamp(end))].copy()
    t["chg"]=t.v-t.v.shift(20)
    t["pub"]=t.date+pd.Timedelta(days=2,hours=23,minutes=59)
    if len(t)<750 or t.date.max()<pd.Timestamp(end)-pd.Timedelta(days=15):
        raise ValueError("TIPS coverage inadequate")
    parts=[]
    for k,f,col in [("gold","tips","v"),("gold","tips_chg20","chg"),("nasdaq","tips_chg20","chg")]:
        g=t.dropna(subset=[col])
        parts.append(pd.DataFrame(dict(sleeve=k,factor=f,observed_at=g.date.dt.strftime("%Y-%m-%d"),
            published_at=g.pub.dt.strftime("%Y-%m-%dT%H:%M:%S+08:00"),value=g[col].to_numpy(),
            source="FRED DFII10; T+2 conservative release proxy",quality="PROXY")))
    return pd.concat(parts,ignore_index=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="data/long_dca/factors.csv")
    p.add_argument("--out",default="data/long_dca/factors_augmented.csv")
    p.add_argument("--end",default="2026-11-27")
    p.add_argument("--us-csv",help="optional manually obtained CSV date,price,eps")
    p.add_argument("--tips-csv",help="optional downloaded FRED CSV")
    a=p.parse_args()
    base=pd.read_csv(a.input)
    # Remove the unsafe old real-rate proxy from augmented cache. Strict
    # historical cache remains untouched; core never uses these rows.
    base=base[~base.factor.isin(["real_yield","real_yield_chg20","us_market_pe","us_market_eps_yoy","tips","tips_chg20"])]
    output=[base];status={}
    sess=requests.Session();sess.headers.update({"User-Agent":"Mozilla/5.0"})
    for url,parser in [(DQ,parse_dq),(DH,parse_dh)] if not a.us_csv else [(a.us_csv,None)]:
        try:
            if parser:
                response=sess.get(url,timeout=25);response.raise_for_status()
                t=parser(response.text)
            else:
                t=pd.read_csv(url);t["date"]=pd.to_datetime(t.date)
            u=monthly_us(t,url,a.end);output.append(u)
            status["us_market"]={"source":url,"rows":len(u),"last":u.observed_at.max()}
            break
        except Exception as exc:status[url]=str(exc)[:300]
    try:
        if a.tips_csv:t=pd.read_csv(a.tips_csv)
        else:
            response=sess.get(TIPS,timeout=25);response.raise_for_status()
            t=pd.read_csv(StringIO(response.text))
        u=tips_rows(t,a.end);output.append(u)
        status["tips"]={"rows":len(u),"last":u.observed_at.max()}
    except Exception as exc:status["tips_error"]=str(exc)[:300]
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(output,ignore_index=True).to_csv(out,index=False)
    out.with_suffix(".coverage.json").write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(status,ensure_ascii=False))
if __name__=="__main__":main()
