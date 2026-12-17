#!/usr/bin/env python3
"""V7 product-level simple-score walk-forward evaluation + current boards."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fundkit.selection_v3 import HORIZONS,WEIGHTS8,FUSION3,classify_v3,eligibility
from fundkit.defensive_screen import share_identity
from fundkit.selection_v7 import score_products,choose_rule,path_stats

# EQUAL_SCORE is equal weighting across score axes, not an equal-weight peer portfolio.
RULES=[w for w in WEIGHTS8 if w!="EQUAL"]+["EQUAL_SCORE","PURE_RETURN"]
HOLDS=(6,12,36)
CUT=pd.Timestamp("2024-01-01")
FEE=.001 # common historical sensitivity, not actual historical fee
def load(path):
    t=pd.read_csv(path)
    s=pd.Series(pd.to_numeric(t.nav,errors="coerce").to_numpy(),index=pd.to_datetime(t.date))
    return s[(s>0)&np.isfinite(s)].sort_index().groupby(level=0).last()

def basket(codes,f,end,cache,data,fee):
    paths=[]
    for c in codes:
        if c not in cache:
            try: cache[c]=load(data/f"{c}.csv")
            except (FileNotFoundError,ValueError): cache[c]=None
        s=cache[c]
        if s is None: return None
        z=s[(s.index>f)&(s.index<=end)]
        if z.empty or z.index[0]>f+pd.Timedelta(days=10) or z.index[-1]<end-pd.Timedelta(days=10): return None
        paths.append(z.rename(c))
    # Intersection for common execution dates, no future interpolation.
    a=pd.concat(paths,axis=1,join="inner").dropna()
    if len(a)<2 or a.index[0]>f+pd.Timedelta(days=10) or a.index[-1]<end-pd.Timedelta(days=10): return None
    v=(a/a.iloc[0]).mean(axis=1).to_numpy()
    ret,mdd=path_stats(v)
    return (1+ret)*(1-fee)**2-1,mdd

def score_frame(path,meta):
    f=pd.read_csv(path,dtype={"code":str})
    z=f[f.status.eq("OK")].merge(meta,on="code",how="inner")
    z=z[z.eligible].copy()
    # Unconverted foreign-currency shares are not comparable with RMB NAVs.
    z=z[~z["name"].str.contains(r"美元|港元|港币|欧元|USD|HKD|EUR",case=False,regex=True,na=False)].copy()
    return z

def cohort_scores(z):
    for (cls,h),g in z.groupby(["class","horizon"]):
        s=score_products(g)
        if len(s): yield cls,h,s

def fused_scores(scored,hs,weights):
    base=None
    for h,w in zip(hs,weights):
        if h not in scored:return None
        z=scored[h].set_index("product_key")
        part=z[RULES].mul(w)
        base=part if base is None else base.add(part)
    if base is None:return None
    return base.dropna().join(scored[hs[0]].set_index("product_key")[["code","name","class"]])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--feature-dir",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,default=ROOT/"data/all_funds/total_return")
    p.add_argument("--fund-list",type=Path,default=ROOT/"data/all_funds/fund_list.csv")
    p.add_argument("--caps",type=Path,default=ROOT/"reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--asof",default="2026-12-11")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    fl=pd.read_csv(a.fund_list,dtype=str).drop_duplicates("code")
    meta=pd.DataFrame([dict(code=m.code,name=m["name"],type=m.type,
        **{"class":classify_v3(m["name"],m.type)[0]},eligible=eligibility(m["name"],m.type)[0],
        product_key=share_identity(m["name"])[0]) for _,m in fl.iterrows()])
    caps=pd.read_csv(a.caps,dtype={"code":str}).drop_duplicates("code").set_index("code")
    asof=pd.Timestamp(a.asof)
    rows=[]; cache={}
    # Forward return of a selected basket, not maximum single-fund drawdown.
    for path in sorted(a.feature_dir.glob("*.csv")):
        f=pd.Timestamp(path.stem)
        if f>=asof:continue
        z=score_frame(path,meta)
        by={}
        for cls,h,s in cohort_scores(z): by.setdefault(cls,{})[h]=s
        for cls,sc in by.items():
            sets=dict(sc)
            for hs,tag in [(("6m","1y","3y","5y"),"4h"),(("6m","1y","3y"),"3h")]:
                for fn,ww in FUSION3.items():
                    w=np.array(ww[:len(hs)]);w=w/w.sum()
                    fused=fused_scores(sc,hs,w)
                    if fused is not None:sets[tag+"_"+fn]=fused
            for label,s in sets.items():
                if len(s)<2:continue
                for rule in RULES:
                    ranked=s.sort_values([rule,"code"],ascending=[False,True]).code.tolist()
                    for k in (1,3,10):
                        if len(ranked)<k:continue
                        picks=ranked[:k]
                        for months in HOLDS:
                            end=f+pd.DateOffset(months=months)
                            if end>asof:continue
                            # exclude cross-cutoff labels from training
                            seg="train" if end<CUT else "test_seen" if f>=CUT else "embargo"
                            result=basket(picks,f,end,cache,a.data_dir,FEE/2)
                            rows.append(dict(formation=str(f.date()),end=str(end.date()),segment=seg,
                                **{"class":cls},horizon=label,k=k,hold_months=months,rule=rule,
                                status="OK" if result else "MISSING_OUTCOME",
                                net_ret=result[0] if result else np.nan,mdd=result[1] if result else np.nan,
                                picks=",".join(picks)))
        print("formation",f.date(),flush=True)
    trials=pd.DataFrame(rows)
    trials.to_csv(a.out/"ranking_trials.csv",index=False)
    selections=[]
    if not trials.empty:
        for (cls,h,k),g in trials.groupby(["class","horizon","k"]):
            # 6m primary evaluation, 12/36m independent sensitivity, not pooled.
            t=g[(g.segment=="train")&(g.hold_months==6)&g.status.eq("OK")]
            rule,why=choose_rule(t)
            selections.append({"class":cls,"horizon":h,"k":k,"rule":rule,"reason":why})
        trials.groupby(["class","horizon","k","hold_months","segment","rule"]).agg(
            n=("net_ret","count"),median_ret=("net_ret","median"),median_mdd=("mdd","median")).reset_index().to_csv(a.out/"ranking_summary.csv",index=False)
    sel=pd.DataFrame(selections,columns=["class","horizon","k","rule","reason"])
    sel.to_csv(a.out/"ranking_rules.csv",index=False)
    chosen={}  # M0 frozen for current boards; diagnostic winners are not validated
    # Current status applies only to current board, never past folds.
    current=score_frame(a.feature_dir/f"{a.asof}.csv",meta)
    def status(c):
        if c not in caps.index:return ("UNKNOWN","UNKNOWN",np.nan,np.nan)
        r=caps.loc[c];return (str(r.buy_status),str(r.redeem_status),
            pd.to_numeric(r.daily_cap,errors="coerce"),pd.to_numeric(r.front_fee,errors="coerce"))
    current[["buy_status","redeem_status","cap","front_fee"]]=pd.DataFrame(
        [status(c) for c in current.code],index=current.index)
    current["buy_ok"]=current.buy_status.isin(["OPEN","LIMITED"]) & current.cap.gt(0)
    # Select a currently executable share with lower published entry fee, tie
    # by code; ongoing share-class costs are not in snapshot -> label proxy.
    boards=[]; fused_rows=[]
    for kind,z in [("research",current),("tradeable",current[current.buy_ok]),
                   ("free_redeem",current[current.buy_ok&current.redeem_status.eq("OPEN")])]:
        by={}
        for (cls,h),g in z.groupby(["class","horizon"]):
            s=score_products(g, representative_order=("front_fee","code"))
            if s.empty:continue
            rule=chosen.get((cls,h),"M0")
            s=s.assign(score=s[rule],rule=rule,board=kind)
            by.setdefault(cls,{})[h]=s
            boards.append(s.sort_values(["score","code"],ascending=[False,True]).head(10))
        for cls,sc in by.items():
            for hs,tag in [(("6m","1y","3y","5y"),"4h"),(("6m","1y","3y"),"3h")]:
                for fn,ww in FUSION3.items():
                    w=np.array(ww[:len(hs)]);w=w/w.sum()
                    s=fused_scores(sc,hs,w)
                    if s is None or s.empty:continue
                    rule=chosen.get((cls,tag+"_"+fn),"M0")
                    s=s.assign(score=s[rule],rule=rule,board=kind,horizon=tag,fusion=fn)
                    fused_rows.append(s.sort_values(["score","code"],ascending=[False,True]).head(10))
    if boards:pd.concat(boards,ignore_index=True).to_csv(a.out/"category_top10.csv",index=False)
    if fused_rows:pd.concat(fused_rows).reset_index().to_csv(a.out/"fused_top10.csv",index=False)
    (a.out/"manifest.json").write_text(json.dumps(dict(status="SURVIVOR_PROXY_SEEN_HISTORY",asof=a.asof,
      cutoff=str(CUT.date()),holds=HOLDS,fee_round_trip_proxy=FEE, selection_sizes=[1,3,10], current_rule="M0_FROZEN_UNVALIDATED",
      notes=["Current catalogue not historical universe; missing outcomes excluded with audit.",
             "Historical share representative uses code order because historical share-class fee schedules are unavailable; this is not cost-optimal.",
             "Current share representative uses lowest published front fee then code; ongoing share-class fee schedule remains missing.",
             "6-month primary rule; 12/36-month outcomes descriptive; no 5%/4% filters.",
             "Index products currently ranked by M0 proxies; tracking difference/error require benchmark data.",
             "Fusion variants reported separately; no arbitrary choice of winner."]),indent=2))
if __name__=="__main__":main()
