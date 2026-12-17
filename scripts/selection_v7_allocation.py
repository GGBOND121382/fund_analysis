#!/usr/bin/env python3
"""V7 static allocation frontier and risk-matched valuation replay.
All selection on training only; full/test are descriptive seen-history.
Fixed 305 legs unchanged, remaining money independently allocated across
four existing adjustable sleeves. Grid resolution is computational, not a
risk target. No mandatory 5% return or 4% MDD.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fundkit.selection_v7 import compositions,pareto_mask
from scripts.selection_v7_boards import load
from scripts.selection_v4_dynamic import FIXED305,V_SRC,factor_score

TRAIN=("2024-04-15","2025-06-30")
TEST=("2025-07-01","2026-12-11")
FULL=(TRAIN[0],TEST[1])
SLEEVES=("policy_new","short_new","pure_new","active_new")
BONDSETS=({"009615","008844"},{"016662","003078"},{"002175","460008"})
OLD={"policy_new":["009615"],"short_new":["016662"],"pure_new":["002175"],
     "active_new":["002849","001069","004496","001148"]}
NEW={"policy_new":["008844"],"short_new":["003078"],"pure_new":["460008"],
     "active_new":["002849","002597","003026","004496"]}

def make_amounts(weights,sleeves,budget):
    codes=list(FIXED305)+[c for s in SLEEVES for c in sleeves[s]]
    if len(set(codes))!=len(codes):raise ValueError("duplicate code")
    a=np.zeros((len(weights),len(codes)))
    a[:,:len(FIXED305)]=list(FIXED305.values())
    j=len(FIXED305)
    for k,s in enumerate(SLEEVES):
        n=len(sleeves[s])
        a[:,j:j+n]=weights[:,k,None]*(budget-305)/n;j+=n
    return codes,a

def trade_params(codes,caps):
    cap=[];fee=[]
    for c in codes:
        if c not in caps.index:
            cap.append(0.);fee.append(np.nan);continue
        r=caps.loc[c]
        v=pd.to_numeric(r.daily_cap,errors="coerce")
        f=pd.to_numeric(r.front_fee,errors="coerce")
        cap.append(float(v) if r.buy_status in ("OPEN","LIMITED") and np.isfinite(v) and v>0 else 0.)
        fee.append(float(f)/100 if np.isfinite(f) and 0<=f<100 else np.nan)
    return np.array(cap),np.array(fee)

def replay(cal,P,orders,caps,fees,budget,rf=None):
    """Vectorized static or time-varying DCA. orders: (candidate,time,code)
    or (candidate,1,code). Cash not used stays cash; no selling or bfill.
    Same conservative static-cap / front-fee scenario as V6.
    Unitization uses start-of-session external flow convention.
    """
    orders=np.asarray(orders,float)
    n=len(cal);m=len(orders);k=P.shape[1]
    if orders.shape[1] not in (1,n) or orders.shape[2]!=k:raise ValueError("order shape")
    if not np.allclose(orders.sum(axis=2),budget):raise ValueError("cash flow mismatch")
    valid=np.isfinite(P)&(P>0)
    marks=pd.DataFrame(np.where(valid,P,np.nan)).ffill().fillna(0).to_numpy()
    q=np.zeros((m,k));cash=np.zeros(m);prev=np.zeros(m)
    unit=np.ones(m);peak=np.ones(m);units=[];dds=[];wealth=[];exposure=np.zeros((m,k))
    for i in range(n):
        cash+=budget
        b=np.minimum(orders[:,0 if orders.shape[1]==1 else i,:],caps)
        b=np.where(valid[i],b,0.)
        cash-=b.sum(axis=1)
        q+=b*(1-np.nan_to_num(fees))/np.where(valid[i],P[i],1)
        values=q*marks[i]
        total=values.sum(axis=1)+cash
        unit*=total/(prev+budget);peak=np.maximum(peak,unit);prev=total
        units.append(unit.copy());dds.append(1-unit/peak);wealth.append(total.copy())
        exposure+=values/total[:,None]
    U=np.array(units).T;D=np.array(dds).T;W=np.array(wealth).T
    years=(cal[-1]-cal[0]).days/365.2425
    annual=U[:,-1]**(1/years)-1
    r=U/np.c_[np.ones(m),U[:,:-1]]-1
    excess=r if rf is None else r-np.asarray(rf)[None,:]
    # CDaR empirical worst 5% of daily drawdowns, descriptive risk metric.
    tail=max(1,int(np.ceil(n*.05)))
    cdar=np.sort(D,axis=1)[:,-tail:].mean(axis=1)
    mdd=D.max(axis=1);vol=r.std(axis=1)*np.sqrt(252)
    down=np.sqrt(np.mean(np.minimum(excess,0)**2,axis=1))*np.sqrt(252)
    num=excess.mean(axis=1)*252
    # xirr is calculated separately for shortlisted candidates.
    out=pd.DataFrame(dict(twr=annual,mdd=mdd,cdar95=cdar,vol=vol,
       calmar=np.divide(annual,mdd,out=np.full(m,np.nan),where=mdd>0),
       sortino=np.divide(num,down,out=np.full(m,np.nan),where=down>0),
       final=W[:,-1],invested=n*budget,mean_cash=1-(exposure/n).sum(axis=1)))
    return out,exposure/n,U,W

def xirr(cal,final,budget):
    t=np.asarray((cal-cal[0]).days)/365.2425
    try:return brentq(lambda r: final/(1+r)**t[-1]-np.sum(budget/(1+r)**t),-.999,100)
    except ValueError:return np.nan

def roles(d):
    f=d[d.frontier].copy()
    if f.empty:return {}
    lo=f.loc[f.mdd.idxmin()];hi=f.loc[f.twr.idxmax()]
    out={"defensive":lo.name,"return":hi.name}
    if f.calmar.notna().any():out["max_calmar"]=f.calmar.idxmax()
    if f.sortino.notna().any():out["max_sortino"]=f.sortino.idxmax()
    # Normalized distance to the empirical ideal; descriptive representative,
    # not a user risk preference or economically optimal risk aversion.
    x=(f.mdd-f.mdd.min())/max(f.mdd.max()-f.mdd.min(),1e-12)
    y=(f.twr.max()-f.twr)/max(f.twr.max()-f.twr.min(),1e-12)
    out["balanced_geometry"]=(x*x+y*y).idxmin()
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=ROOT/"data/all_funds/total_return")
    p.add_argument("--daily",type=Path,default=ROOT/"data/factors/daily.csv")
    p.add_argument("--factors",type=Path,default=ROOT/"data/long_dca/factors_augmented.csv")
    p.add_argument("--caps",type=Path,default=ROOT/"reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--boards",type=Path,default=None)
    p.add_argument("--budget",type=float,default=1500.)
    p.add_argument("--grid",type=int,default=20,help="simplex subdivisions, 20=5 percentage points")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.budget<=305 or a.grid<1:raise ValueError("budget>305 and positive grid required")
    caps=pd.read_csv(a.caps,dtype={"code":str}).drop_duplicates("code").set_index("code")
    daily=pd.read_csv(a.daily);daily.date=pd.to_datetime(daily.date)
    daily=daily[daily.csi300_price_index.notna()].drop_duplicates("date").set_index("date").sort_index()
    cal=daily.index
    rf=pd.to_numeric(daily.risk_free_daily,errors="coerce")
    fac=pd.read_csv(a.factors)
    sc=np.column_stack([factor_score(fac,*V_SRC[s],cal) for s in SLEEVES])
    sc=np.where(np.isfinite(sc),sc,0.)
    pools={"OLD7":OLD,"V4NEW":NEW}
    # Current-ranked new candidates are a retrospective current-candidate scenario,
    # NOT a historical investable selection. No claiming OOS from these pools.
    if a.boards is not None:
        f=pd.read_csv(a.boards/"fused_top10.csv",dtype={"code":str})
        z=f[(f.board=="free_redeem")&(f.horizon=="4h")&(f.fusion=="FUSION_EQ")]
        new={}
        for s,cls in zip(SLEEVES[:3],("短期政金债","短债/中短债","主动纯债")):
            g=z[z["class"].eq(cls)].sort_values("score",ascending=False)
            if len(g):new[s]=g.head(1).code.tolist()
        act=z[z["class"].str.startswith("主动权益")].sort_values("score",ascending=False)
        chosen=[]
        # Round robin across actual catalogue styles, deterministic equal split.
        for _,g in act.groupby("class"):
            if len(g):chosen.append(g.iloc[0].code)
        for c in act.code:
            if c not in chosen and len(chosen)<4:chosen.append(c)
        if len(chosen)>=4:new["active_new"]=chosen[:4]
        if set(new)==set(SLEEVES):pools["CURRENT_RANKED_PROXY"]=new
    weights=np.array(list(compositions(a.grid,4)),float)/a.grid
    # Mandatory OLD/V4 exact baselines (not snapped to grid).
    weights=np.unique(np.vstack([weights,[372.5/1195,372.5/1195,225/1195,225/1195],
                   [260/1195,260/1195,225/1195,450/1195],
                   [502.5/1195,167.5/1195,225/1195,300/1195],
                   [390/1195,130/1195,225/1195,450/1195]]),axis=0)
    alltrain=[]; short=[]; dyn=[]; plans=[]; blocked=[]; gates=[]
    for pool,sleeves in pools.items():
        codes,amounts=make_amounts(weights,sleeves,a.budget)
        cap,fee=trade_params(codes,caps)
        if not np.isfinite(fee).all():
            blocked.append(dict(pool=pool,reason="UNKNOWN_FEE"));continue
        try: P=np.column_stack([load(a.data_dir/f"{c}.csv").reindex(cal).to_numpy() for c in codes])
        except FileNotFoundError:
            blocked.append(dict(pool=pool,reason="NO_NAV"));continue
        masks={s:(cal>=b[0])&(cal<=b[1]) for s,b in [("train",TRAIN),("test",TEST),("full",FULL)]}
        # Exclude positive planned amount above current per-code cap. Fixed
        # amounts are protected, never transferred to another code.
        ok=(amounts<=cap[None,:]+1e-8).all(axis=1)
        if not ok.any():
            blocked.append(dict(pool=pool,reason="CAP_INFEASIBLE"));continue
        aa=amounts[ok];ww=weights[ok]
        train=masks["train"]
        if any(not np.isfinite(P[train,j]).any() for j in range(P.shape[1])):
            blocked.append(dict(pool=pool,reason="NO_TRAIN_NAV"));continue
        rft=rf[train].to_numpy()
        stats,E,_,_=replay(cal[train],P[train],aa[:,None,:],cap,fee,a.budget,rft)
        stats["pool"]=pool
        for k,s in enumerate(SLEEVES):stats[s]=ww[:,k]
        stats["frontier"]=pareto_mask(stats.twr,stats.mdd)
        stats["frontier_cdar"]=pareto_mask(stats.twr,stats.cdar95)
        alltrain.append(stats.copy())
        fullstats,_,_,_=replay(cal[masks["full"]],P[masks["full"]],aa[:,None,:],cap,fee,a.budget,rf[masks["full"]].to_numpy())
        teststats,_,_,_=replay(cal[masks["test"]],P[masks["test"]],aa[:,None,:],cap,fee,a.budget,rf[masks["test"]].to_numpy())
        gate=pd.DataFrame(dict(pool=pool,grid_id=np.arange(len(stats)),train_twr=stats.twr,train_mdd=stats.mdd,test_twr=teststats.twr,test_mdd=teststats.mdd,full_twr=fullstats.twr,full_mdd=fullstats.mdd))
        gate["train_eligible"]=(gate.train_twr>=.05)&(gate.train_mdd<=.04)
        gate["historical_joint_pass"]=gate.train_eligible&(gate.test_mdd<=.04)&(gate.full_twr>=.05)&(gate.full_mdd<=.04)
        gate["status"]="PROXY_RESEARCH"
        gate["train_selected"]=False
        eligible=gate[gate.train_eligible]
        if len(eligible):
            chosen_id=eligible.sort_values(["train_twr","train_mdd"],ascending=[False,True]).index[0]
            gate.loc[chosen_id,"train_selected"]=True
        gates.append(gate)
        ids=roles(stats)
        admissible=stats[gate.train_eligible]
        if len(admissible):
            ids["target_train_only"]=admissible.sort_values(["twr","mdd"],ascending=[False,True]).index[0]
        for role,i in ids.items():
            base=aa[i:i+1]
            for seg,mask in masks.items():
                r,_,_,_=replay(cal[mask],P[mask],base[:,None,:],cap,fee,a.budget,rf[mask].to_numpy())
                short.append(dict(pool=pool,role=role,segment=seg,grid_id=int(i),
                   xirr=xirr(cal[mask],r.final.iloc[0],a.budget),**r.iloc[0].to_dict()))
            plans.extend(dict(pool=pool,role=role,code=c,daily=float(v)) for c,v in zip(codes,base[0]))
            # Four valuation strengths (existing research anchors), static
            # matched on TRAIN mean individual-code weights, no test matching.
            for lam in (0.,.1,.25,.5):
                def dynamic(mask):
                    raw=ww[i][None,:]*(1+lam*sc[mask]);w=raw/raw.sum(axis=1,keepdims=True)
                    _,d=make_amounts(w,sleeves,a.budget)
                    return d[None,:,:]
                r,de,_,_=replay(cal[train],P[train],dynamic(train),cap,fee,a.budget,rft)
                dist=np.linalg.norm(E-de[0],axis=1);j=int(dist.argmin())
                for seg,mask in masks.items():
                    dr,dx,_,_=replay(cal[mask],P[mask],dynamic(mask),cap,fee,a.budget,rf[mask].to_numpy())
                    sr,sx,_,_=replay(cal[mask],P[mask],aa[j:j+1,None,:],cap,fee,a.budget,rf[mask].to_numpy())
                    dyn.append(dict(pool=pool,role=role,lam=lam,segment=seg,match_grid_id=j,
                       train_exposure_distance=float(dist[j]),realized_exposure_distance=float(np.linalg.norm(dx-sx)),
                       dyn_twr=dr.twr.iloc[0],static_twr=sr.twr.iloc[0],dyn_mdd=dr.mdd.iloc[0],static_mdd=sr.mdd.iloc[0],
                       dyn_cdar=dr.cdar95.iloc[0],static_cdar=sr.cdar95.iloc[0],
                       dyn_xirr=xirr(cal[mask],dr.final.iloc[0],a.budget),static_xirr=xirr(cal[mask],sr.final.iloc[0],a.budget)))
        print(pool,len(stats),"feasible scenarios",len(ids),"roles",flush=True)
    if alltrain:pd.concat(alltrain,ignore_index=True).to_csv(a.out/"train_frontier.csv",index=False)
    g=pd.concat(gates,ignore_index=True) if gates else pd.DataFrame()
    g.to_csv(a.out/"target_gate_all.csv",index=False)
    target_status=("DATA_BLOCKED" if g.empty else "HISTORICAL_PROXY_PASS" if g.historical_joint_pass.any() else "NO_FEASIBLE")
    pd.DataFrame(short).to_csv(a.out/"representative_results.csv",index=False)
    pd.DataFrame(plans).to_csv(a.out/"representative_daily_plans.csv",index=False)
    pd.DataFrame(dyn).to_csv(a.out/"risk_matched_valuation.csv",index=False)
    pd.DataFrame(blocked).to_csv(a.out/"blocked.csv",index=False)
    (a.out/"manifest.json").write_text(json.dumps(dict(status="SEEN_HISTORY_RESEARCH",train=TRAIN,test=TEST,full=FULL,
       budget=a.budget,grid=a.grid,absolute_return_or_mdd_gate=dict(twr_min=.05,mdd_max=.04),target_status=target_status,frozen_selection_status=("DATA_BLOCKED" if g.empty else "HISTORICAL_PROXY_PASS" if (g.train_selected & g.historical_joint_pass).any() else "NO_FEASIBLE_FROZEN_SELECTION"),live_status="UNVALIDATED",
       notes=["Fixed 305 amounts unchanged; only four adjustable sleeves searched.",
              "Grid resolution computational, not fitted; repeat finer grid for stability.",
              "Current-ranked pool retrospectively chosen; not historical investable.",
              "Train-selected roles evaluated on test and full without selecting test winner.",
              "Test starts fresh; full is continuous from training start.",
              "Current fee/cap scenario; cash zero yield; no historical cap/fee claims.",
              "Risk match approximate by individual-code mean exposures; report mismatch, not alpha proof.",
              "Valuation lambdas exploratory; no automatic live promotion."]),indent=2))
if __name__=="__main__":main()
