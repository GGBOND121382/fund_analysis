#!/usr/bin/env python3
"""Audit endpoint sensitivity without changing the production score."""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_debug_data_20261127 import DATA, ASOF, HORIZONS, read, verify
from run_m0_score_research import prepare, universes, ranked, TOPS
from fundkit.m0_score_research import monthly_risk_free, future_matrix, portfolio_stats
from fundkit.m0_tail_audit import MODELS, RETURN_COLUMNS, tail_metrics, score_tail, daily_tail
from fundkit.oos_calendar import complete_calendar, VERIFIED_SUSPENSIONS
from run_oos_model_comparison import FORMATION_DATES

OUT=Path(__file__).resolve().parents[1]/"artifacts/m0_tail_audit_20261130"


def emit(tag,row):
    print(tag,json.dumps(row,ensure_ascii=False,default=str),flush=True)


def cohort(f,m,t,rf,current=False):
    d,a=prepare(f,m,t,rf,current)
    # Compute only for the same preselected eligible products.
    tm=tail_metrics(m.loc[m.code.isin(d.code)],t)
    d=d.merge(tm,on="code",validate="one_to_one")
    if len(d)!=a["eligible_products"]:
        raise ValueError("cohort changed")
    return d


def current(rf,calendar):
    # 496-fund sample, not the entire current market daily NAV universe.
    sample=pd.concat([read(p) for p in sorted((DATA/"sample").glob("nav_shard_*.csv"))],ignore_index=True)
    meta=read(DATA/"sample/sample_funds.csv").set_index("code")
    paths={c:g.sort_values("date") for c,g in sample.groupby("code")}
    all_top=[]; all_daily=[]; sensitivity=[]
    cols=["code","name","group","annualized_return","D","period_return","n",
          "complete_ann","drop1_ann","drop3_ann","median3_ann",
          "last1_log","last3_log","largest_month_log","largest_month",
          "last1_positive_share","last3_positive_share","largest_month_positive_share","boundary_log",*MODELS]
    for h,n in HORIZONS.items():
        f=read(DATA/f"features/features_{h}.csv.gz")
        m=read(DATA/f"features/monthly_{h}.csv.gz")
        d=cohort(f.loc[f.status.eq("SCORED")],m,ASOF,rf,True)
        for u,g in universes(d).items():
            z=score_tail(g,True)
            for model in MODELS:
                order=ranked(z,model,len(z)).code
                z["rank_"+model]=z.code.map(pd.Series(np.arange(1,len(z)+1),index=order))
            z.to_csv(OUT/f"current_{h}_{u}_full.csv.gz",index=False)
            for k in TOPS:
                top=ranked(z,"FULL",k)
                row=dict(horizon=h,universe=u,k=k,eligible=len(z),
                    mean_last1_positive_share=float(top.last1_positive_share.mean()),
                    mean_largest_month_positive_share=float(top.largest_month_positive_share.mean()),
                    universe_mean_last1_positive_share=float(z.last1_positive_share.mean()),
                    universe_mean_largest_month_positive_share=float(z.largest_month_positive_share.mean()),
                    overlaps={model:int(top.code.isin(ranked(z,model,k).code).sum()) for model in MODELS})
                sensitivity.append(row);emit("SENSITIVITY",row)
            for model in MODELS:
                top=ranked(z,model,50)[cols+["rank_"+x for x in MODELS]].copy()
                top.insert(0,"rank",np.arange(1,len(top)+1))
                all_top.append(top.assign(horizon=h,universe=u,model=model))
                if u=="all":
                    emit("TOP",dict(horizon=h,model=model,rows=top.head(10).round(6).to_dict("records")))
            # Exact daily truncation only for top 50 of original score, no
            # assertion that sample contains any particular candidate.
            if u=="all":
                for _,v in ranked(z,"FULL",50).iterrows():
                    c=v.code
                    if c not in paths or c not in meta.index or meta.loc[c,"pricing_basis"]=="income_per_10000":
                        a={"status":"DAILY_SAMPLE_UNAVAILABLE"}
                    else:
                        g=paths[c]
                        a=daily_tail(g.date,g.nav,ASOF,n,v.period_return,calendar)
                    row=dict(horizon=h,code=c,name=v["name"],rank=int(v.rank_FULL),
                             annualized_return=v.annualized_return,**a)
                    all_daily.append(row)
                    if v.rank_FULL<=10:emit("DAILY",row)
    pd.concat(all_top,ignore_index=True).to_csv(OUT/"current_top50.csv",index=False)
    pd.DataFrame(all_daily).to_csv(OUT/"daily_sample_truncation.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/"current_sensitivity.csv",index=False)


def oos(rf,calendar):
    rows=[];ics=[];coverage=[]
    for day in FORMATION_DATES:
        t=pd.Timestamp(day);end=t+pd.DateOffset(months=6)
        f=read(DATA/f"oos/fold_{day}_pre_features.csv.gz")
        m=read(DATA/f"oos/fold_{day}_pre_monthly.csv.gz")
        d=cohort(f,m,t,rf)
        cohorts={u:score_tail(g,False) for u,g in universes(d).items()}
        chosen={(u,model,k):ranked(z,model,k).code.tolist()
                for u,z in cohorts.items() for model in MODELS for k in TOPS}
        # Freeze selection before reading future observations.
        post=read(DATA/f"oos/fold_{day}_post_daily.csv.gz")
        gross=future_matrix(post,d.code.tolist(),calendar[(calendar>t)&(calendar<=end)],VERIFIED_SUSPENSIONS)
        for (u,model,k),codes in chosen.items():
            rows.append(dict(formation=day,universe=u,model=model,k=k,codes="|".join(codes),
                             **portfolio_stats(gross,codes)))
        for u,z in cohorts.items():
            x=gross.reindex(z.code).to_numpy()
            ok=np.isfinite(x).all(axis=1)
            q=z.loc[ok].copy();v=x[ok]
            q["future_return"]=v[:,-1]-1
            q["future_mdd"]=np.max(1-v/np.maximum.accumulate(v,axis=1),axis=1)
            coverage.append(dict(formation=day,universe=u,eligible=len(z),valid=len(q)))
            for c in [*MODELS,"annualized_return",*RETURN_COLUMNS.values(),
                      "last1_positive_share","last3_positive_share","largest_month_positive_share"]:
                corr=q[[c,"future_return","future_mdd"]].corr(method="spearman")
                ics.append(dict(formation=day,universe=u,metric=c,
                    ic_return=float(corr.loc[c,"future_return"]),ic_low_dd=float(-corr.loc[c,"future_mdd"])))
        emit("FOLD",dict(day=day,coverage=[x for x in coverage if x["formation"]==day]))
    rows=pd.DataFrame(rows);ic=pd.DataFrame(ics)
    rows.to_csv(OUT/"oos.csv",index=False)
    ic.to_csv(OUT/"ic.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/"coverage.csv",index=False)
    summary=[]
    for (u,k),g in rows.groupby(["universe","k"]):
        good=g.groupby("formation").status.apply(lambda s:len(s)==len(MODELS) and s.eq("OK").all())
        dates=good[good].index.tolist()
        base=g.loc[g.model.eq("FULL")].set_index("formation")
        for model,v in g.groupby("model"):
            a=v.loc[v.formation.isin(dates)]
            p=v.set_index("formation")
            p=p.loc[p.status.eq("OK")&base.status.eq("OK")]
            delta=p.net_return-base.loc[p.index,"net_return"]
            row=dict(universe=u,k=int(k),model=model,dates=dates,common_folds=len(a),
                     pair_folds=len(p),pair_wins=int((delta>1e-10).sum()),
                     pair_mean_delta=float(delta.mean()) if len(delta) else None)
            if len(a):
                row.update(cagr=float(np.prod(1+a.net_return)**(2/len(a))-1),
                    worst_fold_mdd=float(a.mdd.max()),mean_fold_mdd=float(a.mdd.mean()))
            summary.append(row);emit("SUMMARY",row)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    for (u,c),g in ic.groupby(["universe","metric"]):
        emit("IC",dict(universe=u,metric=c,return_ic=g.ic_return.mean(),low_dd_ic=g.ic_low_dd.mean()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=verify()
    rf=monthly_risk_free(read(DATA/"oos/factors_daily.csv"))
    calendar=complete_calendar(read(DATA/"oos/market_calendar.csv").trade_date,ASOF)
    current(rf,calendar)
    oos(rf,calendar)
    (OUT/"audit.json").write_text(json.dumps(dict(source=source,models=MODELS,weights=[.45,.30,.15,.10],limitations=[
      "monthly truncation excludes last 1/3 COMPLETE months plus both partial boundary intervals; not exact 20/60 sessions",
      "boundary residual combines both incomplete months; cannot attribute to terminal alone",
      "daily exact fixed-start truncation only for verified exported sample; no full market daily ranking",
      "positive log contribution denominator excludes negative months; descriptive not fraud inference",
      "other score axes fixed even in truncated return comparison; this is return-score ablation, not earlier-date trading",
      "historical 1y features only, rolling stress proxy, observed seven folds development evidence",
      "snapshot transaction status, historical eligibility and real fees unknown; no missing NAV fill except verified interior suspension",
      "fold CAGR approximates half-year folds; worst single-fold drawdown not continuous portfolio drawdown"
    ]),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
