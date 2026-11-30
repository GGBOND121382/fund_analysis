"""M0 tail-concentration audit. No optimization of the fixed score weights."""
import numpy as np
import pandas as pd
from fundkit.m0_score_research import percentile, build_scores

MODELS=["FULL","COMPLETE","DROP1","DROP3","MEDIAN3","BLEND"]
RETURN_COLUMNS={"COMPLETE":"complete_ann","DROP1":"drop1_ann",
                "DROP3":"drop3_ann","MEDIAN3":"median3_ann"}


def tail_metrics(monthly, cutoff):
    m=monthly[["code","month","monthly_return"]].copy()
    if m.duplicated(["code","month"]).any():
        raise ValueError("duplicate month")
    m["month"]=pd.PeriodIndex(m.month,freq="M")
    if len(m) and m.month.max()>=pd.Timestamp(cutoff).to_period("M"):
        raise ValueError("partial/future month")
    m=m.sort_values(["code","month"]).reset_index(drop=True)
    if not np.isfinite(m.monthly_return).all() or (m.monthly_return<=-1).any():
        raise ValueError("invalid return")
    m["x"]=np.log1p(m.monthly_return)
    m["pos"]=m.x.clip(lower=0)
    g=m.groupby("code",sort=False)
    d=g.agg(n=("x","size"),total_log=("x","sum"),positive_log=("pos","sum"),
            largest_month_log=("x","max"),start=("month","min"),end=("month","max"))
    if ((d.end.astype("int64")-d.start.astype("int64")+1)!=d.n).any() or (d.n<5).any():
        raise ValueError("noncontiguous or insufficient complete-month history")
    d["complete_ann"]=np.expm1(12*d.total_log/d.n)
    d["last1_log"]=g.x.last()
    for k in (1,3):
        last=g.tail(k).groupby("code").agg(log=("x","sum"),positive=("pos","sum"))
        d[f"last{k}_log"]=last.log
        d[f"drop{k}_ann"]=np.expm1(12*(d.total_log-last.log)/(d.n-k))
        d[f"last{k}_positive_share"]=last.positive/d.positive_log.where(d.positive_log>0)
    d["largest_month_positive_share"]=d.largest_month_log.clip(lower=0)/d.positive_log.where(d.positive_log>0)
    d["largest_month"]=m.loc[g.x.idxmax()].set_index("code").month.astype(str)
    rolling=g.x.rolling(3,min_periods=3).sum().reset_index(level=0,drop=True)
    m["rolling3"]=rolling
    d["median3_ann"]=np.expm1(4*m.groupby("code").rolling3.median())
    return d.drop(columns=["start","end"]).reset_index()


def score_tail(cohort,actual_shock):
    z=build_scores(cohort,actual_shock=actual_shock)
    z["FULL"]=z.NEAR_RETURN
    # Boundary residual includes BOTH initial and terminal incomplete months.
    # It is not attributable to the last month without daily data.
    z["boundary_log"]=np.log1p(z.period_return)-z.total_log
    risk=z.FULL-.45*z.P_R
    for model,col in RETURN_COLUMNS.items():
        z["P_"+model]=percentile(z[col])
        z[model]=risk+.45*z["P_"+model]
    # Keep half of full-window return signal, half robust typical return.
    z["BLEND"]=risk+.45*(z.P_R+z.P_MEDIAN3)/2
    return z


def daily_tail(dates,values,cutoff,horizon,expected_return,calendar):
    """Exact fixed-start truncation for sample funds with verified baseline.

    Cut off at the market date 20/60 sessions before as-of. Use last
    available NAV on/before cut, never a future quote.
    """
    from fundkit.industry_rank import NavPath, nav_quality_issue
    n=NavPath(pd.DatetimeIndex(dates),np.asarray(values,dtype=float))
    t=pd.Timestamp(cutoff); begin=t-pd.DateOffset(months=horizon)
    i,j=n.right(begin),n.right(t)
    if i<0 or j<=i or n.day(begin)-n.days[i]>7 or n.day(t)-n.days[j]>7:
        return {"status":"INSUFFICIENT_COVERAGE"}
    v=n.value[i:j+1]
    if nav_quality_issue(v) or np.any(n.gaps[i:j]>14):
        return {"status":"NAV_QUALITY_REVIEW"}
    ret=v[-1]/v[0]-1
    if not np.isclose(ret,expected_return,rtol=1e-7,atol=1e-9):
        return {"status":"BASELINE_MISMATCH","observed_return":float(ret)}
    x=np.diff(np.log(v))
    pos=np.maximum(x,0); total=pos.sum()
    k=int(np.argmax(x))
    out={"status":"OK","largest_daily_gain":float(np.expm1(x[k])),
         "largest_gain_date":str(n.dates[i+k+1].date()),
         "largest_day_positive_share":float(pos[k]/total) if total>0 else None,
         "top5_days_positive_share":float(np.sort(pos)[-5:].sum()/total) if total>0 else None}
    days=pd.DatetimeIndex(calendar); days=days[days<=t]
    for length in (20,60):
        if len(days)<=length:continue
        cut=days[-length-1]; q=n.right(cut)
        if q<=i or n.day(cut)-n.days[q]>7:continue
        years=(n.days[q]-n.days[i])/365.2425
        out.update({f"cut{length}_date":str(n.dates[q].date()),
                    f"cut{length}_ann":float(np.expm1(np.log(n.value[q]/n.value[i])/years)),
                    f"tail{length}_return":float(n.value[j]/n.value[q]-1),
                    f"tail{length}_positive_share":float(pos[q-i:].sum()/total) if total>0 else None})
    return out
