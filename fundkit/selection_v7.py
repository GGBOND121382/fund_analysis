"""V7: simple category scores, causal selection, and risk/return frontier.
Historical selection uses current catalogue only (survivor proxy).
No absolute return/drawdown admission gate.
"""
import numpy as np
import pandas as pd
from fundkit.selection_v3 import WEIGHTS8, FUSION3, score_cohort

def pareto_mask(ret, risk):
    """Maximize return, minimize risk. Identical points are retained."""
    r=np.asarray(ret,float); d=np.asarray(risk,float)
    valid=np.isfinite(r)&np.isfinite(d)
    ans=np.zeros(len(r),bool); best=-np.inf
    order=np.flatnonzero(valid)
    order=order[np.lexsort((-r[order],d[order]))]
    k=0
    while k<len(order):
        j=k+1
        while j<len(order) and d[order[j]]==d[order[k]]: j+=1
        group=order[k:j]; high=r[group].max()
        if high>best: ans[group[r[group]==high]]=True
        best=max(best,high); k=j
    return ans

def compositions(n,k):
    if k==1:
        yield (n,); return
    for i in range(n+1):
        for tail in compositions(n-i,k-1): yield (i,)+tail

def score_products(frame):
    """One representative share per product BEFORE percentile ranking.
    Caller must select representative using information known at formation.
    """
    g=frame.sort_values("code").drop_duplicates("product_key").copy()
    g=g[np.isfinite(g[["R","D","A","L","M"]]).all(axis=1)]
    if len(g)<2: return g.iloc[:0]
    g=score_cohort(g.set_index("code")).reset_index()
    for w in WEIGHTS8:
        g[w]=(g["C_"+w]+g["B_"+w])/2
    g["PURE_RETURN"]=g.p_R
    return g

def path_stats(value):
    v=np.asarray(value,float)
    if not len(v) or not np.isfinite(v).all() or np.any(v<=0): return np.nan,np.nan
    return float(v[-1]/v[0]-1),float(np.max(1-v/np.maximum.accumulate(v)))

def choose_rule(rows, default="M0"):
    """Require median paired improvement on both return and basket MDD,
    or equality on one. Same complete formation set for every rule.
    No claim of statistical significance; sparse folds default to M0.
    """
    if rows.empty: return default,"NO_DATA"
    r=rows.pivot(index="formation",columns="rule",values="net_ret").dropna()
    d=rows.pivot(index="formation",columns="rule",values="mdd").reindex(r.index).dropna()
    r=r.reindex(d.index)
    if default not in r or len(r)<3: return default,"INSUFFICIENT_PAIRED_FOLDS"
    candidates=[]
    for rule in r:
        dr=(r[rule]-r[default]).median(); dd=(d[default]-d[rule]).median()
        if dr>=0 and dd>=0 and (dr>0 or dd>0):
            candidates.append((dr,dd,rule))
    if not candidates: return default,"NO_PAIRED_DOMINANCE"
    return sorted(candidates,key=lambda x:(-x[0],-x[1],x[2]))[0][2],"TRAIN_PAIRED_MEDIAN_DOMINANCE"

def factor_verdict(p, sign, horizon, n_min=24):
    """Separate raw-factor rank direction and predictive-level accuracy.
    Nonoverlap phase size is reported; no artificial rejection for lack of data.
    """
    if len(p)<n_min: return dict(status="UNVALIDATED",n=len(p))
    p=p.sort_values("decision")
    raw=float(p.x.corr(p.y,method="spearman"))
    pred=float(p.pred.corr(p.y,method="spearman"))
    e0=np.mean((p.y-p.baseline)**2); e1=np.mean((p.y-p.pred)**2)
    r2=1-e1/e0 if e0>0 else np.nan
    # Only a truly nonoverlapping phase with enough observations can support
    # a stability claim. Do not call inadequate phases wrong-sign.
    phases=[]
    for phase in range(horizon):
        z=p.iloc[phase::horizon]
        if len(z)>=8:
            v=z.x.corr(z.y,method="spearman")
            if np.isfinite(v): phases.append(v)
    return dict(status="EXPLORATORY" if phases else "UNVALIDATED_PHASE",
                n=len(p),raw_ic=raw,pred_ic=pred,r2_oos=r2,
                raw_direction_ok=bool(np.isfinite(raw) and (sign==0 or raw*sign>0)),
                phase_n=len(phases),phase_median=float(np.median(phases)) if phases else np.nan,
                level_prediction_positive=bool(np.isfinite(r2) and r2>0))
