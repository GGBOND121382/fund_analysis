"""Causal factor diagnostics and portfolio risk-frontier primitives (research only).
No fitted parameter is a live trading instruction. Every label must be complete
before a forecast is made. Returns are economic total-return NAV proxies.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def forward_samples(nav, signal, rf, months, nav_lag=1):
    """Monthly decision dates from the reference RF calendar.
    signal is indexed by first day actually available (not observation date).
    Decision at start of reference session, entry at first subsequent NAV date.
    Labels are cumulative log excess returns; RF must cover entire holding interval.
    nav_lag is a conservative session-level information proxy, not verified QDII publication.
    """
    if months < 1 or nav_lag < 1:
        raise ValueError("positive horizon and lag required")
    nav = nav.dropna().sort_index()
    nav = nav[~nav.index.duplicated(keep="last")]
    nav = nav[nav > 0]
    rf = rf.sort_index()
    rf = rf[~rf.index.duplicated(keep="last")]
    # Preserve missing RF observations in the reference calendar; do not turn
    # missing daily risk-free returns into implicit zero returns.
    signal = signal.dropna().sort_index()
    signal = signal[~signal.index.duplicated(keep="last")]
    if nav.empty or rf.empty or signal.empty:
        return pd.DataFrame(columns=["decision","entry","end","known_end","x","y"])
    # First reference trading session of each month; a signal available that day
    # can be used. NAV-derived factors must be shifted before calling this routine.
    decisions = rf.index.to_series().groupby(rf.index.to_period("M")).first()
    rows = []
    for t in decisions:
        a = nav.index.searchsorted(t, side="left")
        b = nav.index.searchsorted(t + pd.DateOffset(months=months), side="left")
        k = signal.index.searchsorted(t, side="right") - 1
        if k < 0 or a >= len(nav) or b >= len(nav) or b <= a:
            continue
        start, end = nav.index[a], nav.index[b]
        if start < t or end <= start:
            continue
        # Delay label availability by at least nav_lag reference sessions.
        avail_i = rf.index.searchsorted(end, side="right") + nav_lag - 1
        if avail_i >= len(rf):
            continue
        rates = rf.loc[(rf.index > start) & (rf.index <= end)]
        if (len(rates) == 0 or start < rf.index[0] or end > rf.index[-1]
                or not np.isfinite(rates.to_numpy()).all() or (rates <= -1).any()):
            continue
        y = np.log(nav.iloc[b] / nav.iloc[a]) - np.log1p(rates.to_numpy()).sum()
        x = float(signal.iloc[k])
        if np.isfinite(x) and np.isfinite(y):
            rows.append((t,start,end,rf.index[avail_i],x,y))
    return pd.DataFrame(rows,columns=["decision","entry","end","known_end","x","y"])


def walk_forward(samples, min_train=24, direction=0):
    """Expanding one-factor regression vs historical mean, with purged labels.
    direction: +1/-1 = economic sign restriction; 0 = unconstrained.
    Restriction is imposed before testing, never chosen using outer returns.
    """
    s = samples.sort_values("decision")
    rows = []
    for r in s.itertuples(index=False):
        tr = s[(s.known_end < r.decision) & (s.decision < r.decision)]
        if len(tr) < min_train:
            continue
        x = tr.x.to_numpy(float)
        y = tr.y.to_numpy(float)
        xbar, ybar = x.mean(), y.mean()
        den = np.dot(x-xbar,x-xbar)
        if den <= 1e-15:
            continue
        beta = float(np.dot(x-xbar,y-ybar)/den)
        if direction and beta*direction < 0:
            beta = 0.
        pred = ybar + beta*(r.x-xbar)
        rows.append(dict(decision=r.decision,entry=r.entry,end=r.end,
                         known_end=r.known_end,n_train=len(tr),train_last=tr.known_end.max(),
                         x=r.x,y=r.y,baseline=ybar,pred=pred,beta=beta))
    return pd.DataFrame(rows,columns=["decision","entry","end","known_end","n_train",
                                        "train_last","x","y","baseline","pred","beta"])


def forecast_metrics(p):
    if p.empty:
        return dict(status="DATA_BLOCKED",n=0,r2_oos=np.nan,mse_base=np.nan,mse_model=np.nan,
                    sign_hit=np.nan,rank_ic=np.nan,mean_beta=np.nan)
    y, pred, base = (p[k].to_numpy(float) for k in ("y","pred","baseline"))
    e0, e1 = np.mean((y-base)**2), np.mean((y-pred)**2)
    return dict(status="EXPLORATORY",n=len(p),r2_oos=1-e1/e0 if e0>0 else np.nan,
                mse_base=e0,mse_model=e1,sign_hit=float(np.mean((pred>0)==(y>0))),
                rank_ic=p[["pred","y"]].corr(method="spearman").iloc[0,1],
                mean_beta=float(p.beta.mean()))


def event_study(nav, rf, dates, horizons=(5,10,20,60,120), fee_buy=0., fee_sell=0.):
    """Exit event attribution from actual execution NAV to observed future NAV.
    Exit to cash then buy back; no overlapping event independence assumption.
    Fixed horizon is a counterfactual, not actual recovery attribution.
    """
    nav=nav.dropna().sort_index()
    nav=nav[nav>0]
    rows=[]
    for t in pd.to_datetime(dates):
        i=nav.index.searchsorted(t)
        if i>=len(nav) or nav.index[i]!=t:
            continue
        for h in horizons:
            if i+h>=len(nav):
                continue
            end=nav.index[i+h]
            rates=rf.loc[(rf.index>t)&(rf.index<=end)]
            if (t<rf.index.min() or end>rf.index.max() or rates.empty
                    or not np.isfinite(rates.to_numpy()).all() or (rates<=-1).any()):
                continue
            asset=float(nav.iloc[i+h]/nav.iloc[i]-1)
            cash=float(np.prod(1+rates)-1)
            net=(1-fee_sell)*(1+cash)*(1-fee_buy)-(1+asset)
            path=nav.iloc[i:i+h+1]/nav.iloc[i]-1
            rows.append(dict(exit=t,end=end,h=h,asset_return=asset,cash_return=cash,
                             net_exit_advantage=net,avoided_trough=-min(0.,float(path.min())),
                             missed_peak=max(0.,float(path.max()))))
    return pd.DataFrame(rows)


def risk_contributions(weights, covariance):
    w=np.asarray(weights,float); S=np.asarray(covariance,float)
    sigma=float(np.sqrt(max(0.,w@S@w)))
    if sigma<=0:
        return np.zeros_like(w)
    return w*(S@w)/sigma


def scale_to_defensive(base, risky, scale):
    """Move the removed risky weight to the existing defensive allocation.
    No leverage, no shorting; scale=1 reproduces the frozen base.
    """
    w=np.asarray(base,float).copy(); risky=np.asarray(risky,bool)
    if not (0<=scale<=1) or np.any(w<0) or not np.isclose(w.sum(),1):
        raise ValueError("invalid long-only weights or scale")
    removed=w[risky].sum()*(1-scale)
    if w[~risky].sum()<=0:
        raise ValueError("no defensive asset")
    w[risky]*=scale
    w[~risky]*=(1+removed/w[~risky].sum())
    return w


def path_metrics(returns):
    r=np.asarray(returns,float)
    if len(r)==0 or not np.isfinite(r).all() or np.any(r<=-1):
        return np.nan,np.nan
    wealth=np.r_[1.,np.cumprod(1+r)]
    return float(wealth[-1]**(252/len(r))-1),float(np.max(1-wealth/np.maximum.accumulate(wealth)))


def risk_frontier(train_returns, base, risky, budget=.04):
    """Training-only long-only static exposure frontier. No claim of an MDD guarantee.
    Candidate scales resolve to 1 percentage point of risky exposure multiplier;
    the selected value is the observed training return-maximizer under budget.
    A static frictionless return proxy, NOT a DCA or execution simulation.
    """
    R=np.asarray(train_returns,float)
    if R.ndim!=2 or len(R)<252 or not np.isfinite(R).all():
        return pd.DataFrame()
    S=np.cov(R,rowvar=False)
    rows=[]
    for k in range(101):
        w=scale_to_defensive(base,risky,k/100)
        cagr,mdd=path_metrics(R@w)
        rc=risk_contributions(w,S)
        rows.append(dict(scale=k/100,cagr=cagr,mdd=mdd,feasible=bool(mdd<=budget),
                         annual_vol=float(np.sqrt(max(0.,w@S@w)*252)),
                         risky_rc=float(rc[np.asarray(risky,bool)].sum()*np.sqrt(252))))
    return pd.DataFrame(rows)
