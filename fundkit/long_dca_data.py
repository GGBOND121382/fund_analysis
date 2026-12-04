"""Point-in-time data contract for DCA experiments; strict, no neutral imputation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from fundkit.long_dca_rules import CODES, FACTORS, PROFILES, STRESS, REP, percentile_score

def timestamp(series):
    # Explicit naive timestamps are interpreted as China local time.
    def one(x):
        t=pd.Timestamp(x)
        if pd.isna(t):raise ValueError("missing timestamp")
        return t.tz_localize("Asia/Shanghai") if t.tzinfo is None else t.tz_convert("Asia/Shanghai")
    return pd.DatetimeIndex([one(x) for x in series])

def read_inputs(nav_path,factor_path,calendar_path,rf_path,allow_proxy=False):
    n=pd.read_csv(nav_path,dtype={"code":str})
    c=pd.read_csv(calendar_path)
    days=pd.DatetimeIndex(pd.to_datetime(c["date"])).normalize()
    if days.has_duplicates or not days.is_monotonic_increasing:raise ValueError("bad calendar")
    if not {"code","date","nav","published_at","source","quality"}.issubset(n):raise ValueError("bad NAV schema")
    n=n[n.code.isin(CODES)].copy()
    n["date"]=pd.to_datetime(n.date).dt.normalize()
    n["pub"]=timestamp(n.published_at)
    n["nav"]=pd.to_numeric(n.nav,errors="raise")
    if n.duplicated(["code","date"]).any() or not np.isfinite(n.nav).all() or (n.nav<=0).any():raise ValueError("bad NAV")
    if (n.pub.dt.tz_localize(None)<n.date).any():raise ValueError("NAV publication before observation")
    if not set(CODES).issubset(n.code):raise ValueError("missing funds: "+str(set(CODES)-set(n.code)))
    check_quality(n,allow_proxy)
    f=None
    if factor_path and factor_path.is_file():
        f=pd.read_csv(factor_path)
        req={"sleeve","factor","observed_at","published_at","value","source","quality"}
        if not req.issubset(f):raise ValueError("bad factor schema")
        f["obs"]=timestamp(f.observed_at)
        f["pub"]=timestamp(f.published_at)
        f["value"]=pd.to_numeric(f.value,errors="raise")
        if f.duplicated(["sleeve","factor","obs","pub"]).any() or not np.isfinite(f.value).all() or (f.pub<f.obs).any():raise ValueError("bad factor data")
        check_quality(f,allow_proxy)
    rf=None
    if rf_path and rf_path.is_file():
        rf=pd.read_csv(rf_path)
        rf["date"]=pd.to_datetime(rf.date).dt.normalize()
        rf["pub"]=timestamp(rf.published_at)
        rf["rf_daily"]=pd.to_numeric(rf.rf_daily,errors="raise")
        if rf.date.duplicated().any() or not np.isfinite(rf.rf_daily).all() or (rf.rf_daily<=-1).any() or (rf.pub.dt.tz_localize(None)<rf.date).any():raise ValueError("bad RF")
        check_quality(rf,allow_proxy)
    return n,f,days,rf

def check_quality(f,allow_proxy):
    if not {"source","quality"}.issubset(f) or f[["source","quality"]].isna().any().any():raise ValueError("missing provenance")
    if not f.quality.isin(["PIT","PROXY"]).all():raise ValueError("unknown quality")
    if not allow_proxy and f.quality.ne("PIT").any():raise ValueError("proxy input requires --allow-proxy")

def cutoff(day):
    return pd.Timestamp(day).tz_localize("Asia/Shanghai")+pd.Timedelta(hours=14,minutes=55)

class Signals:
    def __init__(self,n,f,rf,profile='strict'):
        self.profile=profile
        self.factors=PROFILES[profile]
        self.nav={c:g.sort_values("date") for c,g in n.groupby("code")}
        self.f={} if f is None else {(k,x):g.sort_values(["obs","pub"]) for (k,x),g in f.groupby(["sleeve","factor"])}
        self.rf=rf
        self.cache={}
    def visible(self,c,t):
        return self.nav[c].loc[(self.nav[c].pub<=t)&(self.nav[c].date<t.tz_localize(None).normalize())]
    def macro_score(self,k,x,direction,t):
        g=self.f.get((k,x))
        if g is None:return None
        g=g.loc[(g.pub<=t)&(g.obs<=t)&(g.obs>=t-pd.DateOffset(years=5))].drop_duplicates("obs",keep="last")
        if g.empty:return None
        # Monthly/quarterly observations may be carried to week-end only once published.
        # Staleness: 45d daily market series, 150d EPS series.
        monthly=x.startswith("us_market_")
        if t-g.obs.iloc[-1]>pd.Timedelta(days=180 if monthly else (150 if x=="eps_yoy" else 45)):return None
        if monthly:
            # One actual observation per month, no weekly forward-fill padding.
            m=g.assign(month=g.obs.dt.tz_localize(None).dt.to_period("M")).drop_duplicates("month",keep="last")
            h=m.value.iloc[:-1].to_numpy()
            if len(h)<24:return None
            return float(direction*(2*((h<m.value.iloc[-1]).sum()+.5*(h==m.value.iloc[-1]).sum())/len(h)-1))
        # Sample weekly as-of values from distinct observation dates; never duplicate a
        # monthly vintage into 104 pretend independent observations.
        week=g.assign(week=g.obs.dt.tz_localize(None).dt.to_period("W")).drop_duplicates("week",keep="last")
        # EPS requires >=8 distinct releases and >=2 years, allowing quarterly sources.
        if x=="eps_yoy":
            h=week.value.iloc[:-1].to_numpy()
            if len(h)<8 or week.obs.iloc[-1]-week.obs.iloc[0]<pd.Timedelta(days=730):return None
            return float(direction*(2*((h<week.value.iloc[-1]).sum()+.5*(h==week.value.iloc[-1]).sum())/len(h)-1))
        return percentile_score(week.value.iloc[:-1],week.value.iloc[-1],direction)
    def weekly(self,k,t):
        key=(k,t.tz_localize(None).to_period("W"))
        if key in self.cache:return self.cache[key]
        v={}
        for dim in ("V","E"):
            vals=[self.macro_score(k,x,sgn,t) for x,sgn in self.factors[k][dim].items()]
            v[dim]=float(np.mean(vals)) if vals and all(x is not None for x in vals) else None
        z=self.visible(REP[k],t)
        v["M"]=None
        min_obs=253 if self.profile=="strict" else 127
        if self.rf is not None and len(z)>=min_obs:
            rf=self.rf.loc[self.rf.pub<=t].set_index("date").rf_daily.sort_index()
            p=z.nav.to_numpy()
            signs=[]
            for h in (63,126,252):
                if len(z)<=h:break
                days=rf.loc[(rf.index>z.date.iloc[-h-1])&(rf.index<=z.date.iloc[-1])]
                if len(days)<.90*h:break
                signs.append(np.sign(p[-1]/p[-h-1]-np.prod(1+days.to_numpy())))
            if len(signs)==3 or (self.profile!="strict" and len(signs)==2 and len(z)<253):v["M"]=float(np.mean(signs))
            v["momentum_horizons"]=len(signs)
        self.cache[key]=v
        return v
    def stress(self,k,t):
        vals=[self.macro_score(k,x,sgn,t) for x,sgn in STRESS.get(k,{}).items()]
        if not vals:return 1.
        return min(vals) if all(x is not None for x in vals) else None
