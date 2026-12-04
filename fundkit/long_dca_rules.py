"""Frozen long-term DCA research specification. No learned weights."""
from __future__ import annotations
import numpy as np
import pandas as pd

# All amounts include the existing subscriptions; 305 is not extra budget.
SLEEVES = {
 "policy": (.20, ["009615"], "bond", .005, .025),
 "short": (.10, ["016662"], "bond", .005, .025),
 "pure": (.15, ["002175"], "bond", .015, .03),
 "csi": (.10, ["110020"], "china", .10, .20),
 "active1": (.045, ["002849"], "china", .10, .20),
 "active2": (.04, ["001069"], "china", .10, .20),
 "active3": (.04, ["004496"], "china", .10, .20),
 "active4": (.025, ["001148"], "china", .10, .20),
 "nasdaq": (.045, ["019736","539001","019441","019172","016452"], "foreign", .10, .20),
 "sp500": (.08, ["017641"], "foreign", .10, .20),
 "spew": (.075, ["096001"], "foreign", .10, .20),
 "gold": (.10, ["000218"], "gold", .08, .15),
}
FIXED={"019736":10,"539001":10,"019441":5,"019172":10,"016452":10,
       "017641":10,"096001":50,"110020":100,"000218":100}
CODE_TO_SLEEVE={c:k for k,(_,cs,*_) in SLEEVES.items() for c in cs}
CODES=list(CODE_TO_SLEEVE)
BASE=pd.Series({k:v[0] for k,v in SLEEVES.items()})
GROUP={k:v[2] for k,v in SLEEVES.items()}
BOUNDS={"bond":(.35,.55),"china":(.15,.35),"foreign":(.10,.30),"gold":(.05,.15)}
REP={k:v[1][0] for k,v in SLEEVES.items()}
REP["nasdaq"]="539001"
# Input series are asset-specific raw observations, not fitted scores.
# Delta columns must be calculated using observations actually available at the time.
# yield/ERP/PB etc units must remain consistent over time; yield/ERP are decimals.
FACTORS={
 "policy": {"V":{"yield":1},"E":{"yield_chg20":-1}},
 "short":{"V":{"yield":1,"credit_spread":1},"E":{"yield_chg20":-1,"dr007_chg20":-1}},
 "pure":{"V":{"yield":1,"term_spread":1},"E":{"yield_chg20":-1,"dr007_chg20":-1}},
 "csi":{"V":{"erp":1,"pb":-1},"E":{"eps_yoy":1}},
 "nasdaq":{"V":{"pe":-1},"E":{"eps_yoy":1,"real_yield_chg20":-1}},
 "sp500":{"V":{"erp":1},"E":{"eps_yoy":1}},
 "spew":{"V":{"erp":1},"E":{"eps_yoy":1}},
 "gold":{"V":{"real_yield":-1},"E":{"real_yield_chg20":-1,"usd_chg20":-1}},
 **{k:{"V":{"erp":1,"pb":-1},"E":{"eps_yoy":1}} for k in ("active1","active2","active3","active4")}
}
# Additional independent macro stress, separate from attractiveness.
STRESS={"short":{"credit_spread_chg20":-1},"pure":{"credit_spread_chg20":-1}}
# M0 fixed budget, M1 cash-flow balance, M2 value, M3 momentum, M4 macro,
# M5 profit, M6 loss, M7 both, M8 portfolio risk.
MODELS={f"M{i}":dict(dynamic=i>0,V=i>=2,M=i>=3,E=i>=4,
                      profit=i in (5,7,8),loss=i in (6,7,8),risk=i==8)
        for i in range(9)}

# Predeclared alternatives, not optimized using the realized returns.
# Each category preserves the B portfolio's internal relative proportions.
STRATEGIC={
 "A":(.60,.10,.10,.10,.10),
 "B":(.45,.10,.15,.20,.10),
 "C":(.30,.15,.20,.20,.15),
 "D":(.20,.15,.30,.25,.10),
 "E":(.30,.10,.15,.30,.15),
 "F":(.30,.10,.30,.20,.10),
}
def strategic_base(name="B"):
    amounts=STRATEGIC[name]
    buckets=[["policy","short","pure"],["csi"],
             ["active1","active2","active3","active4"],
             ["nasdaq","sp500","spew"],["gold"]]
    w=BASE.copy()
    for amount,keys in zip(amounts,buckets):
        w.loc[keys]=amount*BASE.loc[keys]/BASE.loc[keys].sum()
    return w

def scenario_bounds(base):
    out={}
    for g in BOUNDS:
        center=sum(base[k] for k in base.index if GROUP[k]==g)
        band=.05 if g=="gold" else .10
        out[g]=(max(0.,center-band),min(1.,center+band))
    return out

# Missing data is not silently imputed. Core is a distinct, predeclared model:
# use available ERP instead of redundant PB, no US valuation/earnings signal;
# exclude the original CPI-based real-rate series (publication bug).
# US_PROXY adds a shared US-market signal, not an estimate of index-specific PE.
from copy import deepcopy
CORE_FACTORS=deepcopy(FACTORS)
for k in ("csi","active1","active2","active3","active4"):
    CORE_FACTORS[k]["V"]={"erp":1}
for k in ("nasdaq","sp500","spew"):
    CORE_FACTORS[k]={"V":{},"E":{}}
CORE_FACTORS["gold"]={"V":{},"E":{"usd_chg20":-1}}
US_PROXY_FACTORS=deepcopy(CORE_FACTORS)
for k in ("nasdaq","sp500","spew"):
    US_PROXY_FACTORS[k]={"V":{"us_market_pe":-1},"E":{"us_market_eps_yoy":1}}
PROFILES={"strict":FACTORS,"core":CORE_FACTORS,"us_proxy":US_PROXY_FACTORS}
# Optional real-rate model requires new, publication-safe TIPS series.
TIPS_FACTORS=deepcopy(US_PROXY_FACTORS)
TIPS_FACTORS["nasdaq"]["E"]["tips_chg20"]=-1
TIPS_FACTORS["gold"]["V"]={"tips":-1}
TIPS_FACTORS["gold"]["E"]["tips_chg20"]=-1
PROFILES["us_tips"]=TIPS_FACTORS
MODELS.update({
 "I_M":dict(dynamic=True,V=False,M=True,E=False,profit=False,loss=False,risk=False),
 "I_V":dict(dynamic=True,V=True,M=False,E=False,profit=False,loss=False,risk=False),
 "I_E":dict(dynamic=True,V=False,M=False,E=True,profit=False,loss=False,risk=False),
 "I_R":dict(dynamic=True,V=False,M=False,E=False,profit=False,loss=False,risk=True),
 "I_P":dict(dynamic=True,V=False,M=False,E=False,profit=True,loss=False,risk=False),
})

def bounded_weights(scores,lam=.25,base=None,bounds=None):
    base=BASE if base is None else base
    bounds=BOUNDS if bounds is None else bounds
    raw=base*(1+lam*pd.Series(scores,index=base.index,dtype=float))
    if not (0<=lam<=.5) or not np.isfinite(raw).all() or (raw<=0).any():
        raise ValueError("bad weights/scores")
    g=pd.Series({k:raw[[s for s in base.index if GROUP[s]==k]].sum() for k in bounds})
    normalized=raw/raw.sum()
    if all(bounds[k][0]-1e-12<=g[k]/raw.sum()<=bounds[k][1]+1e-12 for k in g.index):
        return normalized
    # Find common multiplier with clipping, then preserve within-group proportions.
    lo,hi=0.,10.
    for _ in range(48):
        mid=(lo+hi)/2
        total=sum(np.clip(mid*g[k],*bounds[k]) for k in g.index)
        if total<1:lo=mid
        else:hi=mid
    result=raw.copy()
    for k in g.index:
        idx=[s for s in base.index if GROUP[s]==k]
        result.loc[idx]*=np.clip((lo+hi)/2*g[k],*bounds[k])/g[k]
    if not np.isclose(result.sum(),1):raise ValueError("weight sum")
    return result

def percentile_score(history,now,direction):
    h=np.asarray(history,dtype=float)
    if len(h)<104 or not np.isfinite(h).all() or not np.isfinite(now):
        return None
    return float(direction*(2*((h<now).sum()+.5*(h==now).sum())/len(h)-1))

def allocate(budget,capacity,preference):
    """Waterfill; never overspend or exceed deficit/cap. Cash remainder stays cash."""
    c=np.maximum(0.,np.asarray(capacity,float))
    p=np.maximum(0.,np.asarray(preference,float))
    if not np.isfinite(c).all() or not np.isfinite(p).all() or not np.isfinite(budget) or budget<0:
        raise ValueError("invalid allocation")
    a=np.zeros_like(c); remain=float(budget)
    for _ in range(len(c)+1):
        eligible=(c-a>1e-8)&(p>0)
        if remain<1e-8 or not eligible.any():break
        q=np.where(eligible,p,0.)
        x=np.minimum(c-a,remain*q/q.sum())
        a+=x;remain=max(0.,budget-a.sum())
    return a

def risk_target(dd):
    return 3 if dd>=.12 else 2 if dd>=.10 else 1 if dd>=.08 else 0

class RiskState:
    def __init__(self):
        self.level=0;self.recovery=0
    def update(self,dd):
        desired=risk_target(dd)
        before=self.level
        if desired>self.level:self.level=desired;self.recovery=0
        elif desired<self.level:
            self.recovery+=1
            if self.recovery>=10:self.level-=1;self.recovery=0
        else:self.recovery=0
        return self.level>before
    @property
    def multiplier(self):return (1.,.90,.75,.50)[self.level]

class LossState:
    def __init__(self):
        self.bad=0;self.good=0;self.latched=False;self.last=None
    def update(self,score,mark):
        if mark==self.last:return False
        self.last=mark
        if score is None:self.bad=self.good=0;return False
        self.bad=self.bad+1 if score==3 else 0
        self.good=self.good+1 if score<=1 else 0
        if self.good>=10:self.latched=False
        if self.bad>=5 and not self.latched:self.latched=True;return True
        return False
