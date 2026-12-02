"""Fixed allocation selection rules. Historical categories and name prefixes
are proxies, not point-in-time holdings, managers, or distribution status."""
import re
import numpy as np
import pandas as pd

MODELS=("A_TOP7","B_92_8","C_DIVERSIFIED","D_BONDS")
DEFENSIVE={"中长纯债","短债/中短债","利率债","信用债","指数型-固收"}
EQUITY={"混合型-灵活","混合型-偏股","股票型","指数型-股票","混合型-平衡"}
# Deliberately conservative proxy: first two characters of current fund name,
# not authoritative manager identity. Never use future returns to select.
def company_proxy(name):
    return str(name).strip()[:2]

def eligible_otc(z):
    """Conservative name/category proxy; historical channel evidence absent."""
    n=z.name.fillna("")
    locked=n.str.contains(r"滚动|持有|定开|定期|封闭",regex=True)
    listed=(n.str.contains("ETF",case=False)&~n.str.contains("联接"))|n.str.contains("REIT",case=False)|z.group.str.contains("REIT",case=False,na=False)
    return z.loc[~(locked|listed)].copy()


def classify(z):
    z=z.copy()
    z["company_proxy"]=z.name.map(company_proxy)
    z["bond"]=z.group.isin(DEFENSIVE)&~z.name.str.contains("转债|可转换",regex=True,na=False)
    z["equity"]=z.group.isin(EQUITY)&~z.name.str.contains("QDII|海外|港元|美元",case=False,regex=True,na=False)
    # Category + explicit name, not actual portfolio duration.
    z["short_policy"]=z.bond&z.name.str.contains(r"(?:0\s*[-至－—]\s*[123]|1\s*[-至－—]\s*3)\s*年",regex=True,na=False)&z.name.str.contains("政金|政策性金融|国开|农发|进出口",regex=True,na=False)
    z["short"]=z.bond&z.group.eq("短债/中短债")&~z.short_policy
    z["rate"]=z.bond&z.group.eq("利率债")&~z.short_policy
    z["pure"]=z.bond&z.group.isin(["中长纯债","信用债"])&~z.short_policy
    z["consensus"]=(z.FULL.rank(ascending=False,method="average")+z.BLEND.rank(ascending=False,method="average"))/2
    return z.sort_values(["consensus","code"])

def select(z,model):
    z=classify(eligible_otc(z))
    used=set(); companies=set(); result=[]
    def pick(mask,weight,sleeve,distinct=False):
        q=z.loc[mask&~z.code.isin(used)]
        if distinct:q=q.loc[~q.company_proxy.isin(companies)]
        if q.empty:return False
        a=q.iloc[0]
        result.append(dict(code=a.code,name=a["name"],group=a.group,weight=weight,sleeve=sleeve,
                           company_proxy=a.company_proxy,consensus=float(a.consensus)))
        used.add(a.code);companies.add(a.company_proxy)
        return True
    if model=="A_TOP7":
        specs=[(pd.Series(True,index=z.index),1/7,"unconstrained")]*7
    elif model=="B_92_8":
        specs=[(z.bond,w,"bond") for w in (.25,.20,.20,.17,.10)]+[(z.equity,w,"equity") for w in (.05,.03)]
    elif model in ("C_DIVERSIFIED","D_BONDS"):
        specs=[(z.short,.25,"short"),(z.short_policy,.20,"short_policy"),(z.rate,.20,"rate"),
               (z.pure,.17,"pure"),(z.pure,.10,"pure")]
        if model=="C_DIVERSIFIED":
            specs += [(z.equity,.05,"equity"),(z.equity,.03,"equity")]
        else:
            specs=[(m,w/.92,s) for m,w,s in specs]
    else:raise ValueError(model)
    for mask,w,sleeve in specs:
        if not pick(mask,w,sleeve,model in ("C_DIVERSIFIED","D_BONDS")):
            return None
    return result

def wealth_path(gross,selection,fee=.001):
    if not selection:return None,{"status":"NO_ELIGIBLE_SLEEVE"}
    codes=[x["code"] for x in selection];weights=np.array([x["weight"] for x in selection])
    if len(set(codes))!=len(codes) or not np.isclose(weights.sum(),1):
        raise ValueError("invalid selection")
    x=gross.reindex(codes).to_numpy(dtype=float)
    good=np.isfinite(x).all(axis=1)
    if not good.all():
        return None,{"status":"REJECTED_MISSING_OUTCOME","missing_codes":[c for c,v in zip(codes,good) if not v]}
    w=weights@x*(1-fee/2);w[-1]*=(1-fee/2);w=np.r_[1.,w]
    return w,dict(status="OK",net_return=float(w[-1]-1),mdd=float(np.max(1-w/np.maximum.accumulate(w))))

def summarize_path(paths):
    # Chain only adjacent available folds, never bridge unknown periods.
    w=np.array([1.])
    for p in paths:w=np.r_[w,w[-1]*p[1:]]
    return dict(cagr=float(w[-1]**(2/len(paths))-1),
                mdd=float(np.max(1-w/np.maximum.accumulate(w))),total_return=float(w[-1]-1))
