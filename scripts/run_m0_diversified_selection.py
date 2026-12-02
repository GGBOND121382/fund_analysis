#!/usr/bin/env python3
"""Seven historical formation folds: compare selection rules, not fit weights."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_debug_data_20261127 import DATA, ASOF, read, verify
from run_m0_tail_audit import cohort
from run_oos_model_comparison import FORMATION_DATES
from fundkit.m0_score_research import monthly_risk_free, future_matrix
from fundkit.m0_tail_audit import score_tail
from fundkit.oos_calendar import complete_calendar, VERIFIED_SUSPENSIONS
from fundkit.m0_diversified_selection import MODELS, select, wealth_path, summarize_path, eligible_otc

OUT=Path(__file__).resolve().parents[1]/"artifacts/m0_diversified_selection"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=verify()
    rf=monthly_risk_free(read(DATA/"oos/factors_daily.csv"))
    cal=complete_calendar(read(DATA/"oos/market_calendar.csv").trade_date,ASOF)
    rows=[];picks=[];paths={}
    for day in FORMATION_DATES:
        t=pd.Timestamp(day);end=t+pd.DateOffset(months=6)
        f=read(DATA/f"oos/fold_{day}_pre_features.csv.gz")
        m=read(DATA/f"oos/fold_{day}_pre_monthly.csv.gz")
        d=cohort(f,m,t,rf)
        z=score_tail(eligible_otc(d),False)
        # All decisions frozen before opening outcome file.
        selected={model:select(z,model) for model in MODELS}
        codes=sorted({x["code"] for s in selected.values() if s for x in s})
        post=read(DATA/f"oos/fold_{day}_post_daily.csv.gz")
        gross=future_matrix(post,codes,cal[(cal>t)&(cal<=end)],VERIFIED_SUSPENSIONS)
        for model,s in selected.items():
            if s:picks.extend(dict(formation=day,model=model,**x) for x in s)
            path,stats=wealth_path(gross,s)
            row=dict(formation=day,model=model,**stats)
            rows.append(row)
            if path is not None:paths[(day,model)]=path
            print("FOLD",json.dumps(dict(**row,selection=s),ensure_ascii=False),flush=True)
    rows=pd.DataFrame(rows)
    rows.to_csv(OUT/"folds.csv",index=False)
    pd.DataFrame(picks).to_csv(OUT/"picks.csv",index=False)
    # Common comparison plus explicit B/C comparison; no reselect after missing.
    summary=[]
    for group in (MODELS,("B_92_8","C_DIVERSIFIED"),("C_DIVERSIFIED","D_BONDS")):
        good=[day for day in FORMATION_DATES if all((day,model) in paths for model in group)]
        # Preserve chronological contiguous segments rather than pretending
        # the omitted folds had zero return.
        segments=[]
        for day in good:
            if not segments or FORMATION_DATES.index(day)!=FORMATION_DATES.index(segments[-1][-1])+1:
                segments.append([])
            segments[-1].append(day)
        for model in group:
            v=rows.loc[rows.model.eq(model)&rows.formation.isin(good)]
            result=dict(comparison="|".join(group),model=model,common_dates=good,n=len(good))
            if len(v):
                result.update(equivalent_cagr=float(np.prod(1+v.net_return)**(2/len(v))-1),
                              worst_fold_mdd=float(v.mdd.max()),mean_fold_mdd=float(v.mdd.mean()),
                              folds_above_4pct=int(v.mdd.gt(.04).sum()),
                              segments=[dict(dates=s,**summarize_path([paths[(x,model)] for x in s])) for s in segments])
            summary.append(result);print("SUMMARY",json.dumps(result),flush=True)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(dict(source=source,models=MODELS,
        limitations=["one-year formation scores only, not exact four-horizon selection",
        "name-based locked/periodic and exchange-only ETF/REIT exclusions applied before scoring",
        "historical rolling three-month stress proxy; no actual 2026 shock at old dates",
        "current surviving catalog; historical channel availability, actual managers, holdings and fees unavailable",
        "company name prefix and fund category/name are imperfect proxies; no actual industry holdings classification",
        "full market consensus mean rank of FULL and BLEND, not restricted to global top50 in each category",
        "fixed 10bp round-trip each six-month fold, first future close entry, last future close exit; all allocations reset each fold",
        "selected missing data invalidates fold; no outcome-driven replacement",
        "adjacent fold compounded wealth assumes no return during settlement gaps; nonadjacent segments not joined",
        "seven previously examined folds are development data, not independent test"],summary=summary),ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
