#!/usr/bin/env python3
"""Run frozen DCA ablation. Missing factors block the affected model only."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fundkit.long_dca_data import read_inputs
from fundkit.long_dca_replay import replay
from fundkit.long_dca_rules import MODELS,PROFILES,STRATEGIC

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",default="data/long_dca")
    p.add_argument("--output",default="reports/long_dca")
    p.add_argument("--starts",nargs="+",required=True)
    p.add_argument("--end",required=True)
    p.add_argument("--models",nargs="+",choices=MODELS,default=[f"M{i}" for i in range(9)])
    p.add_argument("--budgets",nargs="+",type=float,default=[1500])
    p.add_argument("--lambda-values",nargs="+",type=float,default=[.25])
    p.add_argument("--fee",type=float,default=.0005)
    p.add_argument("--profile",choices=PROFILES,default="strict")
    p.add_argument("--allocations",nargs="+",choices=STRATEGIC,default=["B"])
    p.add_argument("--cap-modes",nargs="+",choices=["capped","uncapped","bond_spill"],default=["capped"])
    p.add_argument("--factor-file",default="factors.csv")
    p.add_argument("--allow-proxy",action="store_true")
    a=p.parse_args()
    path=Path(a.inputs);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    n,f,days,rf=read_inputs(path/"nav.csv",path/a.factor_file,path/"calendar.csv",path/"rf.csv",a.allow_proxy)
    caps=json.loads((path/"caps.json").read_text()) if (path/"caps.json").exists() else None
    if not 0<=a.fee<.1:raise ValueError("bad fee")
    rows=[]
    from itertools import product
    for allocation,cap_mode,start,budget,model in product(a.allocations,a.cap_modes,a.starts,a.budgets,a.models):
        cfg=MODELS[model]
        for lam in (a.lambda_values if any(cfg[x] for x in ("V","M","E")) else [0.]):
            run=f"{start}_{model}_{budget:g}_{lam:g}"
            if (a.profile,allocation,cap_mode)!=("strict","B","capped"):
                run=f"{a.profile}_{allocation}_{cap_mode}_{run}"
            common=dict(run=run,profile=a.profile,allocation=allocation,cap_mode=cap_mode,
                        model=model,start=start,budget=budget,lam=lam)
            try:
                s,w,t=replay(n,f,rf,days,start,a.end,model,budget,lam,a.fee,caps,
                             a.profile,allocation,cap_mode)
                s.update(common,status="OK",quality="PROXY_ALLOWED" if a.allow_proxy else "PIT_INPUT")
                w.to_csv(out/(run+"_wealth.csv"),index=False)
                t.to_csv(out/(run+"_trades.csv"),index=False)
            except ValueError as exc:
                if not str(exc).startswith("DATA_BLOCKED"):raise
                s=dict(common,status="DATA_BLOCKED",reason=str(exc))
            rows.append(s);print(json.dumps(s,ensure_ascii=False),flush=True)
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
    (out/"audit.json").write_text(json.dumps(dict(args=vars(a),runs=rows,limitations=[
        "current 16 funds selected retrospectively; not out-of-sample selection",
        "current QDII subscription amounts used as static cap scenario unless overridden; not historical channel data",
        "NAV publication, settlement and fees may be proxies; no final liquidation",
        "cash earns zero; FIFO redemption fee minimum 1.5% under seven calendar days",
        "actual daily NAV marks for evaluation, previous-day or older published marks for decisions",
        "existing fixed 305 included in daily budget; risk or same-sleeve sale can override",
        "core intentionally omits unavailable valuation dimensions; us_proxy applies a shared broad US market signal, not index-specific PE",
        "uncapped is theoretical; bond_spill invests cap-blocked residual into defensive bonds and preserves risk cash reserve",
        "compare same starting date, cash flow, fees, and input quality only"
    ]),ensure_ascii=False,indent=2),encoding="utf-8")
    return 0 if any(x["status"]=="OK" for x in rows) else 2
if __name__=="__main__":raise SystemExit(main())
