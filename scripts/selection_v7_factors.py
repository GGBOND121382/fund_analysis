#!/usr/bin/env python3
"""Correct V6 factor diagnosis without conflating raw IC with prediction IC."""
import argparse,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fundkit.selection_v7 import factor_verdict
from scripts.selection_v6_p3_factor_gated import HYP_SIGN
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--predictions",type=Path,default=ROOT/"reports/economic_v6/diagnostics/factor_predictions.csv")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.predictions,parse_dates=["decision","end"])
    rows=[]
    for keys,g in d.groupby(["asset","factor","horizon_months","min_train"]):
        asset,factor,h,n=keys
        for label,z in [("pre2024",g[g.end<"2024-01-01"]),("seen2024plus",g[g.decision>="2024-01-01"])]:
            rows.append(dict(asset=asset,factor=factor,horizon=h,min_train=n,segment=label,
                  **factor_verdict(z,HYP_SIGN.get(factor,0),int(h))))
    pd.DataFrame(rows).to_csv(a.out/"factor_verdicts.csv",index=False)
if __name__=="__main__":main()
