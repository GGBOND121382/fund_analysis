#!/usr/bin/env python3
"""Fused-score walk-forward evaluation for the 8x3 predeclared combos.

For each formation: per-horizon scores -> fused score (3-horizon variant,
renormalized fusion weights) -> per selection class consensus Top3 ->
6-month forward net return/MDD vs class equal-weight universe and M0_v2.
Inner folds: formations 2020-10..2023-04. Outer folds: 2023-10..2026-04.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.selection_v3 import WEIGHTS8, FUSION3, H3, classify_v3, eligibility, score_cohort
from fundkit.defensive_screen import share_identity

FEE = .001
INNER_END = "2023-10-15"   # formations < this are inner
SEL_CLASSES = ["短期政金债", "短债/中短债", "主动纯债",
               "主动权益-宽基/未细分", "主动权益-成长/行业", "主动权益-价值/均衡"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-dir", type=Path, required=True)
    p.add_argument("--forward", type=Path, required=True)
    p.add_argument("--fund-list", type=Path, default=ROOT / "data/all_funds/fund_list.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    fwd = pd.read_csv(a.forward, dtype={"code": str})
    fwd = fwd.set_index(["code", "formation"])
    fl = pd.read_csv(a.fund_list, dtype=str).drop_duplicates("code")
    meta = {m.code: (classify_v3(m["name"], m.type)[0],
                     eligibility(m["name"], m.type)[0],
                     share_identity(m["name"])[0], m["name"]) for _, m in fl.iterrows()}
    rows = []
    for fpath in sorted(a.feature_dir.glob("*.csv")):
        f = fpath.stem
        d = pd.read_csv(fpath, dtype={"code": str})
        d["class"] = d.code.map(lambda c: meta.get(c, (None,))[0])
        d["eligible"] = d.code.map(lambda c: bool(meta.get(c, (None, False))[1]))
        d["product_key"] = d.code.map(lambda c: meta.get(c, (None, None, ""))[2])
        d["name"] = d.code.map(lambda c: meta.get(c, (None, None, None, ""))[3])
        ok = d[(d.status == "OK") & d.eligible & d["class"].isin(SEL_CLASSES)].copy()
        # Per-horizon scores per class.
        per_h = {}
        for h, g in ok.groupby("horizon"):
            scored = []
            for cls, gc in g.groupby("class"):
                if len(gc) >= 10:
                    scored.append(score_cohort(gc.set_index("code")).reset_index())
            per_h[h] = pd.concat(scored, ignore_index=True) if scored else None
        if any(per_h.get(h) is None for h in H3):
            continue
        # Universe forward stats per class (3h-common cohort).
        uni = {}
        for cls in SEL_CLASSES:
            members = set.intersection(*[set(per_h[h].loc[per_h[h]["class"] == cls, "code"]) for h in H3])
            stats = [fwd.query("code==@c").loc[(c, f)] if (c, f) in fwd.index else None for c in members]
            rets = [s.ret for c, s in zip(members, stats) if s is not None and s.status == "OK"]
            uni[cls] = (float(np.mean(rets)) if rets else np.nan, len(rets))
        for fname in FUSION3:
            w3 = np.array(FUSION3[fname][:3]); w3 = w3 / w3.sum()
            for wname in WEIGHTS8:
                base = None
                for h, wi in zip(H3, w3):
                    s = per_h[h].set_index("code")
                    part = wi * (s[f"C_{wname}"] + s[f"B_{wname}"]) / 2
                    base = part if base is None else base.add(part, fill_value=np.nan)
                fused = base.dropna().rename("S").reset_index()
                fused["class"] = fused.code.map(lambda c: meta.get(c, (None,))[0])
                fused["product_key"] = fused.code.map(lambda c: meta.get(c, (None, None, ""))[2])
                for cls in SEL_CLASSES:
                    gc = fused[fused["class"] == cls].sort_values(["S", "code"], ascending=[False, True])
                    top = gc.drop_duplicates("product_key").head(3)
                    stats = []
                    for c in top.code:
                        if (c, f) in fwd.index and fwd.loc[(c, f)].status == "OK":
                            stats.append((fwd.loc[(c, f)].ret, fwd.loc[(c, f)].mdd))
                    if len(stats) < 3:
                        rows.append({"formation": f, "fusion": fname, "weight": wname, "class": cls,
                                     "status": "REJECTED_MISSING_OUTCOME"})
                        continue
                    net = float(np.mean([x[0] for x in stats])) * (1 - FEE)
                    mdd = float(max(x[1] for x in stats))
                    ur, un = uni[cls]
                    rows.append({"formation": f, "fusion": fname, "weight": wname, "class": cls,
                                 "status": "OK", "net_ret": net, "mdd": mdd,
                                 "uni_ret": ur, "uni_n": un,
                                 "excess": net - ur if np.isfinite(ur) else np.nan,
                                 "picks": ",".join(top.code)})
    res = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / "fused_folds.csv", index=False)
    res["segment"] = np.where(res.formation < INNER_END, "inner", "outer")
    ok = res[res.status == "OK"]
    # Weight choice on INNER only (task 2.3): drop candidates clearly worse than
    # M0 with higher risk, rank by inner median excess, prefer stable + M0-near.
    summ = ok.groupby(["segment", "fusion", "weight"]).agg(
        n=("excess", "size"), excess_median=("excess", "median"),
        excess_mean=("excess", "mean"), mdd_max=("mdd", "max"),
        win_share=("excess", lambda x: float((x > 0).mean()))).reset_index()
    summ.to_csv(a.out / "fused_folds_summary.csv", index=False)
    print(summ[summ.segment == "inner"].sort_values("excess_median", ascending=False).round(4).to_string(index=False))
    print("--- outer (untouched by selection) ---")
    print(summ[summ.segment == "outer"].sort_values("excess_median", ascending=False).head(10).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
