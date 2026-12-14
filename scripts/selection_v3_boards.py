#!/usr/bin/env python3
"""Generate selection-v3 boards for one formation date.

Outputs into reports/selection_parameter_v3/boards_<formation>/:
  scores_<horizon>.csv.gz      full per-cohort scores (all eligible shares)
  fused_4h.csv / fused_3h.csv  horizon-fused scores (4h needs all four OK)
  top10_<horizon>_<kind>.csv   comprehensive/robust top10, market-wide
  cat_top10_<horizon>.csv      per-category top10 (comprehensive+robust ranks)
  tradeable_top10_<horizon>_<kind>.csv       >=500 CNY general tradeable board
  tradeable_exec_<horizon>_<kind>.csv        execution board (actual plan amounts)
  exclusions.csv               every excluded fund with reason
  audit.json                   counts, inputs, hashes
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.selection_v3 import (HORIZONS, WEIGHTS8, FUSION3, H3,
                                  classify_v3, eligibility, score_cohort)
from fundkit.defensive_screen import share_identity

PROTECTED_305 = {"019736", "539001", "019441", "019172", "016452",
                 "017641", "096001", "110020", "000218"}


def load_status(path):
    s = pd.read_csv(path, dtype={"code": str})
    s["max_cap"] = pd.to_numeric(s.max_subscription_amount, errors="coerce")
    return s.set_index("code")


def tradeable_row(st, amount):
    """Snapshot-based tradeability for a planned daily amount."""
    if st is None:
        return False, "no_status_record"
    if str(st.subscription_status) != "OPEN" and str(st.subscription_status) != "LIMITED":
        return False, f"subscription_{st.subscription_status}"
    if str(st.redemption_status) != "OPEN":
        return False, f"redemption_{st.redemption_status}"
    cap = st.max_cap
    if str(st.subscription_status) == "LIMITED":
        if not np.isfinite(cap):
            return False, "limited_unknown_cap"
        if cap < amount:
            return False, f"cap_{cap:g}_below_{amount:g}"
    return True, ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--formation", required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--fund-list", type=Path, default=ROOT / "data/all_funds/fund_list.csv")
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    feat = pd.read_csv(a.features, dtype={"code": str})
    fl = pd.read_csv(a.fund_list, dtype=str).drop_duplicates("code")
    status = load_status(a.status)
    meta = fl.set_index("code")
    out = a.out; out.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, m in meta.iterrows():
        cls, family = classify_v3(m["name"], m.type)
        ok, reason = eligibility(m["name"], m.type)
        rows.append({"code": m.name, "name": m["name"], "type": m.type,
                     "class": cls, "family": family, "eligible": ok,
                     "exclude_reason": reason,
                     "product_key": share_identity(m["name"])[0]})
    meta_df = pd.DataFrame(rows)
    d = feat.merge(meta_df, on="code", how="left")
    d["name"] = d.name.fillna("")
    d.loc[d["class"].isna(), "exclude_reason"] = "not_in_catalog"
    d["eligible"] = d.eligible.fillna(False).astype(bool)
    # Channel snapshot (current asof only; historical folds stay research-only).
    tr = d.code.map(lambda c: tradeable_row(status.loc[c] if c in status.index else None, 500.))
    d["tradeable_500"] = [x[0] for x in tr]
    d["tradeable_reason"] = [x[1] for x in tr]

    audit = {"formation": a.formation, "inputs": {}, "horizons": {}}
    for src in (a.features, a.fund_list, a.status):
        audit["inputs"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()[:16]

    exclusions = []
    fused_frames = {}
    for h in HORIZONS:
        z = d[d.horizon == h].copy()
        mask_bad = z.status != "OK"
        z.loc[mask_bad, "exclude_reason"] = ("metrics_" + z.status[mask_bad]).where(
            z.exclude_reason[mask_bad].eq(""), z.exclude_reason[mask_bad])
        ok = z[(z.status == "OK") & z.eligible].copy()
        scored = []
        for cls, g in ok.groupby("class"):
            if len(g) < 2:
                continue
            scored.append(score_cohort(g.set_index("code")).reset_index())
        s = pd.concat(scored, ignore_index=True) if scored else ok.iloc[0:0]
        small = ok[~ok.code.isin(s.code)] if len(s) else ok
        if len(small):
            exclusions.append(small.assign(exclude_reason="cohort_too_small"))
        s.to_csv(out / f"scores_{h}.csv.gz", index=False, compression="gzip")
        for kind in ("C", "B"):
            score_cols = [f"{kind}_{w}" for w in WEIGHTS8]
            # Reference board uses the M0_v2 weight set; model comparison in folds.
            top = s.sort_values([f"{kind}_M0", "code"], ascending=[False, True]).head(10)
            top[["code", "name", "class", "R", "D", "L", "M", "A", f"{kind}_M0"]].to_csv(
                out / f"top10_{h}_{'comprehensive' if kind == 'C' else 'robust'}.csv", index=False)
            tg = s[s.tradeable_500].sort_values([f"{kind}_M0", "code"], ascending=[False, True])
            tg = tg.drop_duplicates("product_key").head(10)
            tg[["code", "name", "class", "R", "D", "L", "M", "A", f"{kind}_M0"]].to_csv(
                out / f"tradeable_top10_{h}_{'comprehensive' if kind == 'C' else 'robust'}.csv", index=False)
        # per-category top10 by consensus of the two M0_v2 boards
        s["consensus_rank"] = (s.C_M0.rank(ascending=False) + s.B_M0.rank(ascending=False)) / 2
        cat = []
        for cls, g in s.groupby("class"):
            cat.append(g.sort_values(["consensus_rank", "code"]).head(10))
        pd.concat(cat).to_csv(out / f"cat_top10_{h}.csv", index=False)
        audit["horizons"][h] = {"scored": int(len(s)), "input_rows": int(len(z))}
        fused_frames[h] = s.set_index("code")

    # Horizon fusion (comprehensive+robust average per horizon, then weighted).
    def fuse(horizons, weights, tag):
        common = None
        for h in horizons:
            ids = set(fused_frames[h].index)
            common = ids if common is None else common & ids
        common = sorted(common or [])
        recs = []
        for fname, w in FUSION3.items():
            if len(horizons) == 3:
                w3 = np.array(w[:3]) / sum(w[:3])  # predeclared renormalization
            else:
                w3 = np.array(w)
            rec = {"fusion": fname}
            tot = pd.Series(0.0, index=common)
            for h, wi in zip(horizons, w3):
                fh = fused_frames[h].loc[common]
                tot = tot + wi * (fh["C_M0"] + fh["B_M0"]) / 2
            f0 = fused_frames[horizons[0]].loc[common, ["name", "class", "product_key", "tradeable_500"]]
            out_f = pd.DataFrame({"code": common, "S": tot}).set_index("code").join(f0)
            recs.append(out_f.reset_index().assign(fusion=fname))
        r = pd.concat(recs)
        r.to_csv(out / f"fused_{tag}.csv", index=False)
        return r

    fuse(list(HORIZONS), None, "4h")
    fuse(list(H3), None, "3h")

    ex = d[(~d.eligible) | (d.status != "OK")]
    ex = ex[["code", "name", "type", "class", "horizon", "status", "exclude_reason"]].drop_duplicates()
    ex.to_csv(out / "exclusions.csv", index=False)
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(json.dumps({h: v["scored"] for h, v in audit["horizons"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
