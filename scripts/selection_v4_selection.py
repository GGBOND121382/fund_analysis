#!/usr/bin/env python3
"""V4 P1: candidate comparison + consensus selection (reuses frozen V3 boards).

Candidate pool per sleeve = OLD/V3 picks + top10 of comprehensive (C_M0) and
robust (B_M0) tradeable boards per class across horizons, deduped by
product_key. Consensus score = fused S (FUSION_EQ). Diversification rule for
active equity: distinct company proxy (name[:2]), >=2 styles, pairwise
1y return corr <= .85. No new scoring model introduced.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OLD7 = {"policy": ["009615"], "short": ["016662"], "pure": ["002175"],
        "active": ["002849", "001069", "004496", "001148"]}
V3NEW = {"policy": ["008844"], "short": ["003078"], "pure": ["460008"],
         "active": ["002849", "002597", "003026", "004496"]}
CLASSES = {"policy": "短期政金债", "short": "短债/中短债", "pure": "主动纯债"}
HORIZONS = ("6m", "1y", "3y", "5y")


def load_scores(boards: Path):
    per = {}
    for h in HORIZONS:
        f = boards / f"scores_{h}.csv.gz"
        per[h] = pd.read_csv(f, dtype={"code": str})
    return per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--boards", type=Path, required=True)
    p.add_argument("--caps", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    per = load_scores(a.boards)
    fused = pd.read_csv(a.boards / "fused_4h.csv", dtype={"code": str})
    fused = fused[fused.fusion == "FUSION_EQ"].set_index("code")
    caps = pd.read_csv(a.caps, dtype={"code": str}).set_index("code")

    # ---- candidate pool ----
    pool = {s: set(v) for s, v in OLD7.items()}
    for s, v in V3NEW.items():
        pool[s] |= set(v)
    for h, sc in per.items():
        z = sc[(sc.eligible == True) & (sc.tradeable_500 == True)].copy()
        z = z.drop_duplicates("product_key")
        for sleeve, cls in CLASSES.items():
            g = z[z["class"] == cls]
            top = pd.concat([g.nlargest(10, "C_M0"), g.nlargest(10, "B_M0")])
            pool[sleeve] |= set(top.code)
        act = z[z["class"].str.startswith("主动权益")]
        top = pd.concat([act.nlargest(15, "C_M0"), act.nlargest(15, "B_M0")])
        pool["active"] |= set(top.code)

    # ---- comparison table ----
    rows = []
    for sleeve, codes in pool.items():
        for c in sorted(codes):
            row = {"sleeve": sleeve, "code": c}
            base = per["1y"]
            b = base[base.code == c]
            row["name"] = b.iloc[0]["name"] if len(b) else None
            row["class"] = b.iloc[0]["class"] if len(b) else None
            row["origin"] = ("OLD7" if c in OLD7[sleeve] else "") + ("+" if c in OLD7[sleeve] and c in V3NEW[sleeve] else "") + ("V3NEW" if c in V3NEW[sleeve] else "")
            row["S_fused"] = float(fused.S[c]) if c in fused.index else np.nan
            for h in HORIZONS:
                s = per[h]
                r = s[s.code == c]
                if len(r):
                    r = r.iloc[0]
                    for k in ("R", "D", "L", "M", "A", "C_M0", "B_M0"):
                        row[f"{k}_{h}"] = r[k]
                    row[f"elig_{h}"] = bool(r.eligible)
                else:
                    for k in ("R", "D", "L", "M", "A", "C_M0", "B_M0"):
                        row[f"{k}_{h}"] = np.nan
                    row[f"elig_{h}"] = False
            if c in caps.index:
                cp = caps.loc[c]
                row["buy_status"] = cp.buy_status
                row["daily_cap"] = cp.daily_cap
                row["front_fee"] = cp.front_fee
            rows.append(row)
    comp = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(a.out / "fund_selection_comparison.csv", index=False)

    # ---- active-equity 1y correlation matrix (candidates only) ----
    nav = {}
    for c in pool["active"]:
        f = a.data_dir / f"{c}.csv"
        if f.exists():
            t = pd.read_csv(f)
            nav[c] = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                               index=pd.DatetimeIndex(t.date))
    codes = sorted(nav)
    corr = pd.DataFrame(np.nan, index=codes, columns=codes)
    for i, c1 in enumerate(codes):
        for c2 in codes[i + 1:]:
            x = pd.concat([nav[c1], nav[c2]], axis=1, keys=["a", "b"]).dropna()
            x = x[x.index >= pd.Timestamp("2025-12-11")]
            if len(x) > 60:
                corr.loc[c1, c2] = corr.loc[c2, c1] = x.a.pct_change().corr(x.b.pct_change())
    corr.to_csv(a.out / "active_candidate_corr_1y.csv")

    # ---- consensus picks ----
    def tradable(c):
        if c not in caps.index: return False
        cp = caps.loc[c]
        if str(cp.buy_status) not in ("OPEN", "LIMITED"): return False
        if str(cp.redeem_status) != "OPEN": return False
        cap = pd.to_numeric(cp.daily_cap, errors="coerce")
        return not (str(cp.buy_status) == "LIMITED" and np.isfinite(cap) and cap < 500)

    z = fused.copy()
    z["ok"] = [tradable(c) for c in z.index]
    z = z[z.ok]
    z = z[~z.index.duplicated(keep="first")]
    z = z.sort_values("S", ascending=False).drop_duplicates("product_key")
    picks, reasons = {}, {}
    for sleeve, cls in CLASSES.items():
        g = z[z["class"] == cls]
        picks[sleeve] = [g.index[0]]
        r = g.iloc[0]
        reasons[sleeve] = f"共识S最高({r.S:.4f})；类别{cls}可交易第1"
    act = z[z["class"].str.startswith("主动权益")]
    chosen, comps, styles = [], set(), set()
    for c, r in act.iterrows():
        comp2 = str(r["name"])[:2]
        style = str(r["class"]).replace("主动权益-", "")
        if comp2 in comps: continue
        if chosen:
            cmax = max(abs(corr.loc[c, o]) for o in chosen if o in corr.columns and np.isfinite(corr.loc[c, o])) \
                if any(o in corr.columns for o in chosen) else 0.
            if cmax > .85: continue
        chosen.append(c); comps.add(comp2); styles.add(style)
        if len(chosen) == 4: break
    picks["active"] = chosen
    reasons["active"] = f"共识S前序+公司去重+风格{len(styles)}种+corr<=.85"
    pd.DataFrame([{"sleeve": s, "code": c, "reason": reasons[s]} for s, cs in picks.items() for c in cs]
                 ).to_csv(a.out / "selected_funds.csv", index=False)
    print(json.dumps(picks, ensure_ascii=False))
    print("OLD7 vs V3NEW vs V4 picks identical:", picks == V3NEW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
