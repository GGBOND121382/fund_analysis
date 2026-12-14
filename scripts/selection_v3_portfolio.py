#!/usr/bin/env python3
"""Portfolio selection + allocation trials (task section 3).

Selection (frozen 2026-12-11, M0_v2 weight + FUSION_EQ from inner folds):
  NEW_TOP / NEW_DIV(corr<=0.85) pick 1x短期政金债 + 1x短债 + 1x纯债 + 3或4只主动权益
  (distinct company proxy, >=2 styles); OLD7 is the mandatory control group.
Allocation grid: B x e x d with C=B-305-eB-dB -> policy:short = 2:1.
Static DCA replay (no timing) per 12m fold; reference-target flags
(return/drawdown/joint/data/execution) are classification fields only, not
admission gates (v4 task section 3.1).
"""
from __future__ import annotations
import argparse, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from fundkit.defensive_screen import share_identity

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
FIXED_GROUP = {"019736": "foreign", "539001": "foreign", "019441": "foreign",
               "019172": "foreign", "016452": "foreign", "017641": "foreign",
               "096001": "foreign", "110020": "china", "000218": "gold"}
OLD7 = {"policy": ["009615"], "short": ["016662"], "pure": ["002175"],
        "active": ["002849", "001069", "004496", "001148"]}
# New-sleeve-only folds (no FIXED305): full inner validation window is possible.
FOLDS_SLEEVE_INNER = [("2020-10-15", "2021-10-15"), ("2021-10-15", "2022-10-15"), ("2022-10-15", "2023-10-15")]
FOLDS_SLEEVE_OUTER = [("2023-10-15", "2024-10-15"), ("2024-10-15", "2025-10-15"), ("2025-10-15", "2026-10-15")]
# Full portfolio incl. the 305 group: only feasible from 2024-04-15 (019736 inception).
# Two complete 12m folds plus one partial; NOT a 3-fold outer test (documented).
FOLDS_FULL_RECENT = [("2024-04-15", "2025-04-15"), ("2025-04-15", "2026-04-15"), ("2026-04-15", "2026-12-11")]


def pick_new(fused, status, corr_ok=None):
    """Greedy consensus picks per class; returns dict of sleeve->[codes]."""
    st = status
    z = fused.copy()
    def ok_row(r):
        if r.code not in st.index: return False
        s = st.loc[r.code]
        if str(s.subscription_status) not in ("OPEN", "LIMITED"): return False
        if str(s.redemption_status) != "OPEN": return False
        cap = pd.to_numeric(s.max_subscription_amount, errors="coerce")
        return not (str(s.subscription_status) == "LIMITED" and np.isfinite(cap) and cap < 5)
    z["ok"] = [ok_row(r) for r in z.itertuples()]
    z = z[z.ok].drop_duplicates("product_key")
    z = z.rename(columns={"class": "cls"})
    picks = {"policy": [], "short": [], "pure": [], "active": []}
    for sleeve, cls in (("policy", "短期政金债"), ("short", "短债/中短债"), ("pure", "主动纯债")):
        g = z[z.cls == cls].sort_values(["S", "code"], ascending=[False, True])
        if g.empty: return None, f"missing class {cls}"
        picks[sleeve] = [g.iloc[0].code]
    act = z[z.cls.str.startswith("主动权益")].sort_values(["S", "code"], ascending=[False, True])
    chosen, companies, styles = [], set(), set()
    for r in act.itertuples():
        comp = r.name[:2]
        style = r.cls.replace("主动权益-", "")
        if comp in companies: continue
        if corr_ok is not None and chosen and not all(corr_ok(r.code, c) for c in chosen): continue
        chosen.append(r.code); companies.add(comp); styles.add(style)
        if len(chosen) == 4: break
    if len(chosen) < 3 or len(styles) < 2:
        return None, "insufficient diversified active equity"
    picks["active"] = chosen
    return picks, "OK"


def build_legs(picks, B, e, d, caps):
    legs = [FundLeg(code=c, daily=v, sleeve=f"fixed_{c}", group=FIXED_GROUP[c],
                    cap=caps.get(c, np.inf)) for c, v in FIXED305.items()]
    n_act = len(picks["active"])
    for c in picks["active"]:
        legs.append(FundLeg(code=c, daily=B * e / n_act, sleeve="active_new", group="china",
                            cap=caps.get(c, np.inf)))
    for c in picks["pure"]:
        legs.append(FundLeg(code=c, daily=B * d, sleeve="pure_new", group="bond", cap=caps.get(c, np.inf)))
    C = B - sum(FIXED305.values()) - B * e - B * d
    if C < -1e-9: return None
    for c in picks["policy"]:
        legs.append(FundLeg(code=c, daily=C * 2 / 3, sleeve="policy_new", group="bond", cap=caps.get(c, np.inf)))
    for c in picks["short"]:
        legs.append(FundLeg(code=c, daily=C / 3, sleeve="short_new", group="bond", cap=caps.get(c, np.inf)))
    return legs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fused", type=Path, required=True, help="fused_4h.csv of current asof")
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--e-grid", type=float, nargs="+", default=[.15,.20,.25,.30])
    a = p.parse_args()
    fused = pd.read_csv(a.fused, dtype={"code": str})
    fused = fused[fused.fusion == "FUSION_EQ"]
    status = pd.read_csv(a.status, dtype={"code": str}).set_index("code")
    caps = {}
    for c, s in status.iterrows():
        if str(s.subscription_status) == "LIMITED":
            v = pd.to_numeric(s.max_subscription_amount, errors="coerce")
            caps[c] = float(v) if np.isfinite(v) else 0.
    daily = pd.read_csv(a.daily)
    cal = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))

    picks_new, why = pick_new(fused, status)
    print("NEW_TOP:", picks_new, why)
    # correlation-filtered variant on 1y training window before asof
    corr_ok = None
    act_hist = {}
    train_start = pd.Timestamp("2025-12-11")
    for c in fused[fused["class"].str.startswith("主动权益", na=False)].head(60).code:
        f = a.data_dir / f"{c}.csv"
        if f.exists():
            t = pd.read_csv(f); act_hist[c] = t
    def corr_matrix_ok(c1, c2):
        t1, t2 = act_hist.get(c1), act_hist.get(c2)
        if t1 is None or t2 is None: return True
        x = t1.merge(t2, on="date", suffixes=("1", "2"))
        x = x[x.date >= str(train_start.date())]
        if len(x) < 252: return True   # insufficient pairs: do not treat as zero corr
        r = np.corrcoef(pd.to_numeric(x.nav1).pct_change().dropna(),
                        pd.to_numeric(x.nav2).pct_change().dropna())[0, 1]
        return bool(np.isfinite(r) and r <= .85)
    picks_div, why2 = pick_new(fused, status, corr_ok=corr_matrix_ok)
    print("NEW_DIV:", picks_div, why2)

    variants = {"OLD7": OLD7}
    if picks_new: variants["NEW_TOP"] = picks_new
    if picks_div: variants["NEW_DIV"] = picks_div
    rows = []
    for vname, picks in variants.items():
        for B, e, d in product((1000., 1250., 1500., 1750., 2000.), tuple(a.e_grid), (.05, .10, .15)):
            legs = build_legs(picks, B, e, d, caps)
            if legs is None: continue
            codes = [l.code for l in legs]
            series = {}
            missing = []
            for c in codes:
                f = a.data_dir / f"{c}.csv"
                if not f.exists(): missing.append(c); continue
                t = pd.read_csv(f)
                series[c] = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                                      index=pd.DatetimeIndex(t.date))
            if missing:
                rows.append({"variant": vname, "B": B, "e": e, "d": d, "status": f"DATA_BLOCKED {missing}"})
                continue
            # sleeve-only legs get the non-fixed budget share (scale-free ratios)
            sleeve_legs = [l for l in legs if not l.sleeve.startswith("fixed_")]
            sleeve_budget = sum(l.daily for l in sleeve_legs)
            for seg, folds, use_legs, use_budget, gate in (
                    ("inner_sleeve", FOLDS_SLEEVE_INNER, sleeve_legs, sleeve_budget, True),
                    ("outer_sleeve", FOLDS_SLEEVE_OUTER, sleeve_legs, sleeve_budget, True),
                    ("recent_full", FOLDS_FULL_RECENT, legs, B, False)):
                # execution validity: planned daily amount must fit the (static,
                # current-snapshot) subscription cap of every leg
                execution_valid = all(l.daily <= l.cap + 1e-9 for l in use_legs)
                fold_stats = []
                units_chain = 1.
                for s0, e0 in folds:
                    c0 = cal[(cal >= s0) & (cal <= e0)]
                    if len(c0) < 20: continue
                    P = {}
                    skip = False
                    for c in [l.code for l in use_legs]:
                        s = series[c].reindex(c0)
                        if s.isna().all() or pd.isna(s.iloc[0]):
                            skip = True; break
                        P[c] = s.to_numpy()
                    if skip:
                        fold_stats.append({"fold": f"{s0}~{e0}", "status": "DATA_BLOCKED"})
                        continue
                    cfg = PortfolioCfg(legs=use_legs, budget=use_budget)
                    summ, frame, _ = replay_portfolio(c0, P, cfg)
                    units_chain *= float(frame.unit.iloc[-1])
                    fold_stats.append({"fold": f"{s0}~{e0}", "status": "OK", "twr": summ["twr_cagr"],
                                       "mdd": summ["mdd"], "xirr": summ["xirr"]})
                okf = [x for x in fold_stats if x.get("status") == "OK"]
                yrs = sum((pd.Timestamp(x["fold"].split("~")[1]) - pd.Timestamp(x["fold"].split("~")[0])).days / 365.2425 for x in okf)
                chain_twr = units_chain ** (1 / yrs) - 1 if yrs > 0 else np.nan
                data_valid = len(okf) == len(folds) and len(fold_stats) == len(folds)
                # reference-target flags (5% return / 4% MDD): classification only,
                # NOT admission gates (v4 task section 3.1)
                return_target_met = bool(np.isfinite(chain_twr) and chain_twr >= .05) if gate else None
                drawdown_target_met = bool(data_valid and all(x["mdd"] <= .04 for x in okf)) if gate else None
                joint = (return_target_met and drawdown_target_met) if gate else None
                rows.append({"variant": vname, "B": B, "e": e, "d": d, "segment": seg,
                             "status": "OK" if not any(x["status"] != "OK" for x in fold_stats) else "PARTIAL",
                             "folds": json.dumps(fold_stats),
                             "fold_mdd_max": max((x["mdd"] for x in okf), default=np.nan),
                             "chain_twr": chain_twr,
                             "return_target_met": return_target_met,
                             "drawdown_target_met": drawdown_target_met,
                             "joint_target_met": joint,
                             "data_valid": bool(data_valid),
                             "execution_valid": bool(execution_valid),
                             "feasible": joint,   # legacy alias of joint_target_met
                             "legs": ";".join(f"{l.code}:{l.daily:.1f}" for l in use_legs)})
    res = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / "allocation_trials.csv", index=False)
    sel = [{"variant": k, "picks": json.dumps(v, ensure_ascii=False)} for k, v in variants.items()]
    pd.DataFrame(sel).to_csv(a.out / "selected_funds.csv", index=False)
    print(res[res.segment == "inner_sleeve"].groupby("variant").agg(
        n=("feasible", "size"), feasible=("feasible", "sum"),
        twr=("chain_twr", "max")).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
