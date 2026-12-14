#!/usr/bin/env python3
"""V4 P2: allocation grid + risk-budget frontier.

Extends the V3 allocation experiment (scripts/selection_v3_portfolio.py):
  e in {0,.05,.10,.15,.20,.25,.30}, d in {.05,.10,.15},
  policy:short in {1:1, 2:1, 3:1}, active sleeve with 3 or 4 funds,
  variants OLD7 vs V4NEW (consensus picks identical to V3NEW).
Per-trial reference-target flags are classification only (v4 task 3.1).
Risk-budget frontier: for each D in {2..10, inf}%, max validation TWR among
trials with every outer-sleeve fold MDD<=D (pseudo-OOS: data seen before).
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

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
FIXED_GROUP = {"019736": "foreign", "539001": "foreign", "019441": "foreign",
               "019172": "foreign", "016452": "foreign", "017641": "foreign",
               "096001": "foreign", "110020": "china", "000218": "gold"}
VARIANTS = {
    "OLD7": {"policy": ["009615"], "short": ["016662"], "pure": ["002175"],
             "active": ["002849", "001069", "004496", "001148"]},
    "V4NEW": {"policy": ["008844"], "short": ["003078"], "pure": ["460008"],
              "active": ["002849", "002597", "003026", "004496"]},
}
FOLDS_SLEEVE_INNER = [("2020-10-15", "2021-10-15"), ("2021-10-15", "2022-10-15"), ("2022-10-15", "2023-10-15")]
FOLDS_SLEEVE_OUTER = [("2023-10-15", "2024-10-15"), ("2024-10-15", "2025-10-15"), ("2025-10-15", "2026-10-15")]
FOLDS_FULL_RECENT = [("2024-04-15", "2025-04-15"), ("2025-04-15", "2026-04-15"), ("2026-04-15", "2026-12-11")]
BUDGETS = (1000., 1250., 1500., 1750., 2000.)
E_GRID = (0., .05, .10, .15, .20, .25, .30)
D_GRID = (.05, .10, .15)
RATIOS = ((1, 1), (2, 1), (3, 1))     # policy:short
RISK_BUDGETS = (.02, .03, .04, .05, .06, .08, .10, np.inf)


def build_legs(picks, B, e, d, ratio, n_act, caps):
    legs = [FundLeg(code=c, daily=v, sleeve=f"fixed_{c}", group=FIXED_GROUP[c],
                    cap=caps.get(c, np.inf)) for c, v in FIXED305.items()]
    for c in picks["active"][:n_act]:
        legs.append(FundLeg(code=c, daily=B * e / n_act, sleeve="active_new", group="china",
                            cap=caps.get(c, np.inf)))
    for c in picks["pure"]:
        legs.append(FundLeg(code=c, daily=B * d, sleeve="pure_new", group="bond", cap=caps.get(c, np.inf)))
    C = B - sum(FIXED305.values()) - B * e - B * d
    if C < -1e-9:
        return None
    w_pol, w_short = ratio[0] / sum(ratio), ratio[1] / sum(ratio)
    for c in picks["policy"]:
        legs.append(FundLeg(code=c, daily=C * w_pol, sleeve="policy_new", group="bond", cap=caps.get(c, np.inf)))
    for c in picks["short"]:
        legs.append(FundLeg(code=c, daily=C * w_short, sleeve="short_new", group="bond", cap=caps.get(c, np.inf)))
    return legs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caps", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    caps_df = pd.read_csv(a.caps, dtype={"code": str}).set_index("code")
    caps = {}
    for c, s in caps_df.iterrows():
        if str(s.buy_status) == "LIMITED":
            v = pd.to_numeric(s.daily_cap, errors="coerce")
            caps[c] = float(v) if np.isfinite(v) else 0.
    daily = pd.read_csv(a.daily)
    cal = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))

    # preload all series once
    all_codes = sorted({c for v in VARIANTS.values() for cs in v.values() for c in cs} | set(FIXED305))
    series = {}
    for c in all_codes:
        f = a.data_dir / f"{c}.csv"
        if f.exists():
            t = pd.read_csv(f)
            series[c] = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                                  index=pd.DatetimeIndex(t.date))
    missing = [c for c in all_codes if c not in series]
    if missing:
        print("DATA_BLOCKED missing nav:", missing)

    rows = []
    for vname, picks in VARIANTS.items():
        for B, e, d, ratio, n_act in product(BUDGETS, E_GRID, D_GRID, RATIOS, (3, 4)):
            legs = build_legs(picks, B, e, d, ratio, n_act, caps)
            if legs is None:
                continue
            sleeve_legs = [l for l in legs if not l.sleeve.startswith("fixed_")]
            sleeve_budget = sum(l.daily for l in sleeve_legs)
            for seg, folds, use_legs, use_budget, gate in (
                    ("inner_sleeve", FOLDS_SLEEVE_INNER, sleeve_legs, sleeve_budget, True),
                    ("outer_sleeve", FOLDS_SLEEVE_OUTER, sleeve_legs, sleeve_budget, True),
                    ("recent_full", FOLDS_FULL_RECENT, legs, B, False)):
                execution_valid = all(l.daily <= l.cap + 1e-9 for l in use_legs)
                fold_stats, units_chain = [], 1.
                for s0, e0 in folds:
                    c0 = cal[(cal >= s0) & (cal <= e0)]
                    if len(c0) < 20:
                        fold_stats.append({"fold": f"{s0}~{e0}", "status": "DATA_BLOCKED", "reason": "calendar<20d"})
                        continue
                    P, skip, why = {}, False, ""
                    for c in [l.code for l in use_legs]:
                        s = series[c].reindex(c0)
                        nvalid = int(s.notna().sum())
                        first = s.first_valid_index()
                        # fund may start trading shortly after the fold start:
                        # money stays in cash until the first real NAV (engine
                        # skips NaN days); blocked only if data is absent for
                        # >30 calendar days into the fold or fold is too thin
                        if nvalid < 60 or first is None or (first - c0[0]).days > 30:
                            skip = True
                            why = f"nav blocked: {c} first={first} nvalid={nvalid}"
                            break
                        P[c] = s.to_numpy()
                    if skip:
                        fold_stats.append({"fold": f"{s0}~{e0}", "status": "DATA_BLOCKED", "reason": why})
                        continue
                    summ, frame, _ = replay_portfolio(c0, P, PortfolioCfg(legs=use_legs, budget=use_budget))
                    units_chain *= float(frame.unit.iloc[-1])
                    fold_stats.append({"fold": f"{s0}~{e0}", "status": "OK", "twr": summ["twr_cagr"],
                                       "mdd": summ["mdd"], "xirr": summ["xirr"]})
                okf = [x for x in fold_stats if x.get("status") == "OK"]
                yrs = sum((pd.Timestamp(x["fold"].split("~")[1]) - pd.Timestamp(x["fold"].split("~")[0])).days
                          / 365.2425 for x in okf)
                chain_twr = units_chain ** (1 / yrs) - 1 if yrs > 0 else np.nan
                data_valid = len(okf) == len(folds) and len(fold_stats) == len(folds)
                rtm = bool(np.isfinite(chain_twr) and chain_twr >= .05) if gate else None
                dtm = bool(data_valid and all(x["mdd"] <= .04 for x in okf)) if gate else None
                rows.append({"variant": vname, "B": B, "e": e, "d": d,
                             "policy_short": f"{ratio[0]}:{ratio[1]}", "n_act": n_act, "segment": seg,
                             "status": "OK" if data_valid else "PARTIAL",
                             "folds": json.dumps(fold_stats),
                             "fold_mdd_max": max((x["mdd"] for x in okf), default=np.nan),
                             "fold_mdd_worst": max((x["mdd"] for x in okf), default=np.nan),
                             "chain_twr": chain_twr,
                             "chain_xirr_mean": float(np.mean([x["xirr"] for x in okf])) if okf else np.nan,
                             "return_target_met": rtm, "drawdown_target_met": dtm,
                             "joint_target_met": (rtm and dtm) if gate else None,
                             "data_valid": bool(data_valid), "execution_valid": bool(execution_valid),
                             "legs": ";".join(f"{l.code}:{l.daily:.1f}" for l in use_legs)})
    res = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / "allocation_trials.csv", index=False)

    # ---- risk-budget frontier on outer_sleeve (validation) ----
    val = res[(res.segment == "outer_sleeve") & res.data_valid]
    fr = []
    for (vname, B), g in val.groupby(["variant", "B"]):
        for D in RISK_BUDGETS:
            ok = g[g.fold_mdd_max <= D + 1e-12]
            if len(ok):
                best = ok.loc[ok.chain_twr.idxmax()]
                fr.append({"variant": vname, "B": B, "risk_budget": D,
                           "status": "OK", "e": best.e, "d": best.d,
                           "policy_short": best.policy_short, "n_act": best.n_act,
                           "twr_val": best.chain_twr, "mdd_val": best.fold_mdd_max,
                           "legs": best.legs})
            else:
                near = g.loc[(g.fold_mdd_max - D).abs().idxmax()] if len(g) else None
                fr.append({"variant": vname, "B": B, "risk_budget": D, "status": "NO_CANDIDATE",
                           "twr_val": np.nan, "mdd_val": g.fold_mdd_max.min() if len(g) else np.nan})
    front = pd.DataFrame(fr)
    front.to_csv(a.out / "risk_budget_summary.csv", index=False)
    print(front[front.risk_budget.isin([.04, .05, np.inf]) & (front.B == 1500)].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
