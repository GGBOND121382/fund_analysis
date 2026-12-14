#!/usr/bin/env python3
"""P6: incremental effect of dynamic new-money allocation and portfolio risk.

Frozen selection (NEW_TOP from P4) + FIXED305. Grid: lambda in {0,.10,.25,.50}
x risk_mode in {off, old(8/10/12), target(2/4)}. Windows: full-portfolio recent
(2024-04-15+) and new-sleeves-only long window (2021-10+). Scores are causal
rolling 5y percentiles of published factors (PROXY sources labeled).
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
FIXED_GROUP = {c: ("gold" if c == "000218" else "china" if c == "110020" else "foreign") for c in FIXED305}
NEW = {"policy_new": ["008844"], "short_new": ["003078"], "pure_new": ["460008"],
       "active_new": ["002849", "002597", "003026", "004496"]}
# sleeve -> (factor sleeve, factor, direction) for dynamic scores
SCORE_SRC = {"policy_new": ("policy", "yield", 1), "short_new": ("short", "yield", 1),
             "pure_new": ("pure", "yield", 1), "active_new": ("csi", "erp", 1)}


def causal_score(fac, sleeve, factor, direction, cal):
    g = fac[(fac.sleeve == sleeve) & (fac.factor == factor)].copy()
    v = pd.to_numeric(g.value, errors="coerce") * direction
    pub = pd.to_datetime(g.published_at).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    s = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(pub)).sort_index()
    s = s.groupby(level=0).last()
    s = s.reindex(cal).ffill()
    # rolling 5y percentile of current value within past values (causal)
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan)
    arr = pd.Series(vals)
    for i in range(len(vals)):
        if not np.isfinite(vals[i]):
            continue
        lo = max(0, i - 1260)
        h = vals[lo:i]
        h = h[np.isfinite(h)]
        if len(h) < 504:
            continue
        out[i] = 2 * float((h < vals[i]).mean()) - 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=1500.)
    p.add_argument("--e", type=float, default=.20)
    p.add_argument("--d", type=float, default=.10)
    a = p.parse_args()
    daily = pd.read_csv(a.daily)
    cal = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))
    cal = cal[(cal >= "2020-10-15") & (cal <= "2026-12-11")]
    B, e, d = a.budget, a.e, a.d
    C = B - sum(FIXED305.values()) - B * e - B * d
    legs = [FundLeg(code=c, daily=v, sleeve=f"fixed_{c}", group=g) for c, (v, g) in
            ((c, (v, FIXED_GROUP[c])) for c, v in FIXED305.items())]
    legs = [FundLeg(code=c, daily=v, sleeve=f"fixed_{c}", group=FIXED_GROUP[c]) for c, v in FIXED305.items()]
    legs.append(FundLeg(code="460008", daily=B * d, sleeve="pure_new", group="bond"))
    legs.append(FundLeg(code="008844", daily=C * 2 / 3, sleeve="policy_new", group="bond"))
    legs.append(FundLeg(code="003078", daily=C / 3, sleeve="short_new", group="bond"))
    for c in NEW["active_new"]:
        legs.append(FundLeg(code=c, daily=B * e / 4, sleeve="active_new", group="china"))
    codes = [l.code for l in legs]
    series = {}
    for c in codes:
        t = pd.read_csv(a.data_dir / f"{c}.csv")
        series[c] = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                              index=pd.DatetimeIndex(t.date)).reindex(cal).to_numpy()
    fac = pd.read_csv(a.factors)
    scores = {s: causal_score(fac, *SCORE_SRC[s], cal) for s in SCORE_SRC}
    # dynamic sleeve base weights (fractions of NEW money)
    new_money = B - sum(FIXED305.values())
    dyn_w = {"policy_new": C * 2 / 3 / new_money, "short_new": C / 3 / new_money,
             "pure_new": B * d / new_money, "active_new": B * e / new_money}
    windows = {"recent_full": ("2024-04-15", "2026-12-11"),
               "sleeve_long": ("2021-10-15", "2026-12-11")}
    rows = []
    for wname, (s0, e0) in windows.items():
        idx = (cal >= s0) & (cal <= e0)
        c0 = cal[idx]
        P = {c: series[c][idx] for c in codes}
        S = {s: scores[s][idx] for s in scores}
        sleeve_legs = [l for l in legs if not l.sleeve.startswith("fixed_")]
        use_legs = legs if wname == "recent_full" else sleeve_legs
        budget = B if wname == "recent_full" else new_money
        for lam, risk in product((0., .10, .25, .50), ("off", "old", "target")):
            cfg = PortfolioCfg(legs=use_legs, budget=budget, dynamic_lambda=lam,
                               dyn_weights=dyn_w, dyn_scores=S, risk_mode=risk)
            summ, frame, _ = replay_portfolio(c0, P, cfg)
            rows.append({"window": wname, "lambda": lam, "risk_mode": risk, **summ})
            print(wname, lam, risk, "twr=%.4f mdd=%.4f xirr=%.4f cash=%.3f risk_days=%d"
                  % (summ["twr_cagr"], summ["mdd"], summ["xirr"], summ["mean_cash_share"], summ["risk_days"]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "dynamic_risk_trials.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
