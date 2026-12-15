#!/usr/bin/env python3
"""V4 P4: dynamic DCA factor ablation.

Models x lambda in {0,.10,.25,.50} on the frozen V4 selection (B=1500, e=.10,
d=.10 reference; 305 fixed group untouched):
  static : lambda=0 (no dynamic allocation)
  V      : valuation only (yield / erp, higher = more attractive)
  M      : trend only (sleeve NAV momentum 63/126/252d vs rf, causal 5y pct)
  V+M    : equal average
  V+M+E  : + extra (policy: yield_chg20 down good; short: credit_spread_chg20
           down good; pure: term_spread up good; active: eps_yoy up good)
Scores are causal trailing-5y percentiles in [-1,1] (V3 convention).
risk_mode ablation (off/old/target) is run for the V+M model only.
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
V_SRC = {"policy_new": ("policy", "yield", 1), "short_new": ("short", "yield", 1),
         "pure_new": ("pure", "yield", 1), "active_new": ("csi", "erp", 1)}
E_SRC = {"policy_new": ("policy", "yield_chg20", -1), "short_new": ("short", "credit_spread_chg20", -1),
         "pure_new": ("pure", "term_spread", 1), "active_new": ("csi", "eps_yoy", 1)}


def causal_pct(arr, cal=None):
    vals = np.asarray(arr, dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if not np.isfinite(vals[i]):
            continue
        h = vals[max(0, i - 1260):i]
        h = h[np.isfinite(h)]
        if len(h) < 504:
            continue
        out[i] = 2 * float((h < vals[i]).mean()) - 1
    return out


def factor_score(fac, sleeve, factor, direction, cal):
    g = fac[(fac.sleeve == sleeve) & (fac.factor == factor)].copy()
    v = pd.to_numeric(g.value, errors="coerce") * direction
    pub = pd.to_datetime(g.published_at).dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    s = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(pub)).sort_index()
    s = s.groupby(level=0).last().sort_index()
    # Preserve publications on weekends/holidays; use latest publication at decision date.
    s = s.reindex(s.index.union(cal)).sort_index().ffill().reindex(cal)
    return causal_pct(s.to_numpy())


def momentum_score(series_map, codes, rf, cal):
    """Average 63/126/252d excess momentum of the sleeve's funds, causal pct."""
    mom = np.zeros(len(cal))
    n = 0
    for c in codes:
        p = series_map[c]
        if not np.isfinite(p).all():
            p = pd.Series(p).ffill().to_numpy()
        comp = np.zeros(len(cal))
        cnt = 0
        for h in (63, 126, 252):
            m = np.full(len(cal), np.nan)
            m[h:] = p[h:] / p[:-h] - 1 - (np.cumsum(rf)[h:] - np.cumsum(rf)[:-h])
            comp += np.where(np.isfinite(m), m, 0.); cnt += 1
        mom += comp / cnt; n += 1
    return causal_pct(pd.Series(mom / n).shift(1).to_numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, default=1500.)
    p.add_argument("--e", type=float, default=.10)
    p.add_argument("--d", type=float, default=.10)
    a = p.parse_args()
    daily = pd.read_csv(a.daily)
    cal = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))
    cal = cal[(cal >= "2020-10-15") & (cal <= "2026-12-11")]
    rf = daily.set_index(pd.to_datetime(daily.date)).risk_free_daily.reindex(cal).ffill().fillna(0.).to_numpy()
    B, e, d = a.budget, a.e, a.d
    C = B - sum(FIXED305.values()) - B * e - B * d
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
    comp = {"V": {s: factor_score(fac, *V_SRC[s], cal) for s in V_SRC},
            "M": {s: momentum_score(series, NEW[s], rf, cal) for s in NEW},
            "E": {s: factor_score(fac, *E_SRC[s], cal) for s in E_SRC}}
    def blend(names):
        return {s: np.nanmean([comp[n][s] for n in names], axis=0) for s in NEW}
    models = {"V": blend(["V"]), "M": blend(["M"]), "V+M": blend(["V", "M"]),
              "V+M+E": blend(["V", "M", "E"])}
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
        sleeve_legs = [l for l in legs if not l.sleeve.startswith("fixed_")]
        use_legs = legs if wname == "recent_full" else sleeve_legs
        budget = B if wname == "recent_full" else new_money
        combos = [("static", None, 0., "off")]
        for mname, lam in product(models, (.10, .25, .50)):
            combos.append((mname, models[mname], lam, "off"))
        for risk in ("old", "target"):
            combos.append(("V+M", models["V+M"], .25, risk))
        for mname, S, lam, risk in combos:
            cfg = PortfolioCfg(legs=use_legs, budget=budget, dynamic_lambda=lam,
                               dyn_weights=dyn_w,
                               dyn_scores={s: v[idx] for s, v in S.items()} if S else None,
                               risk_mode=risk)
            summ, _, _ = replay_portfolio(c0, P, cfg)
            rows.append({"window": wname, "model": mname, "lambda": lam, "risk_mode": risk, **summ})
            print(wname, mname, lam, risk, "twr=%.4f mdd=%.4f xirr=%.4f" %
                  (summ["twr_cagr"], summ["mdd"], summ["xirr"]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "dynamic_trials.csv", index=False)
    (a.out / "dynamic_manifest.json").write_text(json.dumps(
        {"B": B, "e": e, "d": d, "models": ["static", "V", "M", "V+M", "V+M+E"],
         "lambdas": [0, .1, .25, .5], "windows": windows,
         "note": "pseudo-OOS; scores causal 5y percentiles; PROXY factors"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
