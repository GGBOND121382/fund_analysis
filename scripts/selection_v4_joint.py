#!/usr/bin/env python3
"""V4 P5: joint replay — configs x strategies R0-R7 x windows.

R0 static / R1 dynamic(V, lambda) / R2 static+TP / R3 static+SL / R4 static+TP+SL
R5-R7 = dynamic + timing: the dynamic portfolio run (portfolio_v3) supplies the
per-leg executed daily buy amounts; the timing overlay (timing_v3, NaN-aware)
rebuilds each leg's position from that buy schedule and applies TP/SL sells.
Sleeve wealth is combined additively; portfolio TWR/XIRR/MDD recomputed from
combined flows. Consistency check: R0 sleeve-combined vs portfolio_v3 static.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.timing_v3 import AssetCfg, TP2Cfg, SL1Cfg, simulate
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from scripts.selection_v4_dynamic import V_SRC, factor_score

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
FIXED_GROUP = {c: ("gold" if c == "000218" else "china" if c == "110020" else "foreign") for c in FIXED305}
DYN_SLEEVES = ("policy_new", "short_new", "pure_new", "active_new")


def combine(wealths, budget, dates):
    W = sum(wealths)
    n = len(W)
    fl = np.full(n, float(budget))
    days = pd.DatetimeIndex(dates)
    yrs = (days - days[0]).days / 365.2425
    unit = 1.; peak = 1.; prev = 0.; mdd = 0.
    for i in range(n):
        unit *= W[i] / (prev + fl[i]) if prev + fl[i] > 0 else 1.
        prev = W[i]; peak = max(peak, unit); mdd = max(mdd, 1 - unit / peak)
    twr = float(unit ** (1 / yrs[-1]) - 1)
    try:
        xirr = float(brentq(lambda r: float(W[-1] / (1 + r) ** yrs[-1] - np.sum(fl / (1 + r) ** yrs)), -.999, 100.))
    except Exception:
        xirr = np.nan
    return {"twr_cagr": twr, "xirr": xirr, "mdd": float(mdd), "final": float(W[-1]),
            "invested": float(fl.sum())}


def leg_sim(cal, P, amount, rule, tp_on, sl_on, rf):
    tp2d = rule.get("tp2")
    ac = AssetCfg(code="leg", buy_daily=amount,
                  tp2=TP2Cfg(**tp2d) if (tp_on and tp2d) else None,
                  sl1=(SL1Cfg(**rule["sl1"]) if sl_on and rule.get("sl1") else None),
                  tp_reentry_days=rule.get("tp_reentry_days") if tp_on else None,
                  reinvest=bool(rule.get("reinvest")) if sl_on else False,
                  release_days=rule.get("release_days", 10))
    return simulate(cal, P, ac, rf_daily=rf)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--dyn-lambda", type=float, default=.25)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    spec = json.loads(a.configs.read_text())
    daily = pd.read_csv(a.daily)
    cal_full = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))
    rf_map = daily.set_index(pd.to_datetime(daily.date)).risk_free_daily
    fac = pd.read_csv(a.factors)

    cache = {}
    def series(code):
        if code not in cache:
            t = pd.read_csv(a.data_dir / f"{code}.csv")
            cache[code] = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                                    index=pd.DatetimeIndex(t.date))
        return cache[code]

    # dynamic scores computed once on the LONG calendar (from 2020-10-15) so the
    # trailing-5y causal percentiles have their full history, then sliced per window
    cal_long = cal_full[(cal_full >= "2020-10-15")]
    dyn_scores_long = {s: factor_score(fac, *V_SRC[s], cal_long) for s in DYN_SLEEVES}

    rows, all_events, checks = [], [], []
    for cfg_name, cfg in spec["configs"].items():
        legs_d = cfg["legs"]
        B = sum(legs_d.values())
        # sleeve assignment: fixed vs new-money sleeves by code lists
        new_codes = [c for c in legs_d if c not in FIXED305]
        sleeve_of = {}
        order = ["active_new", "pure_new", "policy_new", "short_new"]
        act = [c for c in new_codes if spec["leg_class"].get(c) == "active_eq"]
        pure = [c for c in new_codes if c in ("002175", "460008")]
        pol = [c for c in new_codes if c in ("009615", "008844")]
        sht = [c for c in new_codes if c in ("016662", "003078")]
        for c in act: sleeve_of[c] = "active_new"
        for c in pure: sleeve_of[c] = "pure_new"
        for c in pol: sleeve_of[c] = "policy_new"
        for c in sht: sleeve_of[c] = "short_new"
        legs = [FundLeg(code=c, daily=v, sleeve=(sleeve_of.get(c) or f"fixed_{c}"),
                        group=(FIXED_GROUP.get(c) or ("china" if sleeve_of.get(c) == "active_new" else "bond")))
                for c, v in legs_d.items()]
        for wname, (s0, e0) in spec["windows"].items():
            cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
            if len(cal) < 20:
                continue
            rf = rf_map.reindex(cal).ffill().fillna(0.).to_numpy()
            P = {c: series(c).reindex(cal).to_numpy() for c in legs_d}
            # V-model dynamic scores sliced from the long-calendar computation
            lidx = (cal_long >= s0) & (cal_long <= e0)
            dyn_scores = {s: v[lidx] for s, v in dyn_scores_long.items()}
            new_money = B - sum(FIXED305.values())
            dyn_w = {s: sum(l.daily for l in legs if l.sleeve == s) / new_money for s in DYN_SLEEVES}
            # static reference via portfolio engine (consistency check)
            summ_st, frame_st, _ = replay_portfolio(cal, P, PortfolioCfg(legs=legs, budget=B))
            # dynamic run -> per-leg executed buy schedules
            cfg_dyn = PortfolioCfg(legs=legs, budget=B, dynamic_lambda=a.dyn_lambda,
                                   dyn_weights=dyn_w, dyn_scores=dyn_scores)
            summ_dyn, frame_dyn, _ = replay_portfolio(cal, P, cfg_dyn)
            frame_dyn = frame_dyn.set_index("date")
            buy_sched = {c: frame_dyn.get(f"buy_{c}", pd.Series(0., index=cal)).reindex(cal)
                            .fillna(0.).to_numpy() for c in legs_d}
            for label, tp_on, sl_on, dyn in (
                    ("R0_static", False, False, False), ("R1_dynamic", False, False, True),
                    ("R2_static_TP", True, False, False), ("R3_static_SL", False, True, False),
                    ("R4_static_TPSL", True, True, False), ("R5_dynamic_TP", True, False, True),
                    ("R6_dynamic_SL", False, True, True), ("R7_dynamic_TPSL", True, True, True)):
                if not tp_on and not sl_on and not dyn:
                    summ = combine([leg_sim(cal, P[c], v, {}, False, False, rf).get("wealth")
                                    for c, v in legs_d.items()], B, cal)
                    checks.append({"config": cfg_name, "window": wname,
                                   "sleeve_twr": summ["twr_cagr"], "engine_twr": summ_st["twr_cagr"],
                                   "abs_diff": abs(summ["twr_cagr"] - summ_st["twr_cagr"])})
                elif not tp_on and not sl_on and dyn:
                    summ = summ_dyn
                else:
                    wealths = []
                    for c, v in legs_d.items():
                        cls = spec["leg_class"].get(c)
                        rule = spec["rules"].get(cls, {}) if cls else {}
                        amount = buy_sched[c] if dyn else v
                        r = leg_sim(cal, P[c], amount, rule, tp_on, sl_on, rf)
                        wealths.append(r["wealth"])
                        for i, kind, amt, gain in r["events"]:
                            all_events.append({"config": cfg_name, "window": wname, "strategy": label,
                                               "code": c, "date": str(cal[i].date()),
                                               "kind": kind, "amount": amt, "gain": gain})
                    summ = combine(wealths, B, cal)
                rows.append({"config": cfg_name, "window": wname, "strategy": label, **summ})
                print(cfg_name, wname, label, "twr=%.4f mdd=%.4f xirr=%.4f"
                      % (summ["twr_cagr"], summ["mdd"], summ["xirr"]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "joint_strategy_comparison.csv", index=False)
    pd.DataFrame(all_events).to_csv(a.out / "timing_events.csv", index=False)
    pd.DataFrame(checks).to_csv(a.out / "engine_consistency_check.csv", index=False)
    (a.out / "joint_manifest.json").write_text(json.dumps(
        {"configs_file": str(a.configs), "dyn_lambda": a.dyn_lambda, "dyn_model": "V(valuation only)",
         "engine": "timing_v3 sleeve sims combined additively; dynamic via portfolio_v3 two-pass",
         "note": "raw NaN prices; no fill; pseudo-OOS windows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
