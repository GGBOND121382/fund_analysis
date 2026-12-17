#!/usr/bin/env python3
"""Joint allocation x CSI300-strategy grid (2026-12 final joint optimization).

641 allocation configs (601 base/named + 40 bond-extension, same construction
as reports/alloc_grid) x 4 CSI300-sleeve strategies x 3 windows.

Strategies (all frozen, no parameter search):
  S0 static           - 100 CNY/day, no rule
  S1 valuation TP     - replay_csi300 / TakeProfitCfg (75c7dfb, frozen)
  S2 SL1 trend stop   - timing_v3 SL1 H=252 c=1 f=.25 r=1 a=1, reinvest 20d (V4)
  S3 S1 + S2          - replay_csi300_combo with documented conflict rules

Acceleration: sleeve strategy paths are precomputed once per window (CSI300
daily buy is fixed at 100 in every config); each config's static portfolio is
replayed once and combined sleeve-additively. Exactness of the additive
combination is validated against the direct engine on representative configs
(account independence holds: fixed per-leg buys, no cross-leg redistribution,
no binding caps) before the accelerated run proceeds; results are only written
when validation passes.

Outputs: joint_grid_results.csv (641x4x3 rows), joint_frontier.csv,
consistency_check.csv, csi300 sleeve event counts embedded per row.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.final_strategy import (CSI300_CODE, TakeProfitCfg,
                                    replay_csi300_combo)
from fundkit.timing_v3 import SL1Cfg
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from scripts.alloc_grid_search import ACT, BONDS, SPLITS, make_plan, FIXED305, GROUP
from scripts.final_alloc_revision import load

SL1_V4 = SL1Cfg(H=252, c=1, f=0.25, r=1, a=1.0)
WINDOWS = [("2021-08-09", "2026-12-11"), ("2024-04-15", "2026-12-11"),
           ("2025-07-01", "2026-12-11")]
STRATS = ["S0", "S1", "S2", "S3"]
NAMED = {
    "NAMED_final705": {"002849": 50., "002597": 50., "003026": 50., "004496": 50.,
                       "008844": 75., "003078": 75., "460008": 50.},
    "NAMED_def905": {"002849": 50., "002597": 50., "003026": 50., "004496": 50.,
                     "008844": 150., "003078": 150., "460008": 100.},
    "NAMED_old1500": {"002849": 112.5, "002597": 112.5, "003026": 112.5,
                      "004496": 112.5, "008844": 260., "003078": 260.,
                      "460008": 225.},
}
EXT_ACT = [0, 200, 400, 600]
EXT_BONDS = list(range(1600, 2501, 100))
CONSISTENCY_CONFIGS = ["NAMED_final705", "NAMED_old1500", "act600_bond900_eq"]


def build_configs():
    todo = []
    for act in range(0, 601, 50):
        todo.append((f"act{act}_bond0", act, 0, "eq"))
        for bond in range(100, 1501, 100):
            for sp in SPLITS:
                todo.append((f"act{act}_bond{bond}_{sp}", act, bond, sp))
    for name, extra in NAMED.items():
        todo.append((name, None, None, "named"))
    for act in EXT_ACT:
        for bond in EXT_BONDS:
            todo.append((f"act{act}_bond{bond}_eq", act, bond, "eq"))
    return todo


def plan_of(name, act, bond, sp):
    if sp == "named":
        return {**FIXED305, **NAMED[name]}
    return make_plan(act, bond, sp)


def static_replay(plan, cal, series, fee_map, cap_map):
    P = {c: series[c].reindex(cal).to_numpy() for c in plan}
    legs = [FundLeg(code=c, daily=v, sleeve=c, group=GROUP[c], cap=cap_map[c])
            for c, v in plan.items()]
    summ, frame, _ = replay_portfolio(
        cal, P, PortfolioCfg(legs=legs, budget=sum(plan.values()), fee_map=fee_map))
    return summ, frame


def metrics_from_path(wealth, cal, budget):
    unit, prev, us = 1., 0., []
    for v in wealth:
        unit *= v / (prev + budget) if prev + budget > 0 else 1.
        prev = v
        us.append(unit)
    unit = np.asarray(us)
    dd = 1 - unit / np.maximum.accumulate(unit)
    yrs = (cal[-1] - cal[0]).days / 365.2425
    twr = float(unit[-1] ** (1 / yrs) - 1)
    r = np.diff(unit) / unit[:-1]
    ddev = float(np.sqrt(252 * np.mean(np.minimum(r, 0) ** 2)))
    t = np.asarray((cal - cal[0]).days) / 365.2425
    flows = np.full(len(cal), budget)
    try:
        xirr = float(brentq(lambda x: wealth[-1] / (1 + x) ** t[-1]
                            - np.sum(flows / (1 + x) ** t), -.999, 100.))
    except Exception:
        xirr = np.nan
    return {"twr": twr, "xirr": xirr, "mdd": float(dd.max()),
            "cdar95": float(dd[dd >= np.quantile(dd, .95)].mean()),
            "sortino": twr / ddev if ddev > 0 else np.nan,
            "calmar": twr / float(dd.max()), "final": float(wealth[-1])}


def sleeve_strategies(cal, P300, score, fee_buy, cap, rf_daily):
    tp = TakeProfitCfg(fee_buy=fee_buy, fee_redeem=.0005, cap=cap)
    s0 = replay_csi300_combo(cal, P300, score, 100.,
                             tp_cfg=TakeProfitCfg(score_threshold=-np.inf,
                                                  fee_buy=fee_buy, fee_redeem=.0005,
                                                  cap=cap))
    s1 = replay_csi300_combo(cal, P300, score, 100., tp_cfg=tp)
    s2 = replay_csi300_combo(cal, P300, score, 100., sl1_cfg=SL1_V4,
                             settle_days=3, release_days=20, reinvest=True, rf_daily=rf_daily, execution_cfg=tp)
    s3 = replay_csi300_combo(cal, P300, score, 100., tp_cfg=tp, sl1_cfg=SL1_V4,
                             settle_days=3, release_days=20, reinvest=True, rf_daily=rf_daily, execution_cfg=tp)
    return {"S0": s0, "S1": s1, "S2": s2, "S3": s3}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    codes = sorted(set(FIXED305) | set(ACT) | set(BONDS))
    series = {c: load(c, a.data_dir) for c in codes}
    caps = pd.read_csv(a.caps, dtype={"code": str}).drop_duplicates("code").set_index("code")
    fee_map, cap_map = {}, {}
    for c in codes:
        f = pd.to_numeric(caps.loc[c].front_fee, errors="coerce") if c in caps.index else np.nan
        fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005
        v = pd.to_numeric(caps.loc[c].daily_cap, errors="coerce") if c in caps.index else np.nan
        cap_map[c] = float(v) if np.isfinite(v) and v > 0 else np.inf
    dly = pd.read_csv(a.daily)
    dly.date = pd.to_datetime(dly.date)
    cal_full = dly[dly.csi300_price_index.notna()].drop_duplicates("date") \
        .set_index("date").sort_index().index
    from scripts.selection_v4_dynamic import V_SRC, factor_score
    fac = pd.read_csv(a.factors)
    score_full = factor_score(fac, *V_SRC["active_new"], cal_full)

    configs = build_configs()
    rows, checks = [], []
    t0 = time.time()
    for s0d, e0d in WINDOWS:
        wname = f"{s0d}..{e0d}"
        cal = cal_full[(cal_full >= s0d) & (cal_full <= e0d)]
        score = np.asarray(score_full[(cal_full >= s0d) & (cal_full <= e0d)], float)
        P300 = series[CSI300_CODE].reindex(cal).to_numpy()
        sleeves = sleeve_strategies(cal, P300, score, fee_map[CSI300_CODE],
                                    cap_map[CSI300_CODE], pd.to_numeric(dly.drop_duplicates("date").set_index("date").risk_free_daily, errors="coerce").reindex(cal).to_numpy())
        base_w = sleeves["S0"]["wealth"]
        n_tp = {s: sum(1 for e in sleeves[s]["events"] if e["kind"] == "TP_SELL")
                for s in STRATS}
        n_sl = {s: sum(1 for e in sleeves[s]["events"] if e["kind"] == "SL_SELL")
                for s in STRATS}
        sleeve_cost = {}
        for s in STRATS:
            r = sleeves[s]
            buys_cost = float(r["buys"].sum()) * fee_map[CSI300_CODE]
            sells_cost = sum(e["amount"] for e in r["events"]
                             if e["kind"] in ("TP_SELL", "SL_SELL")) * .0005
            sleeve_cost[s] = buys_cost + sells_cost
        for name, act, bond, sp in configs:
            plan = plan_of(name, act, bond, sp)
            budget = sum(plan.values())
            summ, frame = static_replay(plan, cal, series, fee_map, cap_map)
            static_value = frame["value"].to_numpy()
            static_cash = frame["cash"].to_numpy()
            static_cost = float(sum(frame[f"buy_{c}"].sum() * fee_map[c]
                                    for c in plan))
            # consistency validation on representative configs
            if name in CONSISTENCY_CONFIGS:
                plan_wo = {k: v for k, v in plan.items() if k != CSI300_CODE}
                _, frame_wo = static_replay(plan_wo, cal, series, fee_map, cap_map)
                direct = frame_wo["value"].to_numpy() + base_w
                accel = static_value
                diff = float(np.max(np.abs(direct - accel)))
                checks.append({"window": wname, "config": name,
                               "max_abs_diff": diff,
                               "ok": bool(diff < 1e-6)})
                if diff >= 1e-6:
                    raise SystemExit(
                        f"acceleration consistency FAILED on {name}/{wname}: {diff}")
            for s in STRATS:
                combined = static_value - base_w + sleeves[s]["wealth"]
                cash_c = static_cash - sleeves["S0"]["cash"] + sleeves[s]["cash"]
                m = metrics_from_path(combined, cal, budget)
                rows.append({"window": wname, "config": name, "strategy": s,
                             "act_total": act, "bond_total": bond, "bond_split": sp,
                             "budget": budget, **m,
                             "avg_cash_share": float(np.mean(cash_c / combined)),
                             "costs": static_cost - sleeve_cost["S0"] + sleeve_cost[s],
                             "n_tp": n_tp[s], "n_sl": n_sl[s],
                             "invested": budget * len(cal)})
        print(f"{wname} done {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    # relative metrics: vs same-config S0 and vs old1500 S0 (same window)
    for w in df.window.unique():
        g = df[df.window == w]
        old = g[(g.config == "NAMED_old1500") & (g.strategy == "S0")].iloc[0]
        idx = df.window == w
        for m in ("twr", "mdd", "cdar95", "sortino", "calmar"):
            df.loc[idx, f"d_{m}_vs_old1500S0"] = df.loc[idx, m] - old[m]
        s0map = g[g.strategy == "S0"].set_index("config")
        for cfg in s0map.index:
            m2 = idx & (df.config == cfg)
            for m in ("twr", "mdd", "cdar95", "sortino", "calmar"):
                df.loc[m2, f"d_{m}_vs_S0"] = df.loc[m2, m] - s0map.loc[cfg, m]
    df.to_csv(a.out / "joint_grid_results.csv", index=False)
    pd.DataFrame(checks).to_csv(a.out / "consistency_check.csv", index=False)

    fr = []
    for (w, s), g in df.groupby(["window", "strategy"]):
        for i, r in g.iterrows():
            dom = ((g.twr >= r.twr) & (g.mdd <= r.mdd) &
                   ((g.twr > r.twr) | (g.mdd < r.mdd))).any()
            fr.append({"window": w, "strategy": s, "config": r.config,
                       "on_frontier": not dom, "twr": r.twr, "mdd": r.mdd,
                       "sortino": r.sortino, "calmar": r.calmar,
                       "budget": r.budget, "act_total": r.act_total,
                       "bond_total": r.bond_total, "bond_split": r.bond_split})
    # overall frontier per window (across strategies)
    for w, g in df.groupby("window"):
        for i, r in g.iterrows():
            dom = ((g.twr >= r.twr) & (g.mdd <= r.mdd) &
                   ((g.twr > r.twr) | (g.mdd < r.mdd))).any()
            fr.append({"window": w, "strategy": "ANY", "config": f"{r.config}|{r.strategy}",
                       "on_frontier": not dom, "twr": r.twr, "mdd": r.mdd,
                       "sortino": r.sortino, "calmar": r.calmar,
                       "budget": r.budget, "act_total": r.act_total,
                       "bond_total": r.bond_total, "bond_split": r.bond_split})
    pd.DataFrame(fr).to_csv(a.out / "joint_frontier.csv", index=False)
    json.dump({"status": "SEEN_HISTORY_RESEARCH", "windows": WINDOWS,
               "n_configs": len(configs), "strategies": STRATS,
               "consistency": checks, "runtime_s": time.time() - t0,
               "sl1": "H=252 c=1 f=.25 r=1 a=1 reinvest release20d (V4 frozen)",
               "tp": "TakeProfitCfg frozen (75c7dfb)"},
              open(a.out / "manifest.json", "w"), indent=2)
    print(f"done {len(configs)}x4x{len(WINDOWS)} rows, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
