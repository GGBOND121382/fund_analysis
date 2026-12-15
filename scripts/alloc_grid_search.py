#!/usr/bin/env python3
"""Coarse allocation grid search around the frozen 305 core (2026-12).

Spec (user-approved): active equity total 0..600 step 50 (equal weight across
002849/002597/003026/004496); bond total 0..1500 step 100 with three internal
splits (equal 1:1:1, 3:3:2, old-1500 ratio 260:260:225); exact 705/905/1500
plans included as named rows. Frozen: M0, candidate pool, 305 core, timing.

Diagnostics per config per window: budget, TWR, XIRR, MDD, CDaR95, Sortino,
Calmar, risky flow share, risky variance contribution (so mechanical
bond-loading is distinguishable from genuine improvement).

No final selection is made here; results feed a later pick. All windows are
seen history (pseudo-OOS).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.final_alloc_revision import FIXED305, GROUP, ACT, BONDS, load, run_config

ACT_TOTALS = list(range(0, 601, 50))
BOND_TOTALS = list(range(0, 1501, 100))
SPLITS = {"eq": (1 / 3, 1 / 3, 1 / 3), "332": (3 / 8, 3 / 8, 2 / 8),
          "old": (260 / 745, 260 / 745, 225 / 745)}
WINDOWS = [("2021-08-09", "2026-12-11"), ("2024-04-15", "2026-12-11"),
           ("2025-07-01", "2026-12-11")]
NAMED = {
    "final705": {"002849": 50., "002597": 50., "003026": 50., "004496": 50.,
                 "008844": 75., "003078": 75., "460008": 50.},
    "def905": {"002849": 50., "002597": 50., "003026": 50., "004496": 50.,
               "008844": 150., "003078": 150., "460008": 100.},
    "old1500": {"002849": 112.5, "002597": 112.5, "003026": 112.5, "004496": 112.5,
                "008844": 260., "003078": 260., "460008": 225.},
}


def make_plan(act_total, bond_total, split):
    plan = dict(FIXED305)
    if act_total > 0:
        for c in ACT:
            plan[c] = act_total / 4
    if bond_total > 0:
        for c, w in zip(BONDS, SPLITS[split]):
            plan[c] = round(bond_total * w, 4)
    return plan


def risky_diagnostics(plan, cal, series, unit):
    """Flow share and variance contribution of the non-bond sleeves."""
    risky = [c for c in plan if GROUP[c] != "bond"]
    w = np.array([plan[c] for c in risky], float)
    share = w.sum() / sum(plan.values())
    w /= w.sum()
    px = np.column_stack([pd.Series(series[c].reindex(cal)).ffill().to_numpy() for c in risky])
    r = px[1:] / px[:-1] - 1
    r_risky = r @ w
    rp = np.diff(unit) / unit[:-1]
    ok = np.isfinite(r_risky) & np.isfinite(rp)
    if ok.sum() < 60 or np.var(rp[ok]) < 1e-12:
        return share, np.nan
    contrib = share * np.cov(r_risky[ok], rp[ok])[0, 1] / np.var(rp[ok])
    return float(share), float(contrib)


def eval_plan(plan, cal, series, fee_map):
    from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
    from scipy.optimize import brentq
    P = {c: series[c].reindex(cal).to_numpy() for c in plan}
    legs = [FundLeg(code=c, daily=v, sleeve=c, group=GROUP[c]) for c, v in plan.items()]
    _, frame, _ = replay_portfolio(cal, P, PortfolioCfg(
        legs=legs, budget=sum(plan.values()), fee_map=fee_map))
    B = sum(plan.values())
    unit, prev, us = 1., 0., []
    for v in frame["value"].to_numpy():
        unit *= v / (prev + B) if prev + B > 0 else 1.
        prev = v
        us.append(unit)
    unit = np.asarray(us)
    dd = 1 - unit / np.maximum.accumulate(unit)
    yrs = (cal[-1] - cal[0]).days / 365.2425
    twr = float(unit[-1] ** (1 / yrs) - 1)
    r = np.diff(unit) / unit[:-1]
    ddev = float(np.sqrt(252 * np.mean(np.minimum(r, 0) ** 2)))
    t = np.asarray((cal - cal[0]).days) / 365.2425
    flows = np.full(len(cal), B)
    try:
        xirr = float(brentq(lambda x: frame["value"].iloc[-1] / (1 + x) ** t[-1]
                            - np.sum(flows / (1 + x) ** t), -.999, 100.))
    except Exception:
        xirr = np.nan
    share, contrib = risky_diagnostics(plan, cal, series, unit)
    return {"budget": B, "twr": twr, "xirr": xirr, "mdd": float(dd.max()),
            "cdar95": float(dd[dd >= np.quantile(dd, .95)].mean()),
            "sortino": twr / ddev if ddev > 0 else np.nan,
            "calmar": twr / float(dd.max()),
            "risky_flow_share": share, "risky_var_contrib": contrib}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    codes = sorted(set(FIXED305) | set(ACT) | set(BONDS))
    series = {c: load(c, a.data_dir) for c in codes}
    caps = pd.read_csv(a.caps, dtype={"code": str}).drop_duplicates("code").set_index("code")
    fee_map = {}
    for c in codes:
        f = pd.to_numeric(caps.loc[c].front_fee, errors="coerce") if c in caps.index else np.nan
        fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005
    dly = pd.read_csv(a.daily)
    dly.date = pd.to_datetime(dly.date)
    cal_full = dly[dly.csi300_price_index.notna()].drop_duplicates("date").set_index("date").sort_index().index

    todo = []
    for act in ACT_TOTALS:
        todo.append((f"act{act}_bond0", act, 0, "eq"))
        for bond in BOND_TOTALS[1:]:
            for sp in SPLITS:
                todo.append((f"act{act}_bond{bond}_{sp}", act, bond, sp))
    t0 = time.time()
    rows = []
    for s0, e0 in WINDOWS:
        cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
        for name, act, bond, sp in todo:
            m = eval_plan(make_plan(act, bond, sp), cal, series, fee_map)
            rows.append({"window": f"{s0}..{e0}", "config": name, "act_total": act,
                         "bond_total": bond, "bond_split": sp, **m})
        for name, extra in NAMED.items():
            plan = {**FIXED305, **extra}
            m = eval_plan(plan, cal, series, fee_map)
            rows.append({"window": f"{s0}..{e0}", "config": f"NAMED_{name}",
                         "act_total": sum(extra[c] for c in ACT),
                         "bond_total": sum(extra[c] for c in BONDS),
                         "bond_split": "named", **m})
        print(f"window {s0} done, {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "config_grid.csv", index=False)

    # per-window efficient frontier: for each config, dominated = exists other
    # with twr >= and mdd <= (strictly one). Reported per window.
    fr = []
    for w, g in df.groupby("window"):
        for i, r in g.iterrows():
            dom = ((g.twr >= r.twr) & (g.mdd <= r.mdd) &
                   ((g.twr > r.twr) | (g.mdd < r.mdd))).any()
            fr.append({"window": w, "config": r.config, "on_frontier": not dom,
                       "twr": r.twr, "mdd": r.mdd, "sortino": r.sortino,
                       "calmar": r.calmar, "budget": r.budget,
                       "act_total": r.act_total, "bond_total": r.bond_total,
                       "bond_split": r.bond_split})
    pd.DataFrame(fr).to_csv(a.out / "frontier.csv", index=False)
    json.dump({"status": "SEEN_HISTORY_RESEARCH", "windows": WINDOWS,
               "grid": {"act": ACT_TOTALS, "bond": BOND_TOTALS, "splits": list(SPLITS)},
               "n_configs": len(todo) + len(NAMED), "runtime_s": time.time() - t0,
               "note": "no selection made; frontier = not (TWR,MDD)-dominated per window"},
              open(a.out / "manifest.json", "w"), indent=2)
    print(f"done: {len(todo)+len(NAMED)} configs x {len(WINDOWS)} windows, "
          f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
