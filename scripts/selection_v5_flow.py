#!/usr/bin/env python3
"""V5 flow-risk / rebalancing / real-fee comparison (predeclared strategies).

Implements the algorithm revision agreed after the V4 review:
  A  static, legacy flat fee 0.05%        (old baseline, for fee isolation)
  A' static, real per-fund front fees     (new honest baseline)
  B  V-model dynamic lambda=0.25, real fees           (V4 recommendation)
  C  waterfill rebalancing only (lambda=0, rebalance=True), real fees
  D  B + flow risk control D=4% (new money -> bonds, no selling), real fees
  E  B + flow risk control D=6%, real fees
  F  C + flow risk control D=4%, real fees
Per-leg take-profit/stop-loss state machines are REMOVED from the candidate
set (V4 P5 evidence: zero net effect at portfolio level).
Windows: same 8 fixed windows as the V4 joint replay. Configs: the 4 frozen
joint configs. Pseudo-OOS as before.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from scripts.selection_v4_dynamic import V_SRC, factor_score

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
FIXED_GROUP = {c: ("gold" if c == "000218" else "china" if c == "110020" else "foreign") for c in FIXED305}
DYN_SLEEVES = ("policy_new", "short_new", "pure_new", "active_new")
STRATEGIES = [
    ("A_static_oldfee",  dict(fee="old")),
    ("A_static_realfee", dict(fee="real")),
    ("B_dynV_realfee",   dict(fee="real", dyn=.25)),
    ("B_directV_realfee", dict(fee="real", dyn=.25, direct=True)),
    ("C_waterfill",      dict(fee="real", reb=True)),
    ("D_dynV_flow4",     dict(fee="real", dyn=.25, flow=.04)),
    ("E_dynV_flow6",     dict(fee="real", dyn=.25, flow=.06)),
    ("F_waterfill_flow4", dict(fee="real", reb=True, flow=.04)),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", type=Path, required=True)
    p.add_argument("--caps", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    spec = json.loads(a.configs.read_text())
    caps_df = pd.read_csv(a.caps, dtype={"code": str}).set_index("code")
    daily = pd.read_csv(a.daily)
    cal_full = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))
    fac = pd.read_csv(a.factors)
    cal_long = cal_full[(cal_full >= "2020-10-15")]
    scores_long = {s: factor_score(fac, *V_SRC[s], cal_long) for s in DYN_SLEEVES}

    cache = {}
    def series(code):
        if code not in cache:
            t = pd.read_csv(a.data_dir / f"{code}.csv")
            cache[code] = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                                    index=pd.DatetimeIndex(t.date))
        return cache[code]

    rows = []
    for cfg_name, cfg in spec["configs"].items():
        legs_d = cfg["legs"]
        B = sum(legs_d.values())
        act = [c for c in legs_d if spec["leg_class"].get(c) == "active_eq"]
        pure = [c for c in legs_d if c in ("002175", "460008")]
        pol = [c for c in legs_d if c in ("009615", "008844")]
        sht = [c for c in legs_d if c in ("016662", "003078")]
        sleeve_of = {**{c: "active_new" for c in act}, **{c: "pure_new" for c in pure},
                     **{c: "policy_new" for c in pol}, **{c: "short_new" for c in sht}}
        legs = [FundLeg(code=c, daily=v, sleeve=(sleeve_of.get(c) or f"fixed_{c}"),
                        group=(FIXED_GROUP.get(c) or ("china" if sleeve_of.get(c) == "active_new" else "bond")))
                for c, v in legs_d.items()]
        # Current limits are only a static scenario, not historical availability.
        for leg in legs:
            if leg.code in caps_df.index:
                cap = pd.to_numeric(caps_df.loc[leg.code].daily_cap, errors="coerce")
                if np.isfinite(cap) and cap >= 0:
                    leg.cap = float(cap)
        fee_map = {}
        for c in legs_d:
            if c in caps_df.index:
                f = pd.to_numeric(caps_df.loc[c].front_fee, errors="coerce")
                fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005
            else:
                fee_map[c] = .0005
        new_money = B - sum(FIXED305.values())
        dyn_w = {s: sum(l.daily for l in legs if l.sleeve == s) / new_money for s in DYN_SLEEVES}
        for wname, (s0, e0) in spec["windows"].items():
            cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
            if len(cal) < 20:
                continue
            lidx = (cal_long >= s0) & (cal_long <= e0)
            S = {s: v[lidx] for s, v in scores_long.items()}
            P = {c: series(c).reindex(cal).to_numpy() for c in legs_d}
            for sname, opt in STRATEGIES:
                fm = None if opt.get("fee") == "old" else fee_map
                pcfg = PortfolioCfg(legs=legs, budget=B,
                                    dynamic_lambda=opt.get("dyn", 0.),
                                    dyn_weights=dyn_w if (opt.get("dyn") or opt.get("reb")) else None,
                                    dyn_scores=S if (opt.get("dyn") or opt.get("reb")) else None,
                                    rebalance=bool(opt.get("reb")),
                                    allocation_mode="direct" if opt.get("direct") else "gap",
                                    risk_mode="flow" if opt.get("flow") else "off",
                                    risk_dd=opt.get("flow", .04),
                                    fee_map=fm)
                summ, frame, _ = replay_portfolio(cal, P, pcfg)
                rows.append({"config": cfg_name, "window": wname, "strategy": sname, **summ})
                print(cfg_name, wname, sname, "twr=%.4f mdd=%.4f xirr=%.4f risk_days=%d"
                      % (summ["twr_cagr"], summ["mdd"], summ["xirr"], summ["risk_days"]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "flow_trials.csv", index=False)
    (a.out / "flow_manifest.json").write_text(json.dumps({
        "strategies": [s for s, _ in STRATEGIES],
        "fee_source": "caps_asof front_fee (listed rate, conservative; channels often discount to 10%)",
        "flow_rule": "dd>=D at yesterday close -> new money (non-fixed sleeves) to bond sleeves; recover at D/2; NO selling",
        "note": "pseudo-OOS; per-leg TP/SL removed from candidate set (V4 P5 evidence)"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
