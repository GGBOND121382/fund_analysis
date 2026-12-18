#!/usr/bin/env python3
"""V9.1 joint portfolio check using FROZEN parameters (hash-verified).

Loads reports/selection_research_v9_1/timing_csi300/frozen_params.json and
rebuilds the strategy configs from the frozen grid definitions -- no
hard-coded grid-centre substitutes. Runs the four combinations the brief
requires (static / TP-only / SL-only / TP+SL) to the extent frozen winners
exist; missing modules are reported as NOT_VALIDATED, not silently replaced.

Sleeve-additive combination with the static 1500/day plan (same method as
final_system_backtest, validated to 1e-9 in V7/V8). Double-fee sensitivity
included. All results SEEN_HISTORY / pseudo-OOS.
"""
from __future__ import annotations
import argparse, dataclasses, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.final_strategy import FINAL_PLAN, CSI300_CODE
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from fundkit.timing_v3 import (AssetCfg, TP1Cfg, TP2Cfg, SL1Cfg, SL2Cfg,
                               simulate, align_valuation, TP1_FREQ)
from scripts.timing_v9_csi300_rerun import (BUY, load_spliced, load_rf_extended,
                                            load_erp, build_grid, sha_obj)
from scripts.final_system_backtest import load, unit_metrics, xirr_of

TOTAL = float(sum(FINAL_PLAN.values()))
WINDOWS = (("train", "2024-04-15", "2025-06-30"),
           ("test", "2025-07-01", "2026-12-11"),
           ("full", "2021-08-09", "2026-12-11"))


def cfg_from_frozen(fam, entry):
    """Rebuild an AssetCfg from the frozen grid param dict (+ stage2 variant)."""
    grid = build_grid(TP1_FREQ["erp"])
    name = entry["trial"]
    if name not in grid:
        raise ValueError(f"frozen trial {name} not in current grid")
    cfg = grid[name][0]
    s2 = entry.get("stage2")
    if s2:
        variant = s2["variant"]
        suffix = variant.split("__", 1)[1]
        # parse r/a/rel tokens like r1_a1.0_rel0 or tpReNone/5/10/20
        if suffix.startswith("tpRe"):
            re_days = suffix[4:]
            cfg = dataclasses.replace(cfg, tp_reentry_days=None if re_days == "None" else int(re_days))
        else:
            parts = suffix.split("_")
            kv = {}
            for p_ in parts:
                if p_.startswith("rel"):
                    kv["rel"] = float(p_[3:])
                elif p_.startswith("r"):
                    kv["r"] = int(p_[1:])
                elif p_.startswith("a"):
                    kv["a"] = float(p_[1:])
            sl = cfg.sl1 or cfg.sl2
            new_sl = dataclasses.replace(sl, r=kv["r"], a=kv["a"])
            cfg = dataclasses.replace(cfg,
                                      sl1=new_sl if cfg.sl1 else None,
                                      sl2=new_sl if cfg.sl2 else None,
                                      reinvest=kv["rel"] > 0,
                                      release_days=int(kv["rel"]) if kv["rel"] else 10)
    return cfg


def combine_cfgs(tp_cfg, sl_cfg):
    kw = dict(tp1=tp_cfg.tp1 if tp_cfg else None,
              tp2=tp_cfg.tp2 if tp_cfg else None,
              tp_reentry_days=tp_cfg.tp_reentry_days if tp_cfg else None,
              sl1=sl_cfg.sl1 if sl_cfg else None,
              sl2=sl_cfg.sl2 if sl_cfg else None,
              reinvest=sl_cfg.reinvest if sl_cfg else False,
              release_days=sl_cfg.release_days if sl_cfg else 10)
    return AssetCfg(code="csi300", buy_daily=BUY, fee_buy=.0005, fee_redeem=.0005, **kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen", type=Path, default=ROOT / "reports/selection_research_v9_1/timing_csi300/frozen_params.json")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    frozen = json.loads(a.frozen.read_text())
    grid = build_grid(TP1_FREQ["erp"])
    grid_params = {k: v[1] for k, v in grid.items()}
    if sha_obj(grid_params) != frozen["grid_sha"]:
        raise ValueError("frozen grid hash mismatch -- refusing to run")

    winners = frozen.get("winners", {})
    tp_fam = next((f for f in ("TP1", "TP2", "TP2vol") if f in winners), None)
    sl_fam = next((f for f in ("SL1", "SL2vol", "SL2fix") if f in winners), None)
    tp_cfg = cfg_from_frozen(tp_fam, winners[tp_fam]) if tp_fam else None
    sl_cfg = cfg_from_frozen(sl_fam, winners[sl_fam]) if sl_fam else None

    caps = pd.read_csv(a.caps, dtype={"code": str}).drop_duplicates("code").set_index("code")
    daily = pd.read_csv(a.daily, parse_dates=["date"])
    daily = daily[daily.csi300_price_index.notna()].drop_duplicates("date").set_index("date").sort_index()
    cal_full = daily.index
    rf_map = load_rf_extended(a.daily, ROOT / "data/factors/rf_chinabond_1y_2011_2018.csv")
    series = {c: load(c, a.data_dir) for c in FINAL_PLAN}
    fee_map = {}
    for c in FINAL_PLAN:
        f = pd.to_numeric(caps.loc[c].front_fee, errors="coerce") if c in caps.index else np.nan
        fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005
    cap_of = {}
    for c in FINAL_PLAN:
        v = pd.to_numeric(caps.loc[c].daily_cap, errors="coerce") if c in caps.index else np.nan
        cap_of[c] = float(v) if np.isfinite(v) and v > 0 else np.inf
    erp = load_erp(ROOT / "data/long_dca/factors_augmented.csv")

    strategies = {"R0": None}
    if tp_cfg:
        strategies["TP_only"] = tp_cfg
    else:
        strategies["TP_only"] = "NOT_VALIDATED"
    if sl_cfg:
        strategies["SL_only"] = sl_cfg
    else:
        strategies["SL_only"] = "NOT_VALIDATED"
    if tp_cfg and sl_cfg:
        strategies["TP_plus_SL"] = combine_cfgs(tp_cfg, sl_cfg)
    else:
        strategies["TP_plus_SL"] = "NOT_VALIDATED"

    rows, events_all = [], []
    for seg, s0, e0 in WINDOWS:
        cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
        if len(cal) < 60:
            continue
        P = {c: series[c].reindex(cal).to_numpy() for c in FINAL_PLAN}
        rf = pd.to_numeric(rf_map.reindex(cal).ffill(), errors="coerce").to_numpy(float)
        if not np.isfinite(rf).all():
            raise ValueError(f"risk-free missing in {seg}")
        val, fresh, prior = align_valuation(cal, erp)
        legs = [FundLeg(code=c, daily=v, sleeve=c, group="china", cap=cap_of[c])
                for c, v in FINAL_PLAN.items()]
        summ, frame, _ = replay_portfolio(cal, P, PortfolioCfg(legs=legs, budget=TOTAL, fee_map=fee_map))
        st_cfg = AssetCfg(code=CSI300_CODE, buy_daily=BUY, fee_buy=fee_map[CSI300_CODE],
                          fee_redeem=.0005)
        st = simulate(cal, P[CSI300_CODE], st_cfg, rf_daily=rf)
        flows = np.full(len(cal), TOTAL)
        rows.append(dict(segment=seg, strategy="R0", twr_cagr=summ["twr_cagr"],
                         mdd=summ["mdd"], xirr=summ["xirr"],
                         final=summ["final"], n_tp=0, n_sl=0, status="OK"))
        for name, cfg in strategies.items():
            if name == "R0":
                continue
            if isinstance(cfg, str):
                rows.append(dict(segment=seg, strategy=name, twr_cagr=np.nan, mdd=np.nan,
                                 xirr=np.nan, final=np.nan, n_tp=np.nan, n_sl=np.nan,
                                 status=cfg))
                continue
            for fee_mult, tag in ((1., ""), (2., "_double_fee")):
                c2 = AssetCfg(**{**cfg.__dict__, "fee_buy": fee_map[CSI300_CODE],
                                 "fee_redeem": .0005 * fee_mult})
                r = simulate(cal, P[CSI300_CODE], c2, val=val, val_fresh=fresh,
                             rf_daily=rf, val_hist=prior)
                combined = frame["value"].to_numpy() - st["wealth"] + r["wealth"]
                m = unit_metrics(combined, cal, TOTAL)
                n_tp = sum(1 for e in r["events"] if e[1].startswith("TP_SELL"))
                n_sl = sum(1 for e in r["events"] if e[1] == "SL_SELL")
                rows.append(dict(segment=seg, strategy=name + tag,
                                 twr_cagr=m["twr_cagr"], mdd=m["mdd"],
                                 xirr=xirr_of(cal, combined[-1], flows),
                                 final=float(combined[-1]), n_tp=n_tp, n_sl=n_sl,
                                 status="OK"))
                if tag == "":
                    for e in r["events"]:
                        events_all.append(dict(segment=seg, strategy=name,
                                               date=str(cal[e[0]].date()), kind=e[1],
                                               amount=float(e[2]), gain=float(e[3])))
        print(seg, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "joint_comparison.csv", index=False)
    pd.DataFrame(events_all).to_csv(a.out / "joint_events.csv", index=False)
    (a.out / "manifest.json").write_text(json.dumps(dict(
        status="SEEN_HISTORY/pseudo-OOS; outer validation FAILED for SL1 "
               "(see outer_evaluation.csv) -> nothing promoted",
        frozen=str(a.frozen), windows=WINDOWS,
        tp_module=tp_fam or "NOT_VALIDATED", sl_module=sl_fam or "NOT_VALIDATED",
        note="configs loaded from frozen_params.json with grid hash verification"), indent=2))
    print(res.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
