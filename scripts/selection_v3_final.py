#!/usr/bin/env python3
"""P7: final joint replay of the frozen v3 configuration.

Config (frozen by inner-fold evidence only):
  selection NEW_TOP (008844/003078/460008 + 002849/002597/003026/004496),
  M0_v2 weights + FUSION_EQ, reference B=1500, e=.10 (defensive default after
  NO_FEASIBLE at strict gates), d=.10.
Timing: only classes with inner-validated winners get an overlay (csi300 class
 -> 110020 leg; active equity class -> 4 active legs). Gold/QDII/bond legs run
 without timing (UNVALIDATED families stay off, per task acceptance rules).
Combos: TP{off,on} x SL{off,on}. Sleeve-level sims combined additively;
portfolio TWR/XIRR/MDD recomputed from combined flows.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.timing_v3 import AssetCfg, TP2Cfg, SL1Cfg, SL2Cfg, simulate

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
B, E, D = 1500., .10, .10
C = B - sum(FIXED305.values()) - B * E - B * D
LEGS = ([(c, v, "fixed") for c, v in FIXED305.items()] +
        [("460008", B * D, "pure_new"), ("008844", C * 2 / 3, "policy_new"),
         ("003078", C / 3, "short_new")] +
        [(c, B * E / 4, "active_new") for c in ("002849", "002597", "003026", "004496")])
# Inner-validated class winners (timing_decisions.json; see REPORT for evidence).
CLASS_RULES = {
    "csi300": {"tp": TP2Cfg(g0=.10, d=.05, f=.50, k=1, d_min=.03),
               "sl": SL1Cfg(H=252, c=1, f=.50, r=3)},
    "active_eq": {"tp": TP2Cfg(g0=.10, d=.10, f=.10),
                  "sl": SL1Cfg(H=126, c=1, f=.50, r=3)},
}
LEG_CLASS = {"110020": "csi300", "002849": "active_eq", "002597": "active_eq",
             "003026": "active_eq", "004496": "active_eq"}
FOLDS = [("2024-04-15", "2025-04-15"), ("2025-04-15", "2026-04-15"), ("2026-04-15", "2026-12-11")]


def combine(results, budget, dates):
    W = sum(r["wealth"] for _, r in results)
    fl = np.full(len(W), float(budget))
    days = pd.DatetimeIndex(dates)
    yrs = (days - days[0]).days / 365.2425
    unit = 1.; peak = 1.; prev = 0.; mdd = 0.
    units = []
    for i in range(len(W)):
        unit *= W[i] / (prev + fl[i]) if prev + fl[i] > 0 else 1.
        prev = W[i]; peak = max(peak, unit); mdd = max(mdd, 1 - unit / peak)
        units.append(unit)
    twr = float(unit ** (1 / yrs[-1]) - 1)
    try:
        xirr = float(brentq(lambda r: float(W[-1] / (1 + r) ** yrs[-1] - np.sum(fl / (1 + r) ** yrs)), -.999, 100.))
    except Exception:
        xirr = np.nan
    return {"twr_cagr": twr, "xirr": xirr, "mdd": float(mdd), "final": float(W[-1]),
            "invested": float(fl.sum())}, np.asarray(units)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    daily = pd.read_csv(a.daily)
    cal = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))
    cal = cal[(cal >= "2024-04-15") & (cal <= "2026-12-11")]
    rf = daily.set_index(pd.to_datetime(daily.date)).risk_free_daily.reindex(cal).ffill().fillna(0.).to_numpy()
    rows = []
    all_events = []
    for tp_on, sl_on in ((False, False), (True, False), (False, True), (True, True)):
        results = []
        for code, amount, sleeve in LEGS:
            t = pd.read_csv(a.data_dir / f"{code}.csv")
            s = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                          index=pd.DatetimeIndex(t.date))
            # execution needs actual prices; NaN days skip buys inside simulate? simulate
            # assumes continuous prices -> ffill for the sim, note as approximation.
            P = s.reindex(cal).ffill().to_numpy()
            if np.isnan(P[0]):
                # fund not yet trading at window start (019736 starts 2024-03-22, ok)
                P = pd.Series(P).bfill().to_numpy()
            cls = LEG_CLASS.get(code)
            rules = CLASS_RULES.get(cls, {})
            cfg = AssetCfg(code=code, buy_daily=amount,
                           tp2=rules.get("tp") if tp_on else None,
                           sl1=rules.get("sl") if sl_on else None)
            r = simulate(cal, P, cfg, rf_daily=rf)
            results.append((code, r))
            for i, kind, amt, gain in r["events"]:
                all_events.append({"combo": f"TP{int(tp_on)}_SL{int(sl_on)}", "code": code,
                                   "date": str(cal[i].date()), "kind": kind,
                                   "amount": amt, "gain": gain})
        summ, units = combine(results, B, cal)
        # per-fold metrics from chained units (no reset)
        u = pd.Series(units, index=cal)
        fold_rows = {}
        for s0, e0 in FOLDS:
            w = u.loc[(u.index > s0) & (u.index <= e0)]
            g = w / w.iloc[0]
            yrs = (w.index[-1] - w.index[0]).days / 365.2425
            fold_rows[f"{s0}~{e0}"] = {"twr": float(g.iloc[-1] ** (1 / yrs) - 1),
                                       "mdd": float((1 - g / g.cummax()).max())}
        rows.append({"combo": f"TP{int(tp_on)}_SL{int(sl_on)}", **summ,
                     "folds": json.dumps(fold_rows)})
        print(rows[-1]["combo"], "twr=%.4f mdd=%.4f xirr=%.4f" % (summ["twr_cagr"], summ["mdd"], summ["xirr"]),
              fold_rows, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "final_combos.csv", index=False)
    pd.DataFrame(all_events).to_csv(a.out / "final_events.csv", index=False)
    meta = {"B": B, "e": E, "d": D, "legs": LEGS, "rules": {k: {"tp": str(v["tp"]), "sl": str(v["sl"])}
            for k, v in CLASS_RULES.items()}, "window": [str(cal[0].date()), str(cal[-1].date())],
            "note": "sleeve-level timing sims combined additively; prices ffilled within window (PROXY)"}
    (a.out / "final_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
