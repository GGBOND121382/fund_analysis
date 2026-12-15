#!/usr/bin/env python3
"""Final allocation revision (2026-12): due diligence + config comparison.

Answers the revision task on frozen candidates only:
  A. active funds (002849/002597/003026/004496) vs CSI300 proxy (110020):
     full/3y/1y CAGR, excess CAGR, rolling-1y/3y excess hit rates, MDD,
     downside deviation, Sortino, pairwise correlations, marginal contribution
     to the 305 core (each at +50 CNY/day);
  B. bond funds (008844/003078/460008): vol, MDD, worst 63d, negative-day
     share, behaviour in the 2022-Q4 bond crash and the 2026-10/11 adjustment;
  C. config comparison (305 core, +bonds, +active, +both, old 1500 plan) over
     three windows with TWR / XIRR / MDD / CDaR95 / Sortino / Calmar.

No new research: frozen M0, frozen pool, frozen 305 core, frozen CSI300 rule.
Outputs CSVs + manifest into --out. Window start 2021-08-09 = first date all
candidate funds have total-return history (008844 inception).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
ACT200 = {"002849": 50.0, "002597": 50.0, "003026": 50.0, "004496": 50.0}
BOND200 = {"008844": 75.0, "003078": 75.0, "460008": 50.0}
BOND400 = {"008844": 150.0, "003078": 150.0, "460008": 100.0}
OLD_NEW = {"008844": 260.0, "003078": 260.0, "460008": 225.0,
           "002849": 112.5, "002597": 112.5, "003026": 112.5, "004496": 112.5}
CONFIGS = {
    "C0_305_only": FIXED305,
    "C1_305+bond400": {**FIXED305, **BOND400},
    "C2_305+act200": {**FIXED305, **ACT200},
    "C3_305+act200+bond400": {**FIXED305, **ACT200, **BOND400},
    "C3b_305+act200+bond200": {**FIXED305, **ACT200, **BOND200},
    "C4_old1500": {**FIXED305, **OLD_NEW},
}
GROUP = {**{c: "foreign" for c in ("539001", "019441", "019172", "016452", "017641", "096001")},
         "019736": "foreign", "000218": "gold", "110020": "china",
         "008844": "bond", "003078": "bond", "460008": "bond",
         "002849": "china", "002597": "china", "003026": "china", "004496": "china"}
ACT = ["002849", "002597", "003026", "004496"]
BONDS = ["008844", "003078", "460008"]
WINDOWS = [("2021-08-09", "2026-12-11"), ("2024-04-15", "2026-12-11"),
           ("2025-07-01", "2026-12-11")]


def load(c, dd):
    t = pd.read_csv(dd / f"{c}.csv")
    s = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                  index=pd.DatetimeIndex(pd.to_datetime(t.date)))
    return s[(s > 0) & np.isfinite(s)].sort_index().groupby(level=0).last()


def fund_metrics(s):
    r = s.pct_change().dropna()
    yrs = len(r) / 252
    unit = (1 + r).cumprod()
    cagr = unit.iloc[-1] ** (1 / yrs) - 1
    mdd = float((1 - unit / unit.cummax()).max())
    ddev = float(np.sqrt(252 * np.mean(np.minimum(r, 0) ** 2)))
    vol = float(r.std() * np.sqrt(252))
    return {"cagr": float(cagr), "mdd": mdd, "downside_dev": ddev, "vol": vol,
            "sortino": float(cagr / ddev) if ddev > 0 else np.nan,
            "neg_day_share": float((r < 0).mean()),
            "worst_63d": float((s / s.shift(63) - 1).min())}


def run_config(plan, cal, series, fee_map):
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
    return {"budget": B, "twr": twr, "xirr": xirr, "mdd": float(dd.max()),
            "cdar95": float(dd[dd >= np.quantile(dd, .95)].mean()),
            "sortino": twr / ddev if ddev > 0 else np.nan,
            "calmar": twr / float(dd.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    codes = sorted(set(FIXED305) | set(ACT200) | set(BOND400))
    S = {c: load(c, a.data_dir) for c in codes}
    caps = pd.read_csv(a.caps, dtype={"code": str}).drop_duplicates("code").set_index("code")
    fee_map = {}
    for c in codes:
        f = pd.to_numeric(caps.loc[c].front_fee, errors="coerce") if c in caps.index else np.nan
        fee_map[c] = float(f) / 100. if np.isfinite(f) else .0005

    # ---- A. active fund due diligence (common window with 110020) ----
    bench = S["110020"]
    rows = []
    for c in ACT:
        s = S[c]
        cal = s.index.intersection(bench.index)
        s, b = s.reindex(cal), bench.reindex(cal)
        for lbl, sub in (("full", s), ("3y", s[s.index >= s.index[-1] - pd.DateOffset(years=3)]), ("1y", s[s.index >= s.index[-1] - pd.DateOffset(years=1)])):
            bsub = b.reindex(sub.index)
            m = fund_metrics(sub)
            mb = fund_metrics(bsub)
            r1 = (sub / sub.shift(252)) / (bsub / bsub.shift(252))
            r3 = (sub / sub.shift(756)) / (bsub / bsub.shift(756))
            rows.append({"code": c, "window": lbl, "cagr": m["cagr"], "mdd": m["mdd"],
                         "downside_dev": m["downside_dev"], "vol": m["vol"],
                         "sortino": m["sortino"],
                         "bench_cagr": mb["cagr"], "excess_cagr": m["cagr"] - mb["cagr"],
                         "roll1y_excess_hit": float((r1.dropna() > 1).mean()),
                         "roll3y_excess_hit": float((r3.dropna() > 1).mean())})
    pd.DataFrame(rows).to_csv(a.out / "active_fund_due_diligence.csv", index=False)

    # correlation matrix (pairwise-complete daily returns, full window)
    R = pd.DataFrame({c: S[c].pct_change() for c in ["110020", "096001", "000218"] + ACT + BONDS})
    R.corr(min_periods=252).round(3).to_csv(a.out / "correlation_matrix.csv")

    # ---- B. bond fund verification ----
    brows = []
    for c in BONDS:
        s = S[c]
        m = fund_metrics(s)
        d22 = s["2022-10-31":"2022-12-31"]
        d26 = s["2026-10-29":"2026-11-13"]
        brows.append({"code": c, **m,
                      "ret_2022Q4_bond_crash": float(d22.iloc[-1] / d22.iloc[0] - 1),
                      "ret_2026_adjustment": float(d26.iloc[-1] / d26.iloc[0] - 1),
                      "since": str(s.index[0].date())})
    pd.DataFrame(brows).to_csv(a.out / "bond_fund_verification.csv", index=False)

    # ---- C. config comparison over multiple windows ----
    dly = pd.read_csv(a.daily)
    dly.date = pd.to_datetime(dly.date)
    cal_full = dly[dly.csi300_price_index.notna()].drop_duplicates("date").set_index("date").sort_index().index
    crows = []
    for s0, e0 in WINDOWS:
        cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
        for name, plan in CONFIGS.items():
            m = run_config(plan, cal, S, fee_map)
            crows.append({"window": f"{s0}..{e0}", "config": name, **m})
        # marginal contribution of each active fund at +50 on the 305 core
        base = run_config(FIXED305, cal, S, fee_map)
        for c in ACT:
            m = run_config({**FIXED305, c: 50.0}, cal, S, fee_map)
            crows.append({"window": f"{s0}..{e0}", "config": f"marginal_305+{c}:50",
                          **m, "delta_twr_vs_C0": m["twr"] - base["twr"],
                          "delta_mdd_vs_C0": m["mdd"] - base["mdd"]})
    pd.DataFrame(crows).to_csv(a.out / "config_comparison.csv", index=False)

    json.dump({"status": "SEEN_HISTORY_RESEARCH", "windows": WINDOWS,
               "window_note": "2021-08-09 = first common date (008844 inception)",
               "configs": {k: v for k, v in CONFIGS.items()},
               "decision_rule": "no 5%/4% hard gate; prefer less capital + simpler "
                                "structure when risk-adjusted results are close"},
              open(a.out / "manifest.json", "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
