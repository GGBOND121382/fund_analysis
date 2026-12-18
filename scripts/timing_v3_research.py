#!/usr/bin/env python3
"""Timing v3 parameter research per asset class (task sections 4/5).

Predeclared grids; inner 12-month validation folds select at most one winner
per family (TP1/TP2/TP2vol/SL1/SL2vol/SL2fix); frozen winners are evaluated
once on three non-overlapping outer 12-month folds. No fold reset: one chained
simulation per trial, fold metrics renormalized from the unit series.

Acceptance (task section 5, engineering thresholds):
  - inner majority of folds: MDD not worse than TP0_SL0 baseline;
  - median inner annualized TWR loss vs baseline <= 0.5pp;
  - >=3 independent exit events across >=2 inner folds;
  - neighborhood: >=half of adjacent grid points pass the two return/risk gates.
Winner: highest median inner Calmar (net return if MDD=0), tie -> lower MDD.
"""
from __future__ import annotations
import argparse, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.timing_v3 import (AssetCfg, TP1Cfg, TP2Cfg, SL1Cfg, SL2Cfg,
                                TP1_FREQ, align_valuation,
                               simulate, perf_stats)

BUY = 100.

ASSETS = {
    "csi300": {"code": "110020", "kind": "equity", "val": "erp"},
    "nasdaq100": {"code": "539001", "kind": "equity", "val": "us_market_pe_neg"},
    "sp500": {"code": "017641", "kind": "equity", "val": "us_market_pe_neg"},
    "sp500ew": {"code": "096001", "kind": "equity", "val": "us_market_pe_neg"},
    "gold": {"code": "000218", "kind": "gold", "val": None},
    "policy_bond": {"code": "009615", "kind": "bond", "val": "yield"},
    "short_bond": {"code": "016662", "kind": "bond", "val": "yield_credit"},
    "pure_bond": {"code": "002175", "kind": "bond", "val": "yield"},
    "active_eq": {"code": "001069", "kind": "equity", "val": "erp"},
}
VAL_SLEEVE = {"csi300": "csi", "nasdaq100": "nasdaq", "sp500": "sp500",
              "sp500ew": "spew", "policy_bond": "policy", "short_bond": "short",
              "pure_bond": "pure", "active_eq": "csi"}


def load_series(code, data_dir):
    t = pd.read_csv(data_dir / f"{code}.csv")
    d = pd.DatetimeIndex(t.date)
    p = pd.to_numeric(t.nav, errors="coerce").to_numpy(float)
    ok = np.isfinite(p) & (p > 0)
    return d[ok], p[ok]


def load_attractiveness(fac_path, asset):
    spec = ASSETS[asset]["val"]
    if spec is None:
        return None
    sleeve = VAL_SLEEVE[asset]
    f = pd.read_csv(fac_path)
    if spec == "yield_credit":
        g1 = f[(f.sleeve == sleeve) & (f.factor == "yield")]
        g2 = f[(f.sleeve == sleeve) & (f.factor == "credit_spread")]
        if g1.empty or g2.empty:
            return None
        x = g1.assign(v=pd.to_numeric(g1.value, errors="coerce"))[["observed_at", "published_at", "v"]]
        y = g2.assign(v=pd.to_numeric(g2.value, errors="coerce"))[["observed_at", "published_at", "v"]]
        z = x.merge(y, on=["observed_at", "published_at"], suffixes=("_y", "_c")).dropna()
        vals = z[["v_y", "v_c"]].to_numpy()
        comp = []
        for i in range(len(z)):
            h = vals[max(0, i - 1260):i + 1]
            comp.append(((h[:, 0] <= vals[i, 0]).mean() + (h[:, 1] <= vals[i, 1]).mean()) / 2)
        out = pd.DataFrame({"date": pd.to_datetime(z.published_at).dt.tz_localize(None).dt.normalize()
                            + pd.Timedelta(days=1), "v": comp})
        return out.sort_values("date")
    factor_name = "us_market_pe" if spec == "us_market_pe_neg" else spec
    g = f[(f.sleeve == sleeve) & (f.factor == factor_name)].copy()
    if g.empty:
        return None
    v = pd.to_numeric(g.value, errors="coerce")
    if spec == "us_market_pe_neg":
        v = -v
    out = pd.DataFrame({"date": pd.to_datetime(g.published_at).dt.tz_localize(None).dt.normalize()
                        + pd.Timedelta(days=1), "v": v})
    return out.dropna().sort_values("date")


def make_folds(dates):
    end = dates[-1]
    outer = []
    e = end
    for _ in range(3):
        s = e - pd.DateOffset(years=1)
        outer.append((s, e)); e = s
    outer = outer[::-1]
    inner = []
    e = outer[0][0]
    while len(inner) < 3 and e - pd.DateOffset(years=1) >= dates[0] + pd.DateOffset(years=2):
        s = e - pd.DateOffset(years=1)
        inner.append((s, e)); e = s
    return inner[::-1], outer


def fold_stats(dates, units, folds):
    d = pd.DatetimeIndex(dates)
    u = pd.Series(units, index=d)
    out = []
    for s, e in folds:
        w = u.loc[(u.index > s) & (u.index <= e)]
        if len(w) < 100:
            out.append({"twr": np.nan, "mdd": np.nan}); continue
        before = u.loc[u.index <= s]
        if before.empty:
            out.append({"twr": np.nan, "mdd": np.nan}); continue
        g = pd.concat([before.iloc[-1:], w]) / before.iloc[-1]
        yrs = (g.index[-1] - g.index[0]).days / 365.2425
        twr = float(g.iloc[-1] ** (1 / yrs) - 1)
        mdd = float((1 - g / g.cummax()).max())
        out.append({"twr": twr, "mdd": mdd})
    return out


def run_asset(asset, spec, dates, P, val, val_fresh, rf, inner, outer, val_hist=None):
    eq = spec["kind"] in ("equity", "gold")
    trials = [("TP0_SL0", AssetCfg(code=asset, buy_daily=BUY))]
    if val is not None:
        for q, f in product((.05, .10, .20), (.10, .25, .50)):
            tp1_kw = TP1_FREQ[spec["val"]]
            trials.append((f"TP1_q{q}_f{f}", AssetCfg(code=asset, buy_daily=BUY,
                                                     tp1=TP1Cfg(q=q, f=f, **tp1_kw))))
    if eq:
        g0s, ds, dmin = (.10, .20, .30), (.05, .10, .15), .03
    else:
        g0s, ds, dmin = (.01, .025, .05), (.005, .01, .02), .002
    for g0, d, f in product(g0s, ds, (.10, .25, .50)):
        trials.append((f"TP2_g{g0}_d{d}_f{f}", AssetCfg(code=asset, buy_daily=BUY, tp2=TP2Cfg(g0=g0, d=d, f=f))))
    for k, f in product((1, 2, 3), (.10, .25, .50)):
        trials.append((f"TP2vol_k{k}_f{f}", AssetCfg(code=asset, buy_daily=BUY,
                       tp2=TP2Cfg(g0=g0s[1], d=ds[1], f=f, k=k, d_min=dmin))))
    for H, c, f in product((63, 126, 252), (1, 3, 5), (.10, .25, .50)):
        trials.append((f"SL1_H{H}_c{c}_f{f}", AssetCfg(code=asset, buy_daily=BUY, sl1=SL1Cfg(H=H, c=c, f=f))))
    for k, c, f in product((1, 2, 3), (1, 3, 5), (.10, .25, .50)):
        trials.append((f"SL2vol_k{k}_c{c}_f{f}", AssetCfg(code=asset, buy_daily=BUY,
                       sl2=SL2Cfg(k=k, d_floor=.05 if eq else .005, c=c, f=f))))
    for d, c, f in product((.05, .10, .15) if eq else (.005, .01, .02), (1, 3, 5), (.10, .25, .50)):
        trials.append((f"SL2fix_d{d}_c{c}_f{f}", AssetCfg(code=asset, buy_daily=BUY,
                       sl2=SL2Cfg(k=None, d_fixed=d, c=c, f=f))))
    rows = []
    events = []
    store = {}
    for name, cfg in trials:
        r = simulate(dates, P, cfg, val=val, val_fresh=val_fresh, rf_daily=rf, val_hist=val_hist)
        st = perf_stats(dates, r["wealth"], BUY)
        fi = fold_stats(dates, st["units"], inner)
        fo = fold_stats(dates, st["units"], outer)
        store[name] = (fi, fo, st)
        fam = name.split("_")[0]
        for i, fs in enumerate(fi):
            rows.append({"asset": asset, "trial": name, "family": fam, "fold": f"inner{i+1}",
                         **fs, "n_events": 0})
        for i, fs in enumerate(fo):
            rows.append({"asset": asset, "trial": name, "family": fam, "fold": f"outer{i+1}", **fs})
        # events per fold
        ev = pd.DataFrame(r["events"], columns=["i", "kind", "amount", "gain"])
        if len(ev):
            ev["date"] = pd.DatetimeIndex(dates)[ev.i]
            ev["asset"] = asset; ev["trial"] = name
            events.append(ev)
            for i, (s, e) in enumerate(inner):
                n = int(((ev.date > s) & (ev.date <= e) & ev.kind.str.contains("SELL")).sum())
                rows[-len(fo) - len(inner) + i]["n_events"] = n
    res = pd.DataFrame(rows)
    # ---- inner acceptance per family ----
    decisions = {}
    base = res[(res.trial == "TP0_SL0") & res.fold.str.startswith("inner")].set_index("fold")
    for fam in ("TP1", "TP2", "TP2vol", "SL1", "SL2vol", "SL2fix"):
        sub = res[(res.family == fam) & res.fold.str.startswith("inner")]
        if sub.empty:
            decisions[fam] = {"status": "DISABLED_OR_ABSENT"}; continue
        recs = []
        for trial, g in sub.groupby("trial"):
            b = base.reindex(g.fold)
            mdd_not_worse = (g.mdd.to_numpy() <= b.mdd.to_numpy() + 1e-12)
            loss = b.twr.to_numpy() - g.twr.to_numpy()
            recs.append({"trial": trial, "folds": len(g),
                         "mdd_ok_share": float(np.mean(mdd_not_worse)),
                         "twr_loss_median": float(np.median(loss)),
                         "events": int(g.n_events.sum()),
                         "folds_with_events": int((g.n_events > 0).sum()),
                         "calmar_median": float(np.median(np.where(g.mdd > 1e-9, g.twr / g.mdd, np.nan))),
                         "twr_median": float(g.twr.median()), "mdd_median": float(g.mdd.median())})
        cand = pd.DataFrame(recs)
        gate = (cand.mdd_ok_share > .5) & (cand.twr_loss_median <= .005) & \
               (cand.events >= 3) & (cand.folds_with_events >= 2)
        cand["pass_gates"] = gate
        # neighborhood robustness: adjacent grid points share a parameter prefix
        robust = {}
        for t in cand.trial:
            prefix = t.rsplit("_", 1)[0]
            neigh = cand[cand.trial.str.startswith(prefix.rsplit("_", 1)[0])]
            robust[t] = float(neigh.pass_gates.mean())
        cand["neighborhood_pass"] = [robust[t] for t in cand.trial]
        ok = cand[gate & (cand.neighborhood_pass >= .5)]
        if ok.empty:
            decisions[fam] = {"status": "UNVALIDATED", "candidates": cand.to_dict("records")}
            continue
        win = ok.sort_values(["calmar_median", "mdd_median", "twr_median"],
                             ascending=[False, True, False]).iloc[0]
        decisions[fam] = {"status": "SELECTED", "winner": win.trial,
                          "inner": win.to_dict(),
                          "candidates": cand.to_dict("records")}
    return res, (pd.concat(events) if events else pd.DataFrame()), decisions, store


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(a.daily)
    rf_map = daily.set_index(pd.to_datetime(daily.date)).risk_free_daily
    all_res, all_ev = [], []
    manifest = {"grid_note": "predeclared in run_asset(); no adaptive expansion", "assets": {}}
    final_decisions = {}
    for asset, spec in ASSETS.items():
        try:
            dates, P = load_series(spec["code"], a.data_dir)
        except FileNotFoundError:
            manifest["assets"][asset] = {"status": "DATA_BLOCKED no series"}; continue
        val = load_attractiveness(a.factors, asset)
        val_aligned = None; val_fresh = None
        if val is not None:
            val_aligned, val_fresh, val_prior = align_valuation(dates, val)
        rf = rf_map.reindex(dates).ffill().fillna(0.).to_numpy()
        inner, outer = make_folds(dates)
        status = "OK" if len(inner) >= 3 and len(outer) == 3 else "EXPLORATORY_ONLY"
        res, ev, decisions, _ = run_asset(asset, spec, dates, P, val_aligned, val_fresh, rf, inner, outer, val_hist=val_prior)
        all_res.append(res); all_ev.append(ev)
        manifest["assets"][asset] = {
            "status": status, "first": str(dates[0].date()), "last": str(dates[-1].date()),
            "valuation": spec["val"] or "NONE(trend-only)",
            "inner_folds": [[str(x.date()), str(y.date())] for x, y in inner],
            "outer_folds": [[str(x.date()), str(y.date())] for x, y in outer]}
        final_decisions[asset] = {k: {kk: vv for kk, vv in v.items() if kk != "candidates"}
                                  for k, v in decisions.items()}
        # outer evaluation of winners vs baseline
        print(asset, status, {k: v.get("winner", v["status"]) for k, v in decisions.items()}, flush=True)
    pd.concat(all_res, ignore_index=True).to_csv(a.out / "timing_trials.csv", index=False)
    ev = pd.concat([e for e in all_ev if len(e)], ignore_index=True) if any(len(e) for e in all_ev) else pd.DataFrame()
    ev.to_csv(a.out / "timing_events.csv", index=False)
    (a.out / "timing_decisions.json").write_text(json.dumps(final_decisions, ensure_ascii=False, indent=2, default=str))
    (a.out / "timing_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
