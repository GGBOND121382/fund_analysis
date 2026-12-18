#!/usr/bin/env python3
"""V4 P3: take-profit / stop-loss re-evaluation with recovery & re-entry study.

Reuses the frozen V3 grid (scripts/timing_v3_research.py) on the V4 sleeve
funds (008844/003078/460008 + 4 new active equity + unchanged csi300/gold/QDII
legs), then adds a predeclared, bounded recovery study centered on the inner
winners:

  H1: faster recovery (r=1) + re-entry (release 5/10/20d) reduces the missed
      rebound (higher TWR) without materially worsening MDD.
  H2: milder reduction fraction f=0.25 lowers the TWR sacrifice at the cost of
      a smaller MDD improvement.
  H3: a=0.5 (halved buys during stop) dominates a=0 for TWR at similar MDD.
  H4 (TP): scheduled re-entry of settled TP proceeds (5/10/20d) beats parking
      cash indefinitely (V3 behavior) in rising phases.

Evaluation: paired deltas vs TP0_SL0 baseline, per fold.
  dR = TWR_trial - TWR_base; dD = MDD_base - MDD_trial (positive = improvement).
Tiers (selected on INNER folds only; outer folds reported once):
  return-enhancing: max median dR with median dD >= -0.5pp;
  balanced(l):      max median dD with median dR >= -l, l in {0,.25,.5,1}pp;
  defensive:        max median dD (TWR sacrifice recorded).
All windows are pseudo-OOS (2024-2026 history has been seen before).
"""
from __future__ import annotations
import argparse, dataclasses, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.timing_v3 import (AssetCfg, TP1Cfg, TP2Cfg, SL1Cfg, SL2Cfg, simulate,
                                perf_stats, TP1_FREQ, align_valuation)
from scripts.timing_v3_research import BUY, load_series, make_folds, fold_stats


def align_risk_free(rf_map, dates):
    """Forward-fill only already-known RF observations; reject uncovered dates."""
    idx = pd.DatetimeIndex(dates)
    aligned = pd.to_numeric(rf_map, errors="coerce").reindex(idx).ffill()
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values <= -1):
        raise ValueError("risk-free history is missing or invalid on the asset calendar")
    return values


def load_attractiveness(fac_path, asset):
    """Return RAW attractiveness observations (date = first trading day the
    value can be used, published_at+1 calendar day) plus the real-observation
    dates. ERP/yields are raw levels; the bond yield+credit composite stays a
    percentile composite by construction (documented PROXY)."""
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


ASSETS = {
    "csi300": {"code": "110020", "kind": "equity", "val": "erp"},
    "nasdaq100": {"code": "539001", "kind": "equity", "val": "us_market_pe_neg"},
    "sp500": {"code": "017641", "kind": "equity", "val": "us_market_pe_neg"},
    "sp500ew": {"code": "096001", "kind": "equity", "val": "us_market_pe_neg"},
    "gold": {"code": "000218", "kind": "gold", "val": None},
    "policy_bond": {"code": "008844", "kind": "bond", "val": "yield"},
    "short_bond": {"code": "003078", "kind": "bond", "val": "yield_credit"},
    "pure_bond": {"code": "460008", "kind": "bond", "val": "yield"},
    "active_eq_002849": {"code": "002849", "kind": "equity", "val": "erp"},
    "active_eq_002597": {"code": "002597", "kind": "equity", "val": "erp"},
    "active_eq_003026": {"code": "003026", "kind": "equity", "val": "erp"},
    "active_eq_004496": {"code": "004496", "kind": "equity", "val": "erp"},
}
VAL_SLEEVE = {"csi300": "csi", "nasdaq100": "nasdaq", "sp500": "sp500", "sp500ew": "spew",
              "policy_bond": "policy", "short_bond": "short", "pure_bond": "pure",
              "active_eq_002849": "csi", "active_eq_002597": "csi",
              "active_eq_003026": "csi", "active_eq_004496": "csi"}


def build_base_trials(asset, spec, has_val):
    """Mirror of the frozen V3 grid with a name->cfg registry."""
    eq = spec["kind"] in ("equity", "gold")
    trials = [("TP0_SL0", AssetCfg(code=asset, buy_daily=BUY))]
    if has_val:
        tp1_kw = TP1_FREQ[spec["val"]]
        for q, f in product((.05, .10, .20), (.10, .25, .50)):
            trials.append((f"TP1_q{q}_f{f}", AssetCfg(code=asset, buy_daily=BUY,
                                                      tp1=TP1Cfg(q=q, f=f, **tp1_kw))))
    g0s, ds, dmin = ((.10, .20, .30), (.05, .10, .15), .03) if eq else ((.01, .025, .05), (.005, .01, .02), .002)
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
    return dict(trials)


def recovery_variants(name, cfg):
    """Predeclared bounded variants around an inner winner (V4 task 6.3)."""
    out = {}
    sl = cfg.sl1 or cfg.sl2
    if sl is not None:
        for r, rel, aa, f in product((1, 3, 5), (5, 10, 20), (.5, 1.), (sl.f, .25)):
            kw = dict(dataclasses.asdict(sl), r=r, a=aa, f=f)
            new_sl = (SL1Cfg(**kw) if cfg.sl1 else SL2Cfg(**kw))
            v = dataclasses.replace(cfg, sl1=new_sl if cfg.sl1 else None,
                                    sl2=new_sl if cfg.sl2 else None,
                                    reinvest=True, release_days=rel)
            out[f"{name}__r{r}_rel{rel}_a{aa}_f{f}"] = v
    tp = cfg.tp1 or cfg.tp2
    if tp is not None:
        for re_days, f in product((5, 10, 20), (tp.f, .25)):
            new_tp = dataclasses.replace(tp, f=f)
            v = dataclasses.replace(cfg, tp1=new_tp if cfg.tp1 else None,
                                    tp2=new_tp if cfg.tp2 else None,
                                    tp_reentry_days=re_days)
            out[f"{name}__tpRe{re_days}_f{f}"] = v
    return out


def run_trials(asset, trials, dates, P, val, val_fresh, rf, inner, outer, val_hist=None):
    rows, events = [], []
    stores = {}
    for name, cfg in trials.items():
        r = simulate(dates, P, cfg, val=val, val_fresh=val_fresh, rf_daily=rf, val_hist=val_hist)
        st = perf_stats(dates, r["wealth"], BUY)
        fi, fo = fold_stats(dates, st["units"], inner), fold_stats(dates, st["units"], outer)
        stores[name] = st
        fam = name.split("_")[0]
        for i, fs in enumerate(fi):
            rows.append({"asset": asset, "trial": name, "family": fam, "fold": f"inner{i+1}", **fs})
        for i, fs in enumerate(fo):
            rows.append({"asset": asset, "trial": name, "family": fam, "fold": f"outer{i+1}", **fs})
        ev = pd.DataFrame(r["events"], columns=["i", "kind", "amount", "gain"])
        if len(ev):
            ev["date"] = pd.DatetimeIndex(dates)[ev.i]
            ev["asset"] = asset; ev["trial"] = name
            ev["fold"] = "warmup_or_gap"
            for part, folds in (("inner", inner), ("outer", outer)):
                for k, (s, e) in enumerate(folds, 1):
                    ev.loc[(ev.date > s) & (ev.date <= e), "fold"] = f"{part}{k}"
            events.append(ev)
    return pd.DataFrame(rows), (pd.concat(events) if events else pd.DataFrame()), stores


def tiers(res, events):
    """Three-tier parameter summary per asset/family from paired deltas."""
    out = []
    for asset, ga in res.groupby("asset"):
        base = ga[ga.trial == "TP0_SL0"].set_index("fold")
        for fam, gf in ga[ga.trial != "TP0_SL0"].groupby("family"):
            recs = []
            for trial, g in gf.groupby("trial"):
                b = base.reindex(g.fold)
                dR = g.twr.to_numpy() - b.twr.to_numpy()
                dD = b.mdd.to_numpy() - g.mdd.to_numpy()
                ev = events[(events.asset == asset) & (events.trial == trial) & events.fold.str.startswith("inner")] if len(events) else pd.DataFrame()
                sells = ev[ev.kind.str.contains("SELL")] if len(ev) else pd.DataFrame()
                recs.append({"asset": asset, "family": fam, "trial": trial,
                             "valid_folds": int((np.isfinite(dR) & np.isfinite(dD)).sum()),
                             "dR_median": float(np.nanmedian(dR)), "dD_median": float(np.nanmedian(dD)),
                             "dR_worst": float(np.nanmin(dR)), "dD_worst": float(np.nanmin(dD)),
                             "events": int(len(sells)),
                             "folds_with_events": int(sells.fold.nunique()) if len(sells) and "fold" in sells else 0})
            cand = pd.DataFrame(recs)
            if cand.empty:
                continue
            inner = cand  # caller passes inner-only frame
            valid = inner[(inner.events >= 3) & (inner.folds_with_events >= 2) &
                          (inner.valid_folds >= 3) & np.isfinite(inner.dR_median) & np.isfinite(inner.dD_median)]
            def pick(mask, key, asc=False):
                sub = valid.loc[mask.reindex(valid.index, fill_value=False)]
                if not len(sub):
                    return None
                w = sub.sort_values(key, ascending=asc).iloc[0]
                return {"trial": w.trial, "dR_median": w.dR_median, "dD_median": w.dD_median,
                        "dR_worst": w.dR_worst, "dD_worst": w.dD_worst, "events": int(w.events),
                        "event_coverage_ok": True, "evidence_status": "INNER_SCREEN_ONLY",
                        "inner_folds_with_events": int(w.folds_with_events)}
            enh = pick(inner.dD_median >= -.005, "dR_median")
            bal = {f"bal_{int(round(l*10000))}bp": pick(inner.dR_median >= -l, "dD_median")
                   for l in (0., .0025, .005, .01)}
            dfn = pick(pd.Series(True, index=inner.index), "dD_median")
            out.append({"asset": asset, "family": fam,
                        "return_enhancing": json.dumps(enh, ensure_ascii=False),
                        **{k: json.dumps(v, ensure_ascii=False) for k, v in bal.items()},
                        "defensive": json.dumps(dfn, ensure_ascii=False)})
    return pd.DataFrame(out)


def parse_asset_filter(raw):
    """Return an explicit ordered asset list; 'all' preserves the full registry."""
    if raw is None or raw.strip().lower() in ("all", "*"):
        return list(ASSETS)
    selected = list(dict.fromkeys(x.strip() for x in raw.split(",") if x.strip()))
    if not selected:
        raise ValueError("empty --assets selection")
    unknown = [x for x in selected if x not in ASSETS]
    if unknown:
        raise ValueError(f"unknown assets: {unknown}; available: {list(ASSETS)}")
    return selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="all",
                   help="comma-separated asset keys; default all (e.g. csi300)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(a.daily)
    rf_map = pd.to_numeric(
        daily.drop_duplicates("date").set_index(pd.to_datetime(daily.drop_duplicates("date").date)).risk_free_daily,
        errors="coerce")
    manifest = {"hypotheses": {"H1": "faster recovery r=1 + re-entry reduces missed rebound",
                               "H2": "milder f=0.25 lowers TWR sacrifice, smaller MDD gain",
                               "H3": "a=0.5 dominates a=0 for TWR at similar MDD",
                               "H4": "scheduled TP re-entry beats parking cash"},
                "grid": "V3 frozen grid + winner-centered recovery variants (bounded)",
                "note": "pseudo-OOS; selection on inner folds, outer reported once",
                "selected_assets": parse_asset_filter(a.assets),
                 "assets": {}}
    all_res, all_ev = [], []
    for asset in manifest["selected_assets"]:
        spec = ASSETS[asset]
        try:
            dates, P = load_series(spec["code"], a.data_dir)
        except FileNotFoundError:
            manifest["assets"][asset] = {"status": "DATA_BLOCKED no series"}; continue
        trimmed = None
        rf_valid = rf_map[pd.to_numeric(rf_map, errors="coerce").notna()
                          & (pd.to_numeric(rf_map, errors="coerce") > -1)]
        if len(rf_valid) and dates[0] < rf_valid.index[0]:
            keep = dates >= rf_valid.index[0]
            trimmed = str(dates[0].date())
            dates, P = dates[keep], P[keep]
        val = load_attractiveness(a.factors, asset) if spec["val"] else None
        val_aligned = None; val_fresh = None
        if val is not None:
            val_aligned, val_fresh, val_prior = align_valuation(dates, val)
        try:
            rf = align_risk_free(rf_map, dates)
        except ValueError:
            manifest["assets"][asset] = {"status": "DATA_BLOCKED missing or invalid risk-free history",
                                         "code": spec["code"]}
            continue
        inner, outer = make_folds(dates)
        status = "OK" if len(inner) >= 3 and len(outer) == 3 else "EXPLORATORY_ONLY"
        base_trials = build_base_trials(asset, spec, val_aligned is not None)
        res0, ev0, _ = run_trials(asset, base_trials, dates, P, val_aligned, val_fresh, rf, inner, outer, val_hist=val_prior)
        # inner winners per family (V3 gates, classification only in v4)
        winners = {}
        b_in = res0[(res0.trial == "TP0_SL0") & res0.fold.str.startswith("inner")].set_index("fold")
        for fam in ("TP1", "TP2", "TP2vol", "SL1", "SL2vol", "SL2fix"):
            sub = res0[(res0.family == fam) & res0.fold.str.startswith("inner")]
            if sub.empty: continue
            recs = []
            for trial, g in sub.groupby("trial"):
                b = b_in.reindex(g.fold)
                loss = (b.twr.to_numpy() - g.twr.to_numpy())
                mdd_ok = (g.mdd.to_numpy() <= b.mdd.to_numpy() + 1e-12)
                nev = ev0[(ev0.trial == trial) & ev0.kind.str.contains("SELL") & ev0.fold.str.startswith("inner")] if len(ev0) else pd.DataFrame(columns=["fold"])
                recs.append({"trial": trial, "mdd_ok_share": float(np.mean(mdd_ok)),
                             "twr_loss_median": float(np.median(loss)),
                             "events": int(len(nev)), "folds_with_events": int(nev.fold.nunique()),
                             "calmar_median": float(np.median(np.where(g.mdd > 1e-9, g.twr / g.mdd, np.nan)))})
            cand = pd.DataFrame(recs)
            ok = cand[(cand.mdd_ok_share > .5) & (cand.twr_loss_median <= .005) & (cand.events >= 3) & (cand.folds_with_events >= 2) & (len(inner) >= 3)]
            if not ok.empty:
                winners[fam] = ok.sort_values("calmar_median", ascending=False).iloc[0].trial
        trials = dict(base_trials)
        for fam, wname in winners.items():
            trials.update(recovery_variants(wname, base_trials[wname]))
        res, ev, _ = run_trials(asset, {k: v for k, v in trials.items() if "__" in k},
                                dates, P, val_aligned, val_fresh, rf, inner, outer, val_hist=val_prior)
        res_all = pd.concat([res0, res], ignore_index=True)
        ev_all = pd.concat([ev0, ev], ignore_index=True) if len(ev0) or len(ev) else pd.DataFrame()
        all_res.append(res_all); all_ev.append(ev_all)
        manifest["assets"][asset] = {"status": status, "code": spec["code"],
                                     "first": str(dates[0].date()), "last": str(dates[-1].date()),
                                     "trimmed_from": trimmed,
                                     "winners": winners}
        print(asset, status, "winners:", winners, flush=True)
    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(a.out / "timing_trials.csv", index=False)
    ev = pd.concat([e for e in all_ev if len(e)], ignore_index=True) if any(len(e) for e in all_ev) else pd.DataFrame()
    if len(ev):
        # annotate events with fold for tier event counting
        ev.to_csv(a.out / "timing_events.csv", index=False)
    inner = res[res.fold.str.startswith("inner")]
    summ = tiers(inner, ev)
    summ.to_csv(a.out / "timing_parameter_summary.csv", index=False)
    (a.out / "trial_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
