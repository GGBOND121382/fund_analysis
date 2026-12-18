#!/usr/bin/env python3
"""V9.1 CSI300 (110020) take-profit / stop-loss rerun with repaired history.

Fixes over the V9 run (reports/selection_research_v9/timing_csi300):

1. Price series: raw unit NAV 2009-08-26..2026-11-11 (data/nav) spliced with
   the identical adjusted total-return tail ..2026-12-11 (overlap returns are
   identical to 4e-16; no dividends/splits on record for 110020).
2. Risk-free: extended backwards to 2011-01 with the REAL chinabond CGB 1Y
   curve (akshare bond_china_yield, 2002 daily obs 2011-2018) spliced with the
   existing chinamoney series 2019+. SL momentum hurdle no longer forces the
   2019 trim. TP families never needed RF and are not trimmed.
3. ERP: raw observations from 2011-06-28; percentile window uses real
   observations only; windowed replays receive pre-start observations as
   warm-up (val_hist), so full and segmented replays share the identical
   percentile basis (test enforced).
4. Folds: 3 inner + 3 outer non-overlapping 12m windows with >=36 months
   training before the first inner fold (actual: ~9.5y).

Acceptance (per task brief section 4, no 5%/4% gates anywhere):
- paired per-fold deltas vs TP0_SL0 (strategy - base for returns, base -
  strategy for drawdown);
- >=3 independent sells covering >=2 inner folds (warm-up excluded);
- MDD not increased in strict majority (>=2 of 3) inner folds;
- >=half of one-step same-family neighbours pass the same event+risk gates;
- "joint improvement": median dR, dD, dSortino, dCalmar all >=0 with at
  least one strictly >0;
- defensive tiers at allowed TWR sacrifice 0/0.25/0.50/1.00pp;
- return-up-risk-worse listed separately, never called a win;
- winners frozen with sha256, evaluated once on outer folds + double-fee
  sensitivity; failure is reported, never re-picked.

Stage 2 (only for families with a stage-1 winner): re-entry none/5/10/20d;
SL recovery r in {1,3,5} and STOP buy-scale a in {0,.5,1}.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.timing_v3 import (AssetCfg, TP1Cfg, TP2Cfg, SL1Cfg, SL2Cfg,
                               simulate, align_valuation, TP1_FREQ)

BUY = 100.
FEE_BUY = .0005
FEE_REDEEM = .0005
SETTLE = 3


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------- data ----------------

def load_spliced(nav_path, tr_path):
    """Raw unit NAV spliced with the identical total-return tail."""
    n = pd.read_csv(nav_path, parse_dates=["date"])
    t = pd.read_csv(tr_path, parse_dates=["date"])
    ns = pd.Series(pd.to_numeric(n.nav, errors="coerce").to_numpy(float),
                   index=pd.DatetimeIndex(n.date)).dropna()
    ts = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                   index=pd.DatetimeIndex(t.date)).dropna()
    ov = ns.index.intersection(ts.index)
    if len(ov) > 10:
        rn = ns.loc[ov].pct_change().dropna()
        rt = ts.loc[ov].pct_change().dropna()
        err = float((rn - rt).abs().max())
        if err > 1e-9:
            raise ValueError(f"nav/total_return splice mismatch: {err}")
    tail = ts[ts.index > ns.index[-1]]
    if len(tail):
        factor = ns.iloc[-1] / ts.loc[:ns.index[-1]].iloc[-1]
        tail = tail * factor
    full = pd.concat([ns, tail])
    full = full[(full > 0) & np.isfinite(full)].groupby(level=0).last().sort_index()
    return full.index, full.to_numpy(), {"nav_end": str(ns.index[-1].date()),
                                         "splice_tail_obs": int(len(tail)),
                                         "tr_end": str(ts.index[-1].date())}


def load_rf_extended(daily_path, ext_path):
    """chinabond CGB 1Y (2011-2018, akshare) + chinamoney (2019+)."""
    ext = pd.read_csv(ext_path, parse_dates=["date"])
    ext = ext.dropna(subset=["y1"]).sort_values("date")
    rf_ext = pd.Series((ext.y1 / 252).to_numpy(float), index=pd.DatetimeIndex(ext.date))
    daily = pd.read_csv(daily_path, parse_dates=["date"])
    rf_new = pd.Series(pd.to_numeric(daily.risk_free_daily, errors="coerce").to_numpy(float),
                       index=pd.DatetimeIndex(daily.date)).dropna()
    rf = pd.concat([rf_ext, rf_new])
    rf = rf.groupby(level=0).last().sort_index()
    return rf


def load_erp(fac_path):
    f = pd.read_csv(fac_path)
    g = f[(f.sleeve == "csi") & (f.factor == "erp")].copy()
    out = pd.DataFrame({
        "date": pd.to_datetime(g.published_at).dt.tz_localize(None).dt.normalize()
                + pd.Timedelta(days=1),
        "v": pd.to_numeric(g.value, errors="coerce")}).dropna().sort_values("date")
    return out


# ---------------- trials ----------------

def build_grid(tp1_kw):
    """Frozen 127-config base grid with explicit param dicts."""
    trials = {}
    trials["TP0_SL0"] = (AssetCfg(code="csi300", buy_daily=BUY), {"family": "TP0"})
    for q, f in product((.05, .10, .20), (.10, .25, .50)):
        trials[f"TP1_q{q}_f{f}"] = (
            AssetCfg(code="csi300", buy_daily=BUY, tp1=TP1Cfg(q=q, f=f, **tp1_kw)),
            {"family": "TP1", "q": q, "f": f})
    for g0, d, f in product((.10, .20, .30), (.05, .10, .15), (.10, .25, .50)):
        trials[f"TP2_g{g0}_d{d}_f{f}"] = (
            AssetCfg(code="csi300", buy_daily=BUY, tp2=TP2Cfg(g0=g0, d=d, f=f)),
            {"family": "TP2", "g0": g0, "d": d, "f": f})
    for k, f in product((1, 2, 3), (.10, .25, .50)):
        trials[f"TP2vol_k{k}_f{f}"] = (
            AssetCfg(code="csi300", buy_daily=BUY,
                     tp2=TP2Cfg(g0=.20, d=.10, f=f, k=k, d_min=.03)),
            {"family": "TP2vol", "k": k, "f": f})
    for H, c, f in product((63, 126, 252), (1, 3, 5), (.10, .25, .50)):
        trials[f"SL1_H{H}_c{c}_f{f}"] = (
            AssetCfg(code="csi300", buy_daily=BUY, sl1=SL1Cfg(H=H, c=c, f=f)),
            {"family": "SL1", "H": H, "c": c, "f": f})
    for k, c, f in product((1, 2, 3), (1, 3, 5), (.10, .25, .50)):
        trials[f"SL2vol_k{k}_c{c}_f{f}"] = (
            AssetCfg(code="csi300", buy_daily=BUY,
                     sl2=SL2Cfg(k=k, c=c, f=f, d_floor=.05)),
            {"family": "SL2vol", "k": k, "c": c, "f": f})
    for d, c, f in product((.05, .10, .15), (1, 3, 5), (.10, .25, .50)):
        trials[f"SL2fix_d{d}_c{c}_f{f}"] = (
            AssetCfg(code="csi300", buy_daily=BUY,
                     sl2=SL2Cfg(k=None, d_fixed=d, c=c, f=f, d_floor=.05)),
            {"family": "SL2fix", "d": d, "c": c, "f": f})
    return trials


def neighbors(params, grid_vals):
    """One-step same-family neighbours (exclude self)."""
    fam = params["family"]
    keys = [k for k in params if k != "family"]
    out = []
    for k in keys:
        vals = grid_vals[fam][k]
        if params[k] not in vals:
            continue
        idx = vals.index(params[k])
        for di in (-1, 1):
            j = idx + di
            if 0 <= j < len(vals):
                nb = dict(params)
                nb[k] = vals[j]
                out.append(tuple(sorted(nb.items())))
    return set(out)


GRID_VALS = {"TP1": {"q": [.05, .10, .20], "f": [.10, .25, .50]},
             "TP2": {"g0": [.10, .20, .30], "d": [.05, .10, .15], "f": [.10, .25, .50]},
             "TP2vol": {"k": [1, 2, 3], "f": [.10, .25, .50]},
             "SL1": {"H": [63, 126, 252], "c": [1, 3, 5], "f": [.10, .25, .50]},
             "SL2vol": {"k": [1, 2, 3], "c": [1, 3, 5], "f": [.10, .25, .50]},
             "SL2fix": {"d": [.05, .10, .15], "c": [1, 3, 5], "f": [.10, .25, .50]}}


# ---------------- folds & metrics ----------------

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
    for _ in range(3):
        s = e - pd.DateOffset(years=1)
        inner.append((s, e)); e = s
    inner = inner[::-1]
    train_months = (inner[0][0] - dates[0]).days / 30.44
    return inner, outer, train_months


def fold_metrics(dates, units, folds):
    d = pd.DatetimeIndex(dates)
    u = pd.Series(units, index=d)
    out = []
    for s, e in folds:
        w = u.loc[(u.index > s) & (u.index <= e)]
        if len(w) < 100:
            out.append({"twr": np.nan, "mdd": np.nan, "sortino": np.nan, "calmar": np.nan})
            continue
        r = w.pct_change().dropna()
        yrs = (w.index[-1] - w.index[0]).days / 365.2425
        twr = float((w.iloc[-1] / w.iloc[0]) ** (1 / yrs) - 1) if yrs > 0 else np.nan
        dd = 1 - w / w.cummax()
        mdd = float(dd.max())
        dn = r[r < 0]
        sortino = (float(r.mean() / dn.std(ddof=1) * np.sqrt(252))
                   if len(dn) > 5 and dn.std(ddof=1) > 0 else np.nan)
        calmar = twr / mdd if mdd > 1e-12 else np.nan
        out.append({"twr": twr, "mdd": mdd, "sortino": sortino, "calmar": calmar})
    return out


def unit_series(dates, wealth):
    w = np.asarray(wealth, float)
    unit = 1.; prev = 0.; out = []
    for i in range(len(w)):
        unit *= w[i] / (prev + BUY) if prev + BUY > 0 else 1.
        prev = w[i]; out.append(unit)
    return np.asarray(out)


# ---------------- main ----------------

def run_all(dates, P, cfg, val, fresh, prior, rf, fee_mult=1.):
    c = AssetCfg(**{**cfg.__dict__, "fee_buy": FEE_BUY * fee_mult,
                    "fee_redeem": FEE_REDEEM * fee_mult})
    return simulate(dates, P, c, val=val, val_fresh=fresh, rf_daily=rf, val_hist=prior)


def fold_assign(ev_dates, folds_all):
    out = []
    for dt in ev_dates:
        lab = "warmup_or_gap"
        for name, folds in (("inner", folds_all[0]), ("outer", folds_all[1])):
            for k, (s, e) in enumerate(folds, 1):
                if s < dt <= e:
                    lab = f"{name}{k}"
        out.append(lab)
    return out


def eval_config(name, res, dates, inner, outer):
    u = unit_series(dates, res["wealth"])
    fi = fold_metrics(dates, u, inner)
    fo = fold_metrics(dates, u, outer)
    ev = pd.DataFrame(res["events"], columns=["i", "kind", "amount", "gain"])
    sells_i, sells_o = 0, 0
    folds_i = set()
    if len(ev):
        ev["date"] = pd.DatetimeIndex(dates)[ev.i]
        ev["fold"] = fold_assign(ev.date, (inner, outer))
        s = ev[ev.kind.str.contains("SELL")]
        si = s[s.fold.str.startswith("inner")]
        so = s[s.fold.str.startswith("outer")]
        sells_i, sells_o = len(si), len(so)
        folds_i = set(si.fold)
    rows = []
    for lab, fm in zip([f"inner{k+1}" for k in range(len(inner))], fi):
        rows.append({"trial": name, "fold": lab, **fm})
    for lab, fm in zip([f"outer{k+1}" for k in range(len(outer))], fo):
        rows.append({"trial": name, "fold": lab, **fm})
    return rows, {"sells_inner": sells_i, "folds_inner": len(folds_i),
                  "sells_outer": sells_o}, ev


def paired_gate(cand_rows, base_rows, events_info, min_sells=3):
    """Per-fold paired deltas + acceptance flags for inner folds."""
    b = {r["fold"]: r for r in base_rows}
    out = {}
    for r in cand_rows:
        f = r["fold"]
        if f not in b:
            continue
        bb = b[f]
        out[f] = {"dR": r["twr"] - bb["twr"], "dD": bb["mdd"] - r["mdd"],
                  "dS": r["sortino"] - bb["sortino"], "dC": r["calmar"] - bb["calmar"]}
    return out


def med(x):
    x = [v for v in x if np.isfinite(v)]
    return float(np.median(x)) if x else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nav", type=Path, default=ROOT / "data/nav/110020.csv")
    p.add_argument("--tr", type=Path, default=ROOT / "data/all_funds/total_return/110020.csv")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--rf-ext", type=Path, default=ROOT / "data/factors/rf_chinabond_1y_2011_2018.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    dates, P, splice_info = load_spliced(a.nav, a.tr)
    erp = load_erp(a.factors)
    rf_map = load_rf_extended(a.daily, a.rf_ext)
    # start at the first day BOTH the extended risk-free curve and the ERP
    # history are available (documented trim; no fill of missing data)
    start = max(rf_map.index[0], erp.date.min())
    keep = dates >= start
    trimmed_from = str(dates[0].date())
    dates, P = dates[keep], P[keep]
    rf = pd.to_numeric(rf_map.reindex(dates).ffill(), errors="coerce")
    if not (np.isfinite(rf.to_numpy(float)).all() and (rf > -1).all()):
        raise ValueError("risk-free coverage incomplete after extension")
    rf = rf.to_numpy(float)
    val, fresh, prior = align_valuation(dates, erp)
    inner, outer, train_months = make_folds(dates)
    tp1_kw = TP1_FREQ["erp"]
    trials = build_grid(tp1_kw)
    params_by_name = {k: v[1] for k, v in trials.items()}

    manifest = {"code": "110020", "start": str(dates[0].date()), "trimmed_from": trimmed_from,
                "end": str(dates[-1].date()), "splice": splice_info,
                "rf_source": "chinabond CGB 1Y (akshare, 2011-2018) + chinamoney (2019+)",
                "erp_obs": int(len(erp)), "erp_first": str(erp.date.min().date()),
                "inner": [[str(s.date()), str(e.date())] for s, e in inner],
                "outer": [[str(s.date()), str(e.date())] for s, e in outer],
                "train_months": round(train_months, 1),
                "grid_sha": sha_obj(params_by_name),
                "status": "SEEN_HISTORY/pseudo-OOS",
                "n_configs": len(trials), "fee": {"buy": FEE_BUY, "redeem": FEE_REDEEM}}

    all_rows, ev_info, events_all, stores = [], {}, [], {}
    for name, (cfg, _) in trials.items():
        res = run_all(dates, P, cfg, val, fresh, prior, rf)
        rows, info, ev = eval_config(name, res, dates, inner, outer)
        all_rows += rows
        ev_info[name] = info
        stores[name] = res
        if len(ev):
            ev2 = ev.copy(); ev2["trial"] = name
            events_all.append(ev2)
        print("done", name, flush=True)
    res = pd.DataFrame(all_rows)
    ev_df = pd.concat(events_all, ignore_index=True) if events_all else pd.DataFrame()

    # ---------- acceptance ----------
    base_rows = res[res.trial == "TP0_SL0"].to_dict("records")
    acc = []
    for name, (cfg, prm) in trials.items():
        if name == "TP0_SL0":
            continue
        crows = res[res.trial == name].to_dict("records")
        deltas = paired_gate(crows, base_rows, ev_info[name])
        inner_d = [d for f, d in deltas.items() if f.startswith("inner")]
        outer_d = [d for f, d in deltas.items() if f.startswith("outer")]
        n_fold_ok = sum(1 for d in inner_d if d["dD"] >= -1e-12)
        ev_ok = ev_info[name]["sells_inner"] >= 3 and ev_info[name]["folds_inner"] >= 2
        risk_ok = n_fold_ok >= 2
        rec = {"trial": name, "family": prm["family"],
               "sells_inner": ev_info[name]["sells_inner"],
               "folds_inner": ev_info[name]["folds_inner"],
               "sells_outer": ev_info[name]["sells_outer"],
               "inner_mdd_not_worse": n_fold_ok,
               "dR_med": med([d["dR"] for d in inner_d]),
               "dD_med": med([d["dD"] for d in inner_d]),
               "dS_med": med([d["dS"] for d in inner_d]),
               "dC_med": med([d["dC"] for d in inner_d]),
               "dR_outer_med": med([d["dR"] for d in outer_d]),
               "dD_outer_med": med([d["dD"] for d in outer_d]),
               "dS_outer_med": med([d["dS"] for d in outer_d]),
               "dC_outer_med": med([d["dC"] for d in outer_d]),
               "event_gate": bool(ev_ok), "risk_gate": bool(risk_ok)}
        rec["passes_basic"] = bool(ev_ok and risk_ok)
        m = [rec["dR_med"], rec["dD_med"], rec["dS_med"], rec["dC_med"]]
        rec["joint_improve"] = bool(rec["passes_basic"] and all(np.isfinite(x) and x >= -1e-12 for x in m)
                                    and any(x > 1e-9 for x in m))
        acc.append(rec)
    acc = pd.DataFrame(acc)

    # neighbourhood stability (same family, one-step neighbours)
    pass_map = acc.set_index("trial")["passes_basic"].to_dict()
    name_of = {tuple(sorted(prm.items())): n for n, prm in params_by_name.items()}
    nb_rate = {}
    for name, prm in params_by_name.items():
        if prm["family"] == "TP0":
            continue
        nbs = neighbors(prm, GRID_VALS)
        rated = [name_of[nb] for nb in nbs if nb in name_of]
        nb_rate[name] = (float(np.mean([pass_map[x] for x in rated])) if rated else np.nan)
    acc["neighbour_pass_rate"] = acc.trial.map(nb_rate)
    acc["neighbour_ok"] = acc.neighbour_pass_rate >= .5

    # defensive tiers (allowed TWR sacrifice -> best dD)
    tiers = []
    for loss in (0., .0025, .005, .01):
        for fam, g in acc.groupby("family"):
            ok = g[g.passes_basic & g.neighbour_ok & (g.dR_med >= -loss)]
            if len(ok):
                w = ok.sort_values(["dD_med", "dR_med"], ascending=[False, False]).iloc[0]
                tiers.append({"family": fam, "max_loss": loss, "trial": w.trial,
                              "dR_med": w.dR_med, "dD_med": w.dD_med})
    # risk-worse list (return up but risk worse)
    risk_worse = acc[acc.passes_basic & (acc.dD_med < -1e-12)][
        ["trial", "family", "dR_med", "dD_med", "dS_med", "dC_med"]]

    # winners: joint-improve + neighbourhood, rank by dC_med desc, dS_med desc
    winners = {}
    for fam, g in acc.groupby("family"):
        cand = g[g.joint_improve & g.neighbour_ok]
        if len(cand):
            w = cand.sort_values(["dC_med", "dS_med", "dD_med"],
                                 ascending=[False, False, False]).iloc[0]
            winners[fam] = w.trial
    acc.to_csv(a.out / "acceptance.csv", index=False)
    pd.DataFrame(tiers).to_csv(a.out / "defensive_tiers.csv", index=False)
    risk_worse.to_csv(a.out / "risk_worse.csv", index=False)
    res.to_csv(a.out / "timing_trials.csv", index=False)
    if len(ev_df):
        ev_df.to_csv(a.out / "timing_events.csv", index=False)

    # freeze + outer evaluation + double fee
    frozen = {"winners": {}, "grid_sha": manifest["grid_sha"]}
    outer_rows = []
    for fam, name in winners.items():
        cfg = trials[name][0]
        prm = params_by_name[name]
        h = sha_obj({"cfg": str(cfg), "params": prm})
        for fee_mult, tag in ((1., "std"), (2., "double_fee")):
            r1 = run_all(dates, P, cfg, val, fresh, prior, rf, fee_mult)
            rows, info, _ = eval_config(name, r1, dates, inner, outer)
            b_rows = res[res.trial == "TP0_SL0"].to_dict("records")
            deltas = paired_gate(rows, b_rows, info)
            od = [d for f, d in deltas.items() if f.startswith("outer")]
            n_ok = sum(1 for d in od if d["dD"] >= -1e-12)
            m = [med([d["dR"] for d in od]), med([d["dD"] for d in od]),
                 med([d["dS"] for d in od]), med([d["dC"] for d in od])]
            outer_rows.append({"family": fam, "trial": name, "fee_scenario": tag,
                               "sells_outer": info["sells_outer"],
                               "outer_mdd_not_worse": n_ok,
                               "dR_med": m[0], "dD_med": m[1], "dS_med": m[2], "dC_med": m[3],
                               "outer_joint_improve": bool(n_ok >= 2 and all(np.isfinite(x) and x >= -1e-12 for x in m)
                                                           and any(x > 1e-9 for x in m))})
        frozen["winners"][fam] = {"trial": name, "params": prm, "sha": h}
    pd.DataFrame(outer_rows).to_csv(a.out / "outer_evaluation.csv", index=False)
    (a.out / "frozen_params.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2))

    # ---------- stage 2: recovery / re-entry variants (families with a
    # stage-1 winner only; top-2 inner configs per family) ----------
    stage2_rows, stage2_acc = [], []
    stage2_winners = {}
    for fam, win in winners.items():
        cand = acc[(acc.family == fam) & acc.joint_improve & acc.neighbour_ok]
        top2 = cand.sort_values(["dC_med", "dS_med"], ascending=False).head(2).trial.tolist()
        variants = {}
        for name in top2:
            cfg = trials[name][0]
            prm = params_by_name[name]
            if fam.startswith("SL"):
                sl = cfg.sl1 or cfg.sl2
                for r_, a_, rel in product((1, 3, 5), (0., .5, 1.), (0, 5, 10, 20)):
                    kw = dict(__import__("dataclasses").asdict(sl), r=r_, a=a_)
                    new_sl = SL1Cfg(**kw) if cfg.sl1 else SL2Cfg(**kw)
                    v = AssetCfg(code="csi300", buy_daily=BUY,
                                 sl1=new_sl if cfg.sl1 else None,
                                 sl2=new_sl if cfg.sl2 else None,
                                 reinvest=rel > 0, release_days=rel if rel else 10)
                    variants[f"{name}__r{r_}_a{a_}_rel{rel}"] = v
            else:
                tp = cfg.tp1 or cfg.tp2
                for re_days in (None, 5, 10, 20):
                    v = AssetCfg(code="csi300", buy_daily=BUY,
                                 tp1=cfg.tp1, tp2=cfg.tp2,
                                 tp_reentry_days=re_days)
                    variants[f"{name}__tpRe{re_days}"] = v
        for vname, vcfg in variants.items():
            r2 = run_all(dates, P, vcfg, val, fresh, prior, rf)
            rows, info, _ = eval_config(vname, r2, dates, inner, outer)
            stage2_rows += rows
            deltas = paired_gate(rows, base_rows, info)
            inner_d = [d for f_, d in deltas.items() if f_.startswith("inner")]
            n_ok = sum(1 for d in inner_d if d["dD"] >= -1e-12)
            ev_ok = info["sells_inner"] >= 3 and info["folds_inner"] >= 2
            m = [med([d["dR"] for d in inner_d]), med([d["dD"] for d in inner_d]),
                 med([d["dS"] for d in inner_d]), med([d["dC"] for d in inner_d])]
            joint = bool(ev_ok and n_ok >= 2
                         and all(np.isfinite(x) and x >= -1e-12 for x in m)
                         and any(x > 1e-9 for x in m))
            stage2_acc.append({"family": fam, "variant": vname,
                               "sells_inner": info["sells_inner"],
                               "folds_inner": info["folds_inner"],
                               "inner_mdd_not_worse": n_ok,
                               "dR_med": m[0], "dD_med": m[1], "dS_med": m[2], "dC_med": m[3],
                               "joint_improve": joint})
        s2 = pd.DataFrame([x for x in stage2_acc if x["family"] == fam])
        good = s2[s2.joint_improve]
        if len(good):
            w = good.sort_values(["dC_med", "dS_med"], ascending=False).iloc[0]
            stage2_winners[fam] = w.variant
            vcfg = variants[w.variant]
            h = sha_obj({"cfg": str(vcfg), "stage": 2})
            for fee_mult, tag in ((1., "std"), (2., "double_fee")):
                r3 = run_all(dates, P, vcfg, val, fresh, prior, rf, fee_mult)
                rows, info, _ = eval_config(w.variant, r3, dates, inner, outer)
                deltas = paired_gate(rows, base_rows, info)
                od = [d for f_, d in deltas.items() if f_.startswith("outer")]
                n_ok = sum(1 for d in od if d["dD"] >= -1e-12)
                m = [med([d["dR"] for d in od]), med([d["dD"] for d in od]),
                     med([d["dS"] for d in od]), med([d["dC"] for d in od])]
                outer_rows.append({"family": fam, "trial": w.variant, "fee_scenario": tag,
                                   "sells_outer": info["sells_outer"],
                                   "outer_mdd_not_worse": n_ok,
                                   "dR_med": m[0], "dD_med": m[1], "dS_med": m[2], "dC_med": m[3],
                                   "outer_joint_improve": bool(n_ok >= 2 and all(np.isfinite(x) and x >= -1e-12 for x in m)
                                                               and any(x > 1e-9 for x in m))})
            frozen["winners"][fam]["stage2"] = {"variant": w.variant, "sha": h}
    if stage2_rows:
        pd.DataFrame(stage2_rows).to_csv(a.out / "stage2_trials.csv", index=False)
        pd.DataFrame(stage2_acc).to_csv(a.out / "stage2_acceptance.csv", index=False)
        pd.DataFrame(outer_rows).to_csv(a.out / "outer_evaluation.csv", index=False)
        (a.out / "frozen_params.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2))

    # ---------- TP1 weekly diagnostics (all 9 configs) ----------
    logs = []
    for name, (cfg, prm) in trials.items():
        if prm["family"] != "TP1":
            continue
        c2 = AssetCfg(**{**cfg.__dict__, "tp1_log": True})
        r1 = run_all(dates, P, c2, val, fresh, prior, rf)
        for rec in (r1["tp1_log"] or []):
            p_now = rec["p"]
            reason = ""
            if p_now is not None and p_now <= cfg.tp1.q:
                if rec["locked"]:
                    reason = "locked_episode_open"
                elif rec["gain"] <= 0:
                    reason = "unprofitable_position"
                else:
                    reason = "EXECUTE"
            logs.append({"trial": name, "date": str(dates[rec["j"]].date()),
                         "p": p_now, "hist_n": rec["hist_n"],
                         "locked": rec["locked"], "gain": round(rec["gain"], 4),
                         "new_obs": rec["new_obs"], "action": reason})
    if logs:
        pd.DataFrame(logs).to_csv(a.out / "tp1_weekly_log.csv", index=False)

    manifest["winners"] = winners
    manifest["stage2_winners"] = stage2_winners
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"winners": winners, "stage2": stage2_winners}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
