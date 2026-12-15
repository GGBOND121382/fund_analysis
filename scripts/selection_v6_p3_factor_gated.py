#!/usr/bin/env python3
"""V6 P3: factor-gated timing / dynamic-DCA calibration.

Predeclared protocol (docs/KIMICODE_ECONOMIC_V6_20261215.md P1/P3):
  1. FACTOR GATE (mechanical): a factor passes only if pre-2024 expanding
     OLS beats the historical mean (r2_oos > 0), the rank IC has the
     hypothesized sign, n >= 24 completed labels, AND the phased
     non-overlapping subsample ICs keep the sign in the median with a
     time-block bootstrap CI not straddling the wrong sign. Otherwise
     REJECT (evidence against) or UNVALIDATED (insufficient n).
  2. Valuation DCA ablation (4 groups): static / direct-V / pure-gap /
     V+gap; lambda grid {0,.1,.25,.5}; train-only selection rule: among
     lambdas with train MDD <= static train MDD + 0.5pp pick max train
     TWR; freeze; report test (pseudo-OOS). lambda=0 is the mandatory base.
  3. CSI300 trend stop: literature-anchored TSMOM H in {63,126,252} and
     dual-MA(50/200) benchmark ONLY (no grid). Verdict from event
     attribution of actual signals + paired full-period execution sims,
     never from picking the best outer-fold lookback.
  4. Credit / fundamental stop: no as-of holdings, ratings or style-drift
     history -> warning-only DATA_BLOCKED, never an automatic sell rule.
All 2024+ observations were previously inspected: pseudo-OOS throughout.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.economic_v6 import event_study
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from fundkit.timing_v3 import AssetCfg, SL1Cfg, simulate
from scripts.selection_v4_dynamic import V_SRC, factor_score

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
FIXED_GROUP = {c: ("gold" if c == "000218" else "china" if c == "110020" else "foreign") for c in FIXED305}
BOND_CODES = ("009615", "016662", "002175", "008844", "003078", "460008")
DYN_SLEEVES = ("policy_new", "short_new", "pure_new", "active_new")
TRAIN = ("2024-04-15", "2025-06-30")
TEST = ("2025-07-01", "2026-12-11")
GATE_MIN_N = 24
HYP_SIGN = {"V_erp": 1, "V_yield": 1, "V_us_market_pe": -1, "M_63": 1, "M_126": 1,
            "M_252": 1, "credit_spread": 0, "credit_spread_change20": -1, "relative_126": 1}


def phase_robustness(pred, horizon_months, n_boot=1000, block=6, seed=7):
    """Non-overlapping phased ICs + time-block bootstrap CI of mean IC."""
    if pred.empty:
        return dict(status="NO_DATA")
    d = pred.sort_values("decision").reset_index(drop=True)
    ics = []
    for ph in range(horizon_months):
        sub = d.iloc[ph::horizon_months]
        if len(sub) >= 8:
            ic = sub[["pred", "y"]].corr(method="spearman").iloc[0, 1]
            if np.isfinite(ic):
                ics.append(float(ic))
    if not ics:
        return dict(status="NO_PHASE_DATA")
    per_dec = d[["pred", "y"]].corr(method="spearman").iloc[0, 1]
    rng = np.random.default_rng(seed)
    y = d.y.to_numpy(float); pr = d.pred.to_numpy(float)
    n = len(d)
    boots = []
    for _ in range(n_boot):
        idx = []
        while len(idx) < n:
            s = int(rng.integers(0, n))
            idx.extend(range(s, min(s + block, n)))
        idx = np.array(idx[:n])
        if len(np.unique(idx)) < 8:
            continue
        boots.append(float(pd.Series(pr[idx]).corr(pd.Series(y[idx]), method="spearman")))
    lo, hi = (np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return dict(status="OK", n=len(d), ic_full=float(per_dec),
                ic_phase_median=float(np.median(ics)), ic_phase_min=float(np.min(ics)),
                ic_phase_max=float(np.max(ics)), n_phases=len(ics),
                boot_ci_lo=float(lo), boot_ci_hi=float(hi))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", type=Path, default=ROOT / "reports/selection_parameter_v4/joint_configs.json")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--factors", type=Path, default=ROOT / "data/long_dca/factors_augmented.csv")
    p.add_argument("--diagnostics", type=Path, default=ROOT / "reports/economic_v6/diagnostics")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    daily = pd.read_csv(a.daily)
    d = pd.to_datetime(daily.date)
    rf = pd.Series(pd.to_numeric(daily.risk_free_daily, errors="coerce").to_numpy(), index=d)
    rf = rf[daily.csi300_price_index.notna().to_numpy()].sort_index()
    cal_full = rf.index

    # ---------- 1. factor gate ----------
    fm = pd.read_csv(a.diagnostics / "factor_metrics.csv")
    preds = pd.read_csv(a.diagnostics / "factor_predictions.csv",
                        parse_dates=["decision", "entry", "end", "known_end"])
    gate_rows, phase_rows = [], []
    for (asset, factor), g in fm[(fm.min_train == 24)].groupby(["asset", "factor"]):
        g6 = g[(g.horizon_months == 6) & (g.segment == "pre2024")]
        if g6.empty:
            g6 = g[(g.segment == "pre2024")].sort_values("horizon_months").tail(1)
        if g6.empty:
            gate_rows.append(dict(asset=asset, factor=factor, verdict="UNVALIDATED",
                                  reason="no pre-2024 completed labels"))
            continue
        r = g6.iloc[0]
        sign = HYP_SIGN.get(factor, 0)
        pr = preds[(preds.asset == asset) & (preds.factor == factor) &
                   (preds.horizon_months == int(r.horizon_months)) & (preds.min_train == 24)]
        pr = pr[pr.end < pd.Timestamp("2024-01-01")]
        ph = phase_robustness(pr, int(r.horizon_months))
        phase_rows.append(dict(asset=asset, factor=factor, horizon=int(r.horizon_months), **ph))
        ic_ok = (np.isfinite(r.rank_ic) and (sign == 0 or r.rank_ic * sign > 0))
        phase_ok = (ph.get("status") == "OK" and ph["ic_phase_median"] * (sign or 1) > 0)
        # CI gate: block-bootstrap CI must lie entirely on the hypothesized side
        ci_ok = (sign == 0) or (ph.get("status") == "OK" and ph["boot_ci_lo"] * sign > 0)
        if r.n < GATE_MIN_N:
            verdict, reason = "UNVALIDATED", f"n={int(r.n)}<{GATE_MIN_N} completed labels"
        elif not (r.r2_oos > 0):
            verdict, reason = "REJECT", f"r2_oos={r.r2_oos:.3f}<=0 vs historical mean"
        elif not ic_ok:
            verdict, reason = "REJECT", f"rank_ic={r.rank_ic:.3f} wrong sign"
        elif not phase_ok:
            verdict, reason = "REJECT", "phased non-overlapping IC median wrong sign"
        elif not ci_ok:
            verdict, reason = "UNVALIDATED", "block-bootstrap CI straddles zero"
        else:
            verdict, reason = "PASS_EXPLORATORY", "all gates passed (exploratory only)"
        gate_rows.append(dict(asset=asset, factor=factor, horizon=int(r.horizon_months),
                              n=int(r.n), r2_oos=r.r2_oos, rank_ic=r.rank_ic,
                              verdict=verdict, reason=reason))
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(a.out / "factor_gate.csv", index=False)
    pd.DataFrame(phase_rows).to_csv(a.out / "factor_phase_robustness.csv", index=False)
    print(gate.to_string(), flush=True)

    # ---------- 2. valuation DCA ablation with train-only lambda selection ----------
    spec = json.loads(a.configs.read_text())
    caps_df = pd.read_csv(a.caps, dtype={"code": str}).set_index("code")
    fac = pd.read_csv(a.factors)
    cal_long = cal_full[(cal_full >= "2020-10-15")]
    scores_long = {s: factor_score(fac, *V_SRC[s], cal_long) for s in DYN_SLEEVES}
    ab_rows = []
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
        for leg in legs:
            if leg.code in caps_df.index:
                cap = pd.to_numeric(caps_df.loc[leg.code].daily_cap, errors="coerce")
                if np.isfinite(cap) and cap >= 0:
                    leg.cap = float(cap)
        fmap = {}
        for c in legs_d:
            if c in caps_df.index:
                f = pd.to_numeric(caps_df.loc[c].front_fee, errors="coerce")
                fmap[c] = float(f) / 100. if np.isfinite(f) else .0005
            else:
                fmap[c] = .0005
        new_money = B - sum(FIXED305.values())
        dyn_w = {s: sum(l.daily for l in legs if l.sleeve == s) / new_money for s in DYN_SLEEVES}
        variants = [("static", 0., "off"), ("directV", None, "direct"),
                    ("puregap", 0., "gap"), ("Vgap", None, "gap")]
        seg_res = {}
        for vname, lam_fixed, mode in variants:
            lams = [0.] if lam_fixed == 0. else [0., .1, .25, .5]
            if vname == "static":
                lams = [0.]
            for lam in lams:
                for seg, (s0, e0) in (("train", TRAIN), ("test", TEST)):
                    cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
                    lidx = (cal_long >= s0) & (cal_long <= e0)
                    S = {s: v[lidx] for s, v in scores_long.items()}
                    P = {}
                    for c in legs_d:
                        t = pd.read_csv(a.data_dir / f"{c}.csv")
                        ser = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                                        index=pd.DatetimeIndex(pd.to_datetime(t.date)))
                        P[c] = ser.reindex(cal).to_numpy()
                    dyn = (vname in ("directV", "Vgap"))
                    pcfg = PortfolioCfg(legs=legs, budget=B,
                                        dynamic_lambda=lam if (dyn or vname == "puregap") else 0.,
                                        dyn_weights=dyn_w if (dyn or vname == "puregap") else None,
                                        dyn_scores=S if (dyn or vname == "puregap") else None,
                                        rebalance=(vname == "puregap"),
                                        allocation_mode=("direct" if mode == "direct" else "gap"),
                                        fee_map=fmap)
                    summ, _, _ = replay_portfolio(cal, P, pcfg)
                    ab_rows.append(dict(config=cfg_name, variant=vname, lam=lam, segment=seg, **summ))
                    seg_res[(vname, lam, seg)] = summ
        # train-only selection per variant family with lambda choice
        st_tr = seg_res[("static", 0., "train")]
        for vname in ("directV", "Vgap"):
            cands = [(lam, seg_res[(vname, lam, "train")]) for lam in (0., .1, .25, .5)]
            feas = [(l, s) for l, s in cands if s["mdd"] <= st_tr["mdd"] + .005]
            pick = max(feas or cands, key=lambda x: x[1]["twr_cagr"])
            ab_rows.append(dict(config=cfg_name, variant=f"SELECT_{vname}", lam=pick[0],
                                segment="selection", train_twr=pick[1]["twr_cagr"],
                                train_mdd=pick[1]["mdd"],
                                static_train_twr=st_tr["twr_cagr"], static_train_mdd=st_tr["mdd"]))
        print("P3 ablation:", cfg_name, flush=True)
    pd.DataFrame(ab_rows).to_csv(a.out / "valuation_ablation.csv", index=False)

    # ---------- 3. CSI300 TSMOM / dual-MA trend stop (literature grid only) ----------
    t = pd.read_csv(a.data_dir / "110020.csv")
    nav = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                    index=pd.DatetimeIndex(pd.to_datetime(t.date)))
    nav = nav[(nav > 0) & np.isfinite(nav)].sort_index().groupby(level=0).last()
    nav = nav[nav.index >= "2017-10-13"]
    cal = nav.index
    P = nav.to_numpy(float)
    rf_a = rf.reindex(cal).ffill().fillna(0.).to_numpy(float)
    ts_rows, ev_frames = [], []
    specs = [("TSMOM63", SL1Cfg(63, 1, .5)), ("TSMOM126", SL1Cfg(126, 1, .5)),
             ("TSMOM252", SL1Cfg(252, 1, .5)), ("DualMA50_200", None)]
    for name, sl in specs:
        if sl is not None:
            sig = np.zeros(len(cal), dtype=bool)
            for i in range(1, len(cal)):
                j = i - 1
                if j < sl.H:
                    continue
                ma = np.nanmean(P[j - sl.H + 1:j + 1])
                m = P[j] / P[j - sl.H] - float(np.prod(1 + rf_a[j - sl.H + 1:j + 1]))
                sig[i] = (P[j] < ma) and (m < 0)
        else:
            ma50 = pd.Series(P).rolling(50).mean().to_numpy()
            ma200 = pd.Series(P).rolling(200).mean().to_numpy()
            sig = np.zeros(len(cal), dtype=bool)
            sig[1:] = (ma50[:-1] < ma200[:-1]) & np.isfinite(ma200[:-1])
        dates = cal[sig]
        st = event_study(nav, rf, dates, fee_buy=.0005, fee_sell=.0005)
        if len(st):
            st = st.assign(spec=name)
            ev_frames.append(st)
            for h in (20, 60, 120):
                sub = st[st.h == h]
                if len(sub):
                    ts_rows.append(dict(spec=name, h=h, n_events=len(sub),
                                        net_exit_advantage=float(sub.net_exit_advantage.mean()),
                                        median_adv=float(sub.net_exit_advantage.median()),
                                        avoided_trough=float(sub.avoided_trough.mean()),
                                        missed_peak=float(sub.missed_peak.mean())))
        # full-period execution sim vs static (same cashflow); TSMOM specs only
        if sl is not None:
            cfg_sl = AssetCfg("csi300", 100., fee_buy=.0005, fee_redeem=.0005,
                              sl1=sl, reinvest=True, release_days=20)
            r_sl = simulate(cal, P, cfg_sl, rf_daily=rf_a)
            cfg_base = AssetCfg("csi300", 100., fee_buy=.0005, fee_redeem=.0005)
            r_base = simulate(cal, P, cfg_base, rf_daily=rf_a)
            yrs = (cal[-1] - cal[0]).days / 365.2425
            f_sl = float(np.asarray(r_sl["wealth"])[-1]); f_base = float(np.asarray(r_base["wealth"])[-1])
            w_sl = np.asarray(r_sl["wealth"]) / np.maximum.accumulate(np.asarray(r_sl["wealth"]))
            ts_rows.append(dict(spec=name, h=-1, n_events=int(sum(1 for _, k, _, _ in r_sl["events"] if "SELL" in k)),
                                net_exit_advantage=float((f_sl / f_base) ** (1 / yrs) - 1),
                                avoided_trough=float(1 - np.min(w_sl)), missed_peak=np.nan,
                                note="full-period execution sim vs static, annualized final-wealth ratio"))
        print("P3 TSMOM:", name, "signals=%d" % int(sig.sum()), flush=True)
    pd.DataFrame(ts_rows).to_csv(a.out / "tsmom_event_attribution.csv", index=False)
    if ev_frames:
        pd.concat(ev_frames, ignore_index=True).to_csv(a.out / "tsmom_events.csv", index=False)

    # ---------- 4. credit / fundamental warning ----------
    (a.out / "credit_warning_status.json").write_text(json.dumps(dict(
        status="DATA_BLOCKED",
        reason="No as-of holdings credit ratings, outlook changes, duration, style-drift or manager-change history in local cache.",
        rule="Credit/fundamental deterioration may trigger a WARNING ONLY; never an automatic sell without verified as-of data.",
        required_evidence=["fund holdings as-of dates", "issuer ratings/outlooks", "duration and credit-spread exposure",
                           "manager change dates", "style benchmark drift"]), indent=2))

    (a.out / "p3_manifest.json").write_text(json.dumps(dict(
        train=TRAIN, test=TEST, status="PSEUDO_OOS",
        gates=dict(min_n=GATE_MIN_N,
                   rule="r2_oos>0 AND hypothesized-sign rank IC AND phased IC median sign AND block-CI not straddling"),
        notes=["TSMOM lookbacks fixed by literature {63,126,252}; dual-MA(50,200) benchmark; no grid search.",
               "Lambda selection uses train segment only, predeclared MDD tolerance +0.5pp over static.",
               "2024-2026 previously inspected: no result here is genuine OOS.",
               "Negative mean exit advantage => exit timing destroys value vs holding cash-yield alternative."]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
