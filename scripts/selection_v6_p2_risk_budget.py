#!/usr/bin/env python3
"""V6 P2: portfolio risk-budget management experiments.

Protocol (predeclared, per docs/KIMICODE_ECONOMIC_V6_20261215.md P2):
  A. Long-history sleeve-proxy static frontier (asset-class proxies, train
     pre-2024, test 2024+): PROXY, separate conclusion from fund replay.
  B. Full tradable-fund replay with risky-exposure scaling s in [0,1] at 0.01
     resolution; freed new money goes to the existing low-risk bond group.
     Train 2024-04-15..2025-06-30, test 2025-07-01..2026-12-11 (pseudo-OOS).
     Selection: max train net TWR s.t. train MDD <= 4%. Infeasible -> report
     the frontier, never relax the user's 4% budget silently.
  C. Volatility-managed overlays as INDEPENDENT comparisons (no leverage):
     Moreira-Muir inverse-variance scaling and target-vol inverse-sigma
     scaling; EWMA decay selected by train QLIKE; target vol from the train
     static allocation, not from the 4% MDD goal.
  D. Rebalancing comparison: never-sell / train-drift-quantile thresholds
     (q50/q75/q90) / monthly-full control; cash-flow correction first, sells
     only for residual overweight; actual NAV execution, fees, settle lag.
  E. Risk-matched frozen static control per dynamic variant (train mean
     risky weight, frozen, applied to test only).
All 2024+ data has been inspected before: every result is pseudo-OOS.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, RebalanceCfg, replay_portfolio
from fundkit.economic_v6 import risk_frontier, scale_to_defensive, path_metrics

FIXED305 = {"019736": 10, "539001": 10, "019441": 5, "019172": 10, "016452": 10,
            "017641": 10, "096001": 50, "110020": 100, "000218": 100}
FIXED_GROUP = {c: ("gold" if c == "000218" else "china" if c == "110020" else "foreign") for c in FIXED305}
BOND_CODES = ("009615", "016662", "002175", "008844", "003078", "460008")
TRAIN = ("2024-04-15", "2025-06-30")
TEST = ("2025-07-01", "2026-12-11")
MDD_BUDGET = 0.04
PROXY = {  # long-history sleeve proxies for part A
    "csi300": "110020", "foreign": "539001", "gold": "000218", "active": "002849",
    "policy": "009615", "short": "003078", "pure": "002175"}
PROXY_RISKY = ("csi300", "foreign", "gold", "active")


def load_series(data_dir, code):
    t = pd.read_csv(data_dir / f"{code}.csv")
    s = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                  index=pd.DatetimeIndex(pd.to_datetime(t.date)))
    return s[(s > 0) & np.isfinite(s)].sort_index().groupby(level=0).last()


def build_legs(legs_d, caps_df, scale=1.0):
    """Scale risky NEW-money legs by s (protected FIXED305 amounts untouched);
    freed amount to existing bond legs pro-rata."""
    risky = {c for c in legs_d if c not in BOND_CODES and c not in FIXED305}
    bond = [c for c in legs_d if c in BOND_CODES]
    bond_total = sum(legs_d[c] for c in bond)
    legs = []
    for c, v in legs_d.items():
        if c in risky:
            v = v * scale
        legs.append(FundLeg(code=c, daily=v, sleeve=c,
                            group=(FIXED_GROUP.get(c) or ("bond" if c in BOND_CODES else "china"))))
    freed = sum(legs_d[c] for c in risky) * (1 - scale)
    if bond and bond_total > 0:
        for l in legs:
            if l.code in bond:
                l.daily += freed * legs_d[l.code] / bond_total
    for leg in legs:
        if leg.code in caps_df.index:
            cap = pd.to_numeric(caps_df.loc[leg.code].daily_cap, errors="coerce")
            if np.isfinite(cap) and cap >= 0:
                leg.cap = float(cap)
    return legs


def fee_map_of(legs_d, caps_df):
    fm = {}
    for c in legs_d:
        if c in caps_df.index:
            f = pd.to_numeric(caps_df.loc[c].front_fee, errors="coerce")
            fm[c] = float(f) / 100. if np.isfinite(f) else .0005
        else:
            fm[c] = .0005
    return fm


def ewma_scale(full_rets, full_index, n_train, decays=(0.90, 0.92, 0.94, 0.96, 0.98), mode="mm"):
    """Causal daily exposure scale for the risky aggregate.
    Decay selected by TRAIN QLIKE of one-step-ahead variance forecasts only.
    mm: min(1, c/var_t) with c = train mean var (train-average scale ~1).
    targetvol: min(1, sigma_tgt/sig_t), sigma_tgt = train static ann. vol."""
    r = pd.Series(np.asarray(full_rets, dtype=float), index=full_index)
    r_tr = r.iloc[:n_train]
    best, best_q = None, np.inf
    for d in decays:
        var = r_tr.pow(2).ewm(alpha=1 - d, adjust=False).mean().shift(1)
        v = var.dropna()
        rr = r_tr.loc[v.index]
        qlike = float((np.log(v) + rr.pow(2) / v).mean())
        if np.isfinite(qlike) and qlike < best_q:
            best, best_q = d, qlike
    var_full = r.pow(2).ewm(alpha=1 - best, adjust=False).mean().shift(1)
    if mode == "mm":
        c = float(var_full.iloc[:n_train].mean())
        scale = (c / var_full).clip(upper=1.)
    else:
        sig_t = np.sqrt(var_full * 252)
        sig_tgt = float(r_tr.std() * np.sqrt(252))
        scale = (sig_tgt / sig_t).clip(upper=1.)
    return scale.to_numpy(float), best, best_q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", type=Path, default=ROOT / "reports/selection_parameter_v4/joint_configs.json")
    p.add_argument("--caps", type=Path, default=ROOT / "reports/selection_parameter_v3/caps_asof.csv")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(a.configs.read_text())
    caps_df = pd.read_csv(a.caps, dtype={"code": str}).set_index("code")
    daily = pd.read_csv(a.daily)
    cal_full = pd.DatetimeIndex(pd.to_datetime(daily.dropna(subset=["csi300_price_index"]).date))

    # ---------- Part A: long-history sleeve-proxy frontier ----------
    proxy_s = {k: load_series(a.data_dir, v) for k, v in PROXY.items()}
    navs = pd.concat(proxy_s, axis=1, join="inner").dropna().sort_index()
    navs = navs[navs.index >= "2020-08-06"]
    R = navs.pct_change().dropna()
    cutoff = pd.Timestamp("2024-01-01")
    Rtr, Rte = R[R.index < cutoff], R[R.index >= cutoff]
    # OLD7_balanced sleeve-level base weights (new-money proportions)
    base_w = pd.Series({"csi300": 100 / 1500, "foreign": 85 / 1500, "gold": 100 / 1500,
                        "active": 450 / 1500, "policy": 260 / 1500, "short": 260 / 1500,
                        "pure": 225 / 1500})
    base_w = base_w / base_w.sum()
    risky = np.array([c in PROXY_RISKY for c in base_w.index])
    F = risk_frontier(Rtr.to_numpy(), base_w.to_numpy(), risky, MDD_BUDGET)
    proxy_rows = []
    if not F.empty:
        F.assign(segment="train_pre2024").to_csv(a.out / "proxy_frontier_train.csv", index=False)
        feas = F[F.feasible]
        if len(feas):
            win = feas.sort_values(["cagr", "mdd"], ascending=[False, True]).iloc[0]
            w_sel = scale_to_defensive(base_w.to_numpy(), risky, float(win.scale))
            cagr_te, mdd_te = path_metrics(Rte.to_numpy() @ w_sel)
            cagr_b, mdd_b = path_metrics(Rte.to_numpy() @ base_w.to_numpy())
            proxy_rows.append(dict(status="PROXY_ONLY", scale=win.scale,
                                   train_cagr=win.cagr, train_mdd=win.mdd,
                                   test_cagr=cagr_te, test_mdd=mdd_te,
                                   baseline_test_cagr=cagr_b, baseline_test_mdd=mdd_b,
                                   n_train=len(Rtr), n_test=len(Rte)))
        else:
            proxy_rows.append(dict(status="INFEASIBLE_UNDER_4PC_BUDGET",
                                   min_train_mdd=float(F.mdd.min()), n_train=len(Rtr)))
    else:
        proxy_rows.append(dict(status="DATA_BLOCKED", n_train=len(Rtr)))
    pd.DataFrame(proxy_rows).to_csv(a.out / "proxy_frontier_test.csv", index=False)
    print("Part A:", proxy_rows, flush=True)

    # ---------- Part B: fund-replay scaling frontier ----------
    frontier_rows, sel_rows = [], []
    runs = {}  # (config, tag) -> (summary, frame)
    for cfg_name, cfg in spec["configs"].items():
        legs_d = cfg["legs"]
        B = sum(legs_d.values())
        fm = fee_map_of(legs_d, caps_df)
        for tag, (s0, e0) in (("train", TRAIN), ("test", TEST)):
            cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
            P = {c: load_series(a.data_dir, c).reindex(cal).to_numpy() for c in legs_d}
            for k in range(101):
                s = k / 100.
                legs = build_legs(legs_d, caps_df, s)
                pcfg = PortfolioCfg(legs=legs, budget=B, fee_map=fm, record_weights=(k == 100))
                summ, frame, _ = replay_portfolio(cal, P, pcfg)
                frontier_rows.append(dict(config=cfg_name, segment=tag, scale=s, **summ))
                if k == 100:
                    runs[(cfg_name, tag)] = (summ, frame)
        ftr = pd.DataFrame([r for r in frontier_rows if r["config"] == cfg_name and r["segment"] == "train"])
        feas = ftr[ftr.mdd <= MDD_BUDGET]
        if len(feas):
            win = feas.sort_values(["twr_cagr", "mdd"], ascending=[False, True]).iloc[0]
            sel_rows.append(dict(config=cfg_name, status="SELECTED_IN_TRAIN", scale=win.scale,
                                 train_twr=win.twr_cagr, train_mdd=win.mdd))
        else:
            best = ftr.sort_values("mdd").iloc[0]
            sel_rows.append(dict(config=cfg_name, status="INFEASIBLE_UNDER_4PC_BUDGET",
                                 scale=np.nan, min_train_mdd=best.mdd,
                                 min_mdd_train_twr=best.twr_cagr))
        print("Part B:", cfg_name, sel_rows[-1], flush=True)
    pd.DataFrame(frontier_rows).to_csv(a.out / "scaling_frontier.csv", index=False)
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(a.out / "scaling_selection.csv", index=False)

    # ---------- Part C/D/E: overlays on the static s=1 allocation ----------
    # Vol overlays act on NEW money only; the protected FIXED305 legs keep
    # their exact daily amounts (caps bind otherwise and distort cash drag).
    NM_SLEEVES = ("policy", "short", "pure", "active")
    overlay_rows, drift_rows = [], []
    for cfg_name, cfg in spec["configs"].items():
        legs_d = cfg["legs"]
        B = sum(legs_d.values())
        fm = fee_map_of(legs_d, caps_df)
        pol = [c for c in legs_d if c in ("009615", "008844")]
        sht = [c for c in legs_d if c in ("016662", "003078")]
        pur = [c for c in legs_d if c in ("002175", "460008")]
        act = [c for c in legs_d if c not in BOND_CODES and c not in FIXED305]
        sleeve_of = {**{c: "policy" for c in pol}, **{c: "short" for c in sht},
                     **{c: "pure" for c in pur}, **{c: "active" for c in act}}
        risky_codes = [c for c in legs_d if c not in BOND_CODES]  # incl FIXED305 risky
        new_money = B - sum(FIXED305[c] for c in FIXED305 if c in legs_d)
        w_nm = {s: sum(legs_d[c] for c in legs_d if sleeve_of.get(c) == s) / new_money
                for s in NM_SLEEVES}
        tgt_act = w_nm["active"]
        # train drift distribution of the risky aggregate (natural, no rebalancing)
        tr_sum, tr_frame = runs[(cfg_name, "train")]
        wcols = [c for c in tr_frame.columns if c.startswith("w_")]
        risky_wcols = [c for c in wcols if c[2:] in set(risky_codes)]
        wr = tr_frame[risky_wcols].sum(axis=1)
        tgt_r = sum(legs_d[c] for c in risky_codes) / B
        drift = (wr / tgt_r - 1).dropna()
        drift = drift[drift > 0]
        qs = {f"q{int(q*100)}": float(drift.quantile(q)) for q in (.5, .75, .9)} if len(drift) else {}
        drift_rows.append(dict(config=cfg_name, n_drift_days=len(drift), **qs))
        # full-window causal vol scale of the risky aggregate return
        cal_all = cal_full[(cal_full >= TRAIN[0]) & (cal_full <= TEST[1])]
        P = {c: load_series(a.data_dir, c).reindex(cal_all).to_numpy() for c in legs_d}
        nav_df = pd.DataFrame(P, index=cal_all).ffill()
        w0 = {c: legs_d[c] / B for c in legs_d}
        risky_ret = (nav_df[risky_codes].pct_change() *
                     np.array([w0[c] for c in risky_codes]) / tgt_r).sum(axis=1)
        variants = {}
        rr = risky_ret.dropna()
        n_tr_ret = int((rr.index <= TRAIN[1]).sum())
        for mode, tag in (("mm", "MM_invvar"), ("targetvol", "targetvol")):
            sc, decay, qlike = ewma_scale(rr.to_numpy(), rr.index, n_tr_ret, mode=mode)
            sc_full = pd.Series(sc, index=rr.index).reindex(cal_all).ffill().shift(1)
            sc_a = sc_full.to_numpy(float)
            tgt_t = {"active": w_nm["active"] * sc_a}
            # bond new-money sleeves absorb the remainder pro-rata
            bond_base = sum(w_nm[s] for s in ("policy", "short", "pure"))
            for s in ("policy", "short", "pure"):
                tgt_t[s] = (1 - tgt_t["active"]) * (w_nm[s] / bond_base)
            variants[tag] = (tgt_t, dict(decay=decay, qlike=qlike))
        for tag, (tgt_t, meta) in variants.items():
            for reb_tag, reb in (("nosell", None),
                                 ("sell_q75", RebalanceCfg("sell_threshold", qs.get("q75", .2))),
                                 ("sell_monthly", RebalanceCfg("sell_threshold", 0., check_interval=21))):
                for seg, (s0, e0) in (("train", TRAIN), ("test", TEST)):
                    cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
                    i0 = int((cal_all < s0).sum())
                    # target_weights_t drives new-money gap allocation (scale-free,
                    # normalized internally) AND sell-rebalance thresholds, where the
                    # comparison is against PORTFOLIO sleeve weights -> scale by nm/B.
                    tt = {s: v[i0:i0 + len(cal)] * (new_money / B) for s, v in tgt_t.items()}
                    Ps = {c: P[c][i0:i0 + len(cal)] for c in legs_d}
                    legs = [FundLeg(code=c, daily=v, sleeve=(sleeve_of.get(c) or f"fixed_{c}"),
                                    group=(FIXED_GROUP.get(c) or ("bond" if c in BOND_CODES else "china")))
                            for c, v in legs_d.items()]
                    for leg in legs:
                        if leg.code in caps_df.index:
                            cap = pd.to_numeric(caps_df.loc[leg.code].daily_cap, errors="coerce")
                            if np.isfinite(cap) and cap >= 0:
                                leg.cap = float(cap)
                    pcfg = PortfolioCfg(legs=legs, budget=B, fee_map=fm,
                                        dyn_weights=w_nm, rebalance=True,
                                        dyn_scores={s: np.zeros(len(cal)) for s in NM_SLEEVES},
                                        target_weights_t=tt, rebalance_cfg=reb,
                                        record_weights=True)
                    summ, frame, ev = replay_portfolio(cal, Ps, pcfg)
                    wcols = [c for c in frame.columns if c.startswith("w_")]
                    risky_sleeve_names = {"active"} | {f"fixed_{c}" for c in risky_codes if c in FIXED305}
                    expo = float(frame[[c for c in wcols if c[2:] in risky_sleeve_names]].sum(axis=1).mean())
                    overlay_rows.append(dict(config=cfg_name, variant=f"{tag}_{reb_tag}",
                                             segment=seg, mean_risky_weight=expo,
                                             turnover=float(summ["rebal_sell_amount"] / summ["final"]),
                                             **{k: v for k, v in summ.items() if k != "rebal_sell_amount"},
                                             **({"ewma_decay": meta["decay"]} if reb_tag == "nosell" and seg == "train" else {})))
            print("Part C/D:", cfg_name, tag, meta, flush=True)
        # E: risk-matched frozen static control for MM overlay
        mm_rows = [r for r in overlay_rows if r["config"] == cfg_name and r["variant"] == "MM_invvar_nosell"]
        tr = [r for r in mm_rows if r["segment"] == "train"][0]
        mean_expo = tr["mean_risky_weight"]
        # risky weight(s) = fixed_risky/B + (active/B)*s  ->  solve for s
        fixed_risky = sum(legs_d[c] for c in risky_codes if c in FIXED305) / B
        active_share = sum(legs_d[c] for c in risky_codes if c not in FIXED305) / B
        s_match = float(np.clip((mean_expo - fixed_risky) / max(active_share, 1e-12), 0., 1.))
        for seg, (s0, e0) in (("train", TRAIN), ("test", TEST)):
            cal = cal_full[(cal_full >= s0) & (cal_full <= e0)]
            Ps = {c: load_series(a.data_dir, c).reindex(cal).to_numpy() for c in legs_d}
            legs = build_legs(legs_d, caps_df, s_match)
            pcfg = PortfolioCfg(legs=legs, budget=B, fee_map=fm, record_weights=True)
            summ, frame, _ = replay_portfolio(cal, Ps, pcfg)
            wcols = [c for c in frame.columns if c.startswith("w_")]
            expo = float(frame[[c for c in wcols if c[2:] in set(risky_codes)]].sum(axis=1).mean())
            overlay_rows.append(dict(config=cfg_name, variant="risk_matched_static",
                                     segment=seg, mean_risky_weight=expo,
                                     matched_scale=s_match, turnover=0., **summ))
        print("Part E:", cfg_name, "matched_scale=%.3f" % s_match, flush=True)
    pd.DataFrame(overlay_rows).to_csv(a.out / "overlay_trials.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(a.out / "drift_quantiles.csv", index=False)
    (a.out / "p2_manifest.json").write_text(json.dumps(dict(
        train=TRAIN, test=TEST, mdd_budget=MDD_BUDGET, status="PSEUDO_OOS",
        notes=["Part A uses long-history fund proxies per sleeve; not the actual 16-fund portfolio.",
               "Part B selection uses train only; infeasible-under-4% is reported, never relaxed.",
               "Vol overlays: no leverage (scale capped at 1); EWMA decay by train QLIKE.",
               "Rebalance sells: lagged-mark decision, current-NAV execution, 3-session settle, per-fund fees.",
               "Risk-matched static control frozen from train mean exposure.",
               "All windows already inspected historically: pseudo-OOS, no live recommendation."]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
