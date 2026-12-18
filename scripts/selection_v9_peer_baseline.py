#!/usr/bin/env python3
"""V9 Phase-2: selection benchmark backtest.

Adds the missing explicit baselines to the V7/V8 scoring-rule trials:

  PEER_EQUAL      daily-rebalanced equal-weight portfolio of ALL eligible
                  peers in the same class/horizon cohort at the same formation
                  date (NOT the EQUAL_SCORE weighting rule).
  CATEGORY_INDEX  only where an unambiguous index series exists locally
                  (CSI300 price index for broad-equity cohorts, CNY gold price
                  for gold) -- flagged PROXY; otherwise BLOCKED.
  OLD_SELECTION   the frozen held fund codes mapped to their class.
  M0_TOPk / PURE_RETURN_TOPk and the other frozen scoring rules.

Same formation dates, same candidate pool, same holding windows, same fee
scenario and same NAV availability rules for every group. Historical catalogue
is survivor-only -> all results SURVIVOR_PROXY / SEEN_HISTORY.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.selection_v3 import FUSION3, classify_v3, eligibility
from fundkit.defensive_screen import share_identity
from fundkit.selection_v7 import score_products, path_stats
from scripts.selection_v7_boards import RULES, HOLDS, CUT, FEE, load, score_frame, fused_scores

HELD = ["019736", "539001", "019441", "019172", "016452", "017641", "096001",
        "110020", "000218", "008844", "003078", "460008",
        "002849", "002597", "003026", "004496"]
MIN_PEER = 2  # need at least this many peers with coverage


def window_series(cache, code, data, f, end):
    """NAV sub-series passing the same coverage rule as baskets."""
    if code not in cache:
        try:
            cache[code] = load(data / f"{code}.csv")
        except (FileNotFoundError, ValueError):
            cache[code] = None
    s = cache[code]
    if s is None:
        return None
    z = s[(s.index > f) & (s.index <= end)]
    if z.empty or z.index[0] > f + pd.Timedelta(days=10) or z.index[-1] < end - pd.Timedelta(days=10):
        return None
    return z


def basket_ret_mdd(cache, codes, data, f, end, fee):
    """Top-k style basket: intersection of trading days, equal weight at entry."""
    paths = []
    for c in codes:
        z = window_series(cache, c, data, f, end)
        if z is None:
            return None
        paths.append(z.rename(c))
    a = pd.concat(paths, axis=1, join="inner").dropna()
    if len(a) < 2 or a.index[0] > f + pd.Timedelta(days=10) or a.index[-1] < end - pd.Timedelta(days=10):
        return None
    v = (a / a.iloc[0]).mean(axis=1).to_numpy()
    ret, mdd = path_stats(v)
    return (1 + ret) * (1 - fee) ** 2 - 1, mdd


def peer_equal(cache, codes, data, f, end, fee):
    """Daily-rebalanced equal-weight peer portfolio from available daily returns.

    Each fund must pass the window coverage rule; per-day cross-sectional mean
    uses only funds with an actual NAV pair that day (no forward fill).
    """
    rets = []
    for c in codes:
        z = window_series(cache, c, data, f, end)
        if z is None:
            continue
        rets.append(z.pct_change().dropna().rename(c))
    if len(rets) < MIN_PEER:
        return None, len(rets)
    r = pd.concat(rets, axis=1)
    n_avail = r.notna().sum(axis=1)
    mean_r = r.mean(axis=1, skipna=True)
    ok = mean_r.notna() & (n_avail >= max(MIN_PEER, int(0.5 * len(rets))))
    mean_r = mean_r[ok]
    if len(mean_r) < 2:
        return None, len(rets)
    v = (1 + mean_r).cumprod().to_numpy()
    v = np.concatenate([[1.0], v])
    ret, mdd = path_stats(v)
    return ((1 + ret) * (1 - fee) ** 2 - 1, mdd), len(rets)


def index_series(name, daily, f, end, fee):
    if name not in daily.columns:
        return None
    s = pd.Series(daily[name].to_numpy(float), index=pd.DatetimeIndex(daily.date)).dropna()
    z = s[(s.index > f) & (s.index <= end)]
    if len(z) < 2 or z.index[0] > f + pd.Timedelta(days=10) or z.index[-1] < end - pd.Timedelta(days=10):
        return None
    v = (z / z.iloc[0]).to_numpy()
    ret, mdd = path_stats(v)
    return (1 + ret) * (1 - fee) ** 2 - 1, mdd


CLASS_INDEX = {"指数权益-宽基": "csi300_price_index",
               "主动权益-宽基/未细分": "csi300_price_index",
               "主动权益-价值/均衡": "csi300_price_index",
               "主动权益-成长/行业": "csi300_price_index",
               "商品黄金": "cny_gold_price"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--fund-list", type=Path, default=ROOT / "data/all_funds/fund_list.csv")
    p.add_argument("--daily", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--asof", default="2026-12-11")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    fl = pd.read_csv(a.fund_list, dtype=str).drop_duplicates("code")
    meta = pd.DataFrame([dict(code=m.code, name=m["name"], type=m.type,
                              **{"class": classify_v3(m["name"], m.type)[0]},
                              eligible=eligibility(m["name"], m.type)[0],
                              product_key=share_identity(m["name"])[0])
                         for _, m in fl.iterrows()])
    held_class = {}
    for _, r in meta[meta.code.isin(HELD)].iterrows():
        held_class.setdefault(r["class"], []).append(r.code)
    daily = pd.read_csv(a.daily, parse_dates=["date"])
    asof = pd.Timestamp(a.asof)
    cache = {}
    trials, comp = [], []
    for path in sorted(a.feature_dir.glob("*.csv")):
        f = pd.Timestamp(path.stem)
        if f >= asof:
            continue
        z = score_frame(path, meta)
        cohorts = {}
        for (cls, h), g in z.groupby(["class", "horizon"]):
            s = score_products(g)
            if len(s):
                cohorts.setdefault(cls, {})[h] = s
        for cls, sc in cohorts.items():
            sets = dict(sc)
            for hs, tag in [(("6m", "1y", "3y", "5y"), "4h"), (("6m", "1y", "3y"), "3h")]:
                for fn, ww in FUSION3.items():
                    w = np.array(ww[:len(hs)]); w = w / w.sum()
                    fused = fused_scores(sc, hs, w)
                    if fused is not None:
                        sets[tag + "_" + fn] = fused
            for label, s in sets.items():
                if len(s) < 2:
                    continue
                all_codes = s.code.tolist()
                idx_col = CLASS_INDEX.get(cls)
                for months in HOLDS:
                    end = f + pd.DateOffset(months=months)
                    if end > asof:
                        continue
                    seg = "train" if end < CUT else "test_seen" if f >= CUT else "embargo"
                    base = dict(formation=str(f.date()), end=str(end.date()), segment=seg,
                                **{"class": cls}, horizon=label, hold_months=months)
                    pe, n_peers = peer_equal(cache, all_codes, a.data_dir, f, end, FEE / 2)
                    if pe is not None:
                        trials.append({**base, "group": "PEER_EQUAL", "k": len(all_codes),
                                       "n_covered": n_peers, "status": "OK",
                                       "net_ret": pe[0], "mdd": pe[1], "picks": "ALL"})
                    else:
                        trials.append({**base, "group": "PEER_EQUAL", "k": len(all_codes),
                                       "n_covered": n_peers, "status": "MISSING_OUTCOME",
                                       "net_ret": np.nan, "mdd": np.nan, "picks": "ALL"})
                    if idx_col:
                        ix = index_series(idx_col, daily, f, end, FEE / 2)
                        trials.append({**base, "group": "CATEGORY_INDEX_PROXY", "k": 0,
                                       "n_covered": 0,
                                       "status": "OK" if ix else "BLOCKED",
                                       "net_ret": ix[0] if ix else np.nan,
                                       "mdd": ix[1] if ix else np.nan, "picks": idx_col})
                    held = held_class.get(cls)
                    if held:
                        hb = basket_ret_mdd(cache, held, a.data_dir, f, end, FEE / 2)
                        trials.append({**base, "group": "OLD_SELECTION", "k": len(held),
                                       "n_covered": len(held) if hb else 0,
                                       "status": "OK" if hb else "MISSING_OUTCOME",
                                       "net_ret": hb[0] if hb else np.nan,
                                       "mdd": hb[1] if hb else np.nan, "picks": ",".join(held)})
                    for rule in RULES:
                        ranked = s.sort_values([rule, "code"], ascending=[False, True]).code.tolist()
                        for k in (1, 3, 10):
                            if len(ranked) < k:
                                continue
                            picks = ranked[:k]
                            res = basket_ret_mdd(cache, picks, a.data_dir, f, end, FEE / 2)
                            row = {**base, "group": f"{rule}_TOP{k}", "k": k,
                                   "n_covered": k if res else 0,
                                   "status": "OK" if res else "MISSING_OUTCOME",
                                   "net_ret": res[0] if res else np.nan,
                                   "mdd": res[1] if res else np.nan, "picks": ",".join(picks)}
                            trials.append(row)
                            if pe is not None and res is not None:
                                comp.append({**base, "rule": rule, "k": k,
                                             "topk_ret": res[0], "peer_ret": pe[0],
                                             "d_ret": res[0] - pe[0],
                                             "topk_mdd": res[1], "peer_mdd": pe[1],
                                             "d_mdd": res[1] - pe[1]})
        print("formation", f.date(), flush=True)

    t = pd.DataFrame(trials)
    t.to_csv(a.out / "selection_trials.csv", index=False)
    c = pd.DataFrame(comp)
    c.to_csv(a.out / "peer_equal_comparison.csv", index=False)
    if len(c):
        summ = (c.groupby(["class", "horizon", "rule", "k", "hold_months", "segment"])
                  .agg(n_formations=("d_ret", "count"),
                       d_ret_mean=("d_ret", "mean"), d_ret_median=("d_ret", "median"),
                       win_rate=("d_ret", lambda x: float((x > 0).mean())),
                       d_mdd_median=("d_mdd", "median")).reset_index())
        summ.to_csv(a.out / "selection_summary.csv", index=False)
    (a.out / "manifest.json").write_text(json.dumps(dict(
        status="SURVIVOR_PROXY_SEEN_HISTORY", asof=a.asof, cutoff=str(CUT.date()),
        holds=HOLDS, fee_round_trip_proxy=FEE,
        notes=[
            "PEER_EQUAL = daily-rebalanced equal-weight of all eligible cohort peers with window coverage; per-day mean uses available NAV pairs only, no forward fill.",
            "CATEGORY_INDEX only where a local index series exists (CSI300 PRICE index, CNY gold price); price indices, not total return -> PROXY; all other classes BLOCKED.",
            "OLD_SELECTION = frozen held codes mapped by current class file.",
            "Historical caps/fees unavailable -> fee scenario proxy; unexecuted amounts BLOCKED.",
            "Turnover across formations and cash share not modelled in single-formation baskets.",
            "Current catalogue is survivor-only: no liquidated/merged funds.",
        ]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
