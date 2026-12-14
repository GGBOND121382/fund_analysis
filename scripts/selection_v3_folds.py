#!/usr/bin/env python3
"""Selection-v3 walk-forward weight evaluation.

Semi-annual formations (Apr/Oct), Top3 per selection class by consensus of
comprehensive+robust boards for each predeclared weight set, held 6 months.
Benchmarks: class equal-weight universe, M0_v2 weights. All historical folds
are SURVIVOR_PROXY: the catalog is the current one and lacks delisted funds.

Pass A computes per-fund forward returns and class equal-weight accumulators
in a single sweep of the cache. Pass B loads only selected funds.
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.selection_v3 import WEIGHTS8, classify_v3, eligibility, score_cohort
from fundkit.defensive_screen import share_identity

FEE = .001  # round trip, applied half at entry half at exit (m0 convention)


def _one(args):
    path, formations, hold_days = args
    try:
        t = pd.read_csv(path)
        d = pd.DatetimeIndex(t.date)
        p = pd.to_numeric(t.nav, errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(p) & (p > 0)
        d = d[ok]; p = p[ok]
        if len(p) < 40:
            return Path(path).stem, {}
        days = d.to_numpy().astype("datetime64[D]").astype(np.int64)
        out = {}
        for f in formations:
            f_ord = int(np.datetime64(f.date()).astype("datetime64[D]").astype(np.int64))
            i0 = int(np.searchsorted(days, f_ord, side="left"))
            i1 = int(np.searchsorted(days, f_ord + hold_days, side="right")) - 1
            if i0 >= len(p) or i1 <= i0 or days[i0] > f_ord + 10:
                continue
            seg = p[i0:i1 + 1]
            if days[i1] < f_ord + hold_days - 20:
                status = "TRUNCATED"
            else:
                status = "OK"
            gross = seg / seg[0]
            out[str(f.date())] = {
                "status": status,
                "ret": float(gross[-1] - 1),
                "mdd": float(np.max(1 - gross / np.maximum.accumulate(gross))),
            }
        return Path(path).stem, out
    except Exception:
        return Path(path).stem, {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--fund-list", type=Path, default=ROOT / "data/all_funds/fund_list.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--hold-days", type=int, default=183)
    a = p.parse_args()
    files = sorted(a.feature_dir.glob("*.csv"))
    formations = [pd.Timestamp(f.stem) for f in files]
    fl = pd.read_csv(a.fund_list, dtype=str).drop_duplicates("code")
    meta = {}
    for _, m in fl.iterrows():
        cls, _ = classify_v3(m["name"], m.type)
        ok, _ = eligibility(m["name"], m.type)
        meta[m.code] = (cls, ok, share_identity(m["name"])[0], m["name"])

    # Pass A: forward returns for every fund x formation.
    fwd = {}
    args = [(str(f), formations, a.hold_days) for f in sorted(a.data_dir.glob("*.csv"))]
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for code, res in ex.map(_one, args, chunksize=64):
            done += 1
            if done % 5000 == 0:
                print(f"passA {done}/{len(args)}", flush=True)
            if res:
                fwd[code] = res

    rows = []
    picks_rows = []
    for fpath in files:
        f = pd.Timestamp(fpath.stem)
        d = pd.read_csv(fpath, dtype={"code": str})
        d["class"] = d.code.map(lambda c: meta.get(c, (None,))[0])
        d["eligible"] = d.code.map(lambda c: meta.get(c, (None, False))[1])
        d["product_key"] = d.code.map(lambda c: meta.get(c, (None, None, ""))[2])
        d["name"] = d.code.map(lambda c: meta.get(c, (None, None, None, ""))[3])
        ok = d[(d.status == "OK") & d.eligible & d["class"].notna()].copy()
        # Forward outcomes.
        fw = ok.code.map(lambda c: fwd.get(c, {}).get(fpath.stem, {}))
        ok["fwd_status"] = [x.get("status", "NO_FORWARD") for x in fw]
        ok["fwd_ret"] = [x.get("ret", np.nan) for x in fw]
        ok["fwd_mdd"] = [x.get("mdd", np.nan) for x in fw]
        for h, g in ok.groupby("horizon"):
            for cls, gc in g.groupby("class"):
                if len(gc) < 10:
                    continue
                s = score_cohort(gc.set_index("code")).reset_index()
                universe = gc[gc.fwd_status == "OK"]
                uni_ret = float(universe.fwd_ret.mean()) if len(universe) else np.nan
                uni_mdd = float(universe.fwd_mdd.max()) if len(universe) else np.nan
                for w in WEIGHTS8:
                    s["consensus"] = (s[f"C_{w}"].rank(ascending=False) +
                                      s[f"B_{w}"].rank(ascending=False)) / 2
                    top = s.sort_values(["consensus", "code"]).head(3)
                    picks = top[top.code.map(lambda c: fwd.get(c, {}).get(fpath.stem, {}).get("status") == "OK")]
                    if len(picks) < 3:
                        status = "REJECTED_MISSING_OUTCOME"
                        net = mdd = np.nan
                    else:
                        rets = [fwd[c][fpath.stem]["ret"] for c in picks.code]
                        mdds = [fwd[c][fpath.stem]["mdd"] for c in picks.code]
                        net = float(np.mean(rets)) * (1 - FEE)
                        mdd = float(np.max(mdds))
                        status = "OK"
                    rows.append({"formation": fpath.stem, "horizon": h, "class": cls,
                                 "weight": w, "status": status, "net_ret": net, "mdd": mdd,
                                 "uni_ret": uni_ret, "uni_mdd": uni_mdd,
                                 "excess": net - uni_ret if np.isfinite(net) and np.isfinite(uni_ret) else np.nan,
                                 "cohort": len(gc),
                                 "ic": float(s[f"C_{w}"].corr(s["fwd_ret"], method="spearman")) if len(s) >= 10 else np.nan,
                                 "picks": ",".join(picks.code)})
                    for c in picks.code:
                        picks_rows.append({"formation": fpath.stem, "horizon": h, "class": cls,
                                           "weight": w, "code": c})
    res = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    # Dump raw forward outcomes so downstream fused evaluation never rereads cache.
    fwd_rows = [{"code": c, "formation": f, **v} for c, fs in fwd.items() for f, v in fs.items()]
    pd.DataFrame(fwd_rows).to_csv(a.out / "forward_returns.csv", index=False)
    res.to_csv(a.out / "selection_folds.csv", index=False)
    pd.DataFrame(picks_rows).to_csv(a.out / "selection_fold_picks.csv", index=False)
    (a.out / "folds_manifest.json").write_text(json.dumps({
        "formations": [str(x.date()) for x in formations], "hold_days": a.hold_days,
        "fee": FEE, "bias": "SURVIVOR_PROXY", "weights": list(WEIGHTS8)}, indent=2))
    ok = res[res.status == "OK"]
    summ = ok.groupby(["horizon", "weight"]).agg(
        folds=("excess", "size"), excess_median=("excess", "median"),
        mdd_max=("mdd", "max"), ic_median=("ic", "median")).reset_index()
    print(summ.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
