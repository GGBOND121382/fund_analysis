#!/usr/bin/env python3
"""Build selection-v3 feature tables for a list of formation dates.

Usage:
  python scripts/selection_v3_features.py --formations 2026-12-11 [--workers 4]

Output: reports/selection_parameter_v3/features/<formation>.csv (one row per
fund x horizon with metrics or a failure status), plus a manifest with input
hashes. Reads the all-funds total-return cache; never modifies it.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.selection_v3 import HORIZONS
from fundkit.selection_v3_features import FundArrays, metrics_at
from fundkit.m0_score_research import monthly_risk_free

_G = {}


def _init(market_days, rf_index, rf_values, formations):
    _G["market_days"] = market_days
    _G["rf"] = pd.Series(rf_values, index=pd.PeriodIndex(rf_index, freq="M"))
    _G["formations"] = formations


def _one(path):
    try:
        t = pd.read_csv(path)
        fa = FundArrays(t["date"], t["nav"])
        if len(fa.P) < 40:
            return []
        rows = []
        code = Path(path).stem
        for f in _G["formations"]:
            for h in HORIZONS:
                m = metrics_at(fa, f, h, _G["market_days"], _G["rf"])
                rows.append({"code": code, "formation": str(pd.Timestamp(f).date()),
                             "horizon": h, **m})
        return rows
    except Exception as exc:  # keep auditing bad caches instead of aborting
        return [{"code": Path(path).stem, "formation": "", "horizon": "",
                 "status": f"READ_ERROR {type(exc).__name__}"}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--formations", nargs="+", required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/all_funds/total_return")
    p.add_argument("--factors", type=Path, default=ROOT / "data/factors/daily.csv")
    p.add_argument("--out", type=Path, default=ROOT / "reports/selection_parameter_v3/features")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    formations = [pd.Timestamp(x) for x in a.formations]
    f = pd.read_csv(a.factors)
    f["date"] = pd.to_datetime(f.date)
    market_days = f.dropna(subset=["csi300_price_index"]).date.to_numpy()
    market_days = market_days.astype("datetime64[D]").astype(np.int64)
    rf = monthly_risk_free(f.rename(columns={"date": "date"}))
    files = sorted(a.data_dir.glob("*.csv"))
    if not files:
        raise SystemExit("no total-return cache files")
    digest = hashlib.sha256()
    for x in files:
        digest.update(x.name.encode())
        digest.update(str(x.stat().st_size).encode())
    a.out.mkdir(parents=True, exist_ok=True)
    per = {fdate: [] for fdate in formations}
    done = 0
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(market_days, [str(x) for x in rf.index],
                                       rf.to_numpy(), formations)) as ex:
        for rows in ex.map(_one, files, chunksize=64):
            done += 1
            if done % 1000 == 0:
                print(f"{done}/{len(files)}", flush=True)
            for r in rows:
                if r.get("formation"):
                    per[pd.Timestamp(r["formation"])].append(r)
    manifest = {"formations": [str(x.date()) for x in formations],
                "files": len(files), "cache_hash": digest.hexdigest(),
                "factors": str(a.factors), "status": {}}
    for fdate, rows in per.items():
        d = pd.DataFrame(rows)
        path = a.out / f"{fdate.date()}.csv"
        d.to_csv(path, index=False)
        manifest["status"][str(fdate.date())] = d.groupby("horizon").status.value_counts().unstack(fill_value=0).to_dict()
        print(fdate.date(), len(d), "rows ->", path, flush=True)
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
