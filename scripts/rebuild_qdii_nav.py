#!/usr/bin/env python3
"""Rebuild truncated QDII total-return caches with dual-source verification.

Problem: eastmoney pingzhongdata `equityReturn` is erroneously 0.00 on NAV dates
following US market holidays for these QDII funds, so fetch_all_fund_rank_data.py
parse_nav() rejects their long history (unreconciled_nav_return) and keeps only
~1y. Danjuan (xueqiu) independently publishes the same NAV levels and correct
daily percentages.

Method (per fund):
  1. Require unit NAV == accumulated NAV at every date (no distributions) and
     zero corporate-action flags in pingzhongdata; otherwise refuse.
  2. Cross-check every overlapping date against danjuan: NAV level must match
     exactly (1e-4), daily return from unit-NAV arithmetic must match danjuan's
     published percentage within 0.1pp (rounding); a small number of single-day
     exceptions is allowed only if NAV levels still agree (danjuan row gaps).
  3. Total-return index = cumprod of unit-NAV arithmetic returns.

Output rows are trimmed to <= --asof for a uniform experiment end.
This script documents a data-quality repair; it does not alter any score or rule.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fetch_all_fund_rank_data import (  # noqa: E402
    FUND_URL, array, local_date, read_url)

UA = {"User-Agent": "Mozilla/5.0"}
RET_TOL_PP = 0.1
MAX_BAD_DAYS = 3


def em_nav(code: str) -> pd.DataFrame:
    js = read_url(f"{FUND_URL}/pingzhongdata/{code}.js")
    d = pd.DataFrame(array(js, "Data_netWorthTrend"))
    a = pd.DataFrame(array(js, "Data_ACWorthTrend"), columns=["x", "acc_nav"])
    d = d.merge(a, on="x", how="left").sort_values("x")
    d["date"] = local_date(d.x)
    d["y"] = pd.to_numeric(d.y, errors="coerce")
    d["acc"] = pd.to_numeric(d.acc_nav, errors="coerce")
    d = d[["date", "y", "acc", "unitMoney"]].dropna(subset=["y"])
    if d.empty or not d.y.gt(0).all():
        raise ValueError(f"{code}: invalid nav")
    if d.unitMoney.fillna("").astype(str).ne("").any():
        raise ValueError(f"{code}: corporate actions present, manual review needed")
    if (d.acc - d.y).abs().max() > 1e-9:
        raise ValueError(f"{code}: acc!=unit nav, distributions not handled")
    return d[["date", "y"]].reset_index(drop=True)


def danjuan_nav(code: str) -> pd.DataFrame:
    items = []
    for page in range(1, 60):
        r = requests.get(
            f"https://danjuanfunds.com/djapi/fund/nav/history/{code}"
            f"?type=1&page={page}&size=100", headers=UA, timeout=15)
        arr = (r.json().get("data") or {}).get("items") or []
        items += arr
        if len(arr) < 100:
            break
        time.sleep(0.2)
    dj = pd.DataFrame(items)
    if dj.empty:
        raise ValueError(f"{code}: danjuan empty")
    dj["nav"] = pd.to_numeric(dj["nav"])
    dj["pct"] = pd.to_numeric(dj["percentage"])
    return dj[["date", "nav", "pct"]]


def rebuild(code: str, asof: str, outdir: Path) -> dict:
    d = em_nav(code)
    dj = danjuan_nav(code)
    d["calc"] = d.y.pct_change() * 100
    m = d.merge(dj, on="date", how="inner")
    if len(m) < 0.95 * len(dj):
        raise ValueError(f"{code}: danjuan overlap too small {len(m)}/{len(dj)}")
    if (m.y - m.nav).abs().gt(1e-4).any():
        raise ValueError(f"{code}: nav level mismatch vs danjuan")
    bad = m[(m.calc - m.pct).abs().gt(RET_TOL_PP) & m.calc.notna()]
    if len(bad) > MAX_BAD_DAYS:
        raise ValueError(f"{code}: {len(bad)} return mismatches vs danjuan")
    d = d[d.date <= asof].copy()
    ret = d.y.pct_change()
    path = (1 + ret.fillna(0.)).cumprod()
    if not np.isfinite(path).all() or not path.gt(0).all():
        raise ValueError(f"{code}: invalid total return path")
    out = pd.DataFrame({"date": d.date, "nav": path,
                        "source": "eastmoney_unit_nav_arithmetic_danjuan_verified"})
    dest = outdir / f"{code}.csv"
    out.to_csv(dest, index=False, encoding="utf-8-sig")
    marker = {"head": d.date.iloc[0], "tail": d.date.iloc[-1], "years": 99,
              "note": "unit_nav_arithmetic; eastmoney equityReturn wrong on "
                      "post-US-holiday dates; levels and daily returns verified "
                      f"against danjuan ({len(m)} overlapping dates, "
                      f"{len(bad)} tolerated return diffs)"}
    dest.with_suffix(".history.json").write_text(json.dumps(marker, ensure_ascii=False))
    return {"code": code, "head": marker["head"], "tail": marker["tail"],
            "rows": len(d), "danjuan_overlap": int(len(m)),
            "tolerated_ret_diffs": int(len(bad))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--codes", nargs="+", required=True)
    ap.add_argument("--asof", required=True)
    ap.add_argument("--outdir", default="data/all_funds/total_return")
    a = ap.parse_args()
    results = [rebuild(c, a.asof, Path(a.outdir)) for c in a.codes]
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
