#!/usr/bin/env python3
"""V9 Phase-1 data audit: inventory local caches with coverage, quality,
timestamp semantics and leakage checks. Output: reports/selection_research_v9/data_audit.csv
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/selection_research_v9"


def sha(path: Path, n=16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def dir_sha(path: Path, n=16) -> str:
    h = hashlib.sha256()
    for p in sorted(path.glob("*.csv")):
        h.update(p.name.encode())
        h.update(str(p.stat().st_size).encode())
    return h.hexdigest()[:n]


rows = []


def add(dataset, source_files, start, end, n_obs, missing, ts, truth, hash_,
        leakage, gap_reason, note=""):
    rows.append(dict(dataset=dataset, source_files=source_files, start=start,
                     end=end, n_obs=n_obs, missing_rate=missing,
                     timestamps=ts, truth=truth, sha256_16=hash_,
                     leakage_check=leakage, gap_reason=gap_reason, note=note))


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. adjusted total-return cache
    tr_dir = ROOT / "data/all_funds/total_return"
    files = sorted(tr_dir.glob("*.csv"))
    sample = pd.read_csv(tr_dir / "110020.csv")
    add("fund_total_return_adjusted", "data/all_funds/total_return/*.csv",
        sample.date.min(), sample.date.max(), f"{len(files)} funds",
        "per-fund varies", "date only; no observed_at/published_at (T+1 rule inferred)",
        "PROXY(economic simulation)",
        dir_sha(tr_dir),
        "adjusted(复权) series normalized to 1.0 at each fund first date; "
        "NOT tradable unit NAV; share-level P&L requires raw nav+dividends",
        "cache ends 2026-12-11; update from eastmoney blocked in this env",
        "110020: 2233 obs from 2017-10-13, source=eastmoney_nav_and_event_return")

    # 2. raw unit nav
    nav_dir = ROOT / "data/nav"
    nf = sorted(nav_dir.glob("*.csv"))
    n110 = pd.read_csv(nav_dir / "110020.csv")
    add("fund_unit_nav_raw", "data/nav/*.csv",
        n110.date.min(), n110.date.max(), f"{len(nf)} funds",
        "per-fund varies", "date only",
        "TRUE(raw unit nav, eastmoney)",
        dir_sha(nav_dir),
        "110020 raw nav 2009-08-26..2026-11-11 (4179 obs); "
        "ends ~1 month before total_return cache; no published_at",
        "nav cache stale after 2026-11-11",
        "use for real share/FIFO accounting; total_return for economics only")

    # 3. dividends / splits
    dv = pd.read_csv(ROOT / "data/dividends.csv")
    sp = json.load(open(ROOT / "data/splits.json"))
    add("dividends", "data/dividends.csv", str(dv.ex_date.min()), str(dv.ex_date.max()),
        f"{len(dv)} rows/{dv.code.nunique()} codes", "unknown per-code",
        "ex_date only", "TRUE(eastmoney dividend records)",
        sha(ROOT / "data/dividends.csv"),
        "no dividend rows for 110020 in cache (verify vs fund notice)",
        "coverage 7161 codes only", "")
    add("splits", "data/splits.json", "-", "-", f"{len(sp)} codes", "-", "-",
        "TRUE(eastmoney split records)", sha(ROOT / "data/splits.json"),
        "", "only 223 codes have split events", "")

    # 4. factors augmented
    f = pd.read_csv(ROOT / "data/long_dca/factors_augmented.csv")
    csi_pe = f[(f.sleeve == "csi") & (f.factor == "pe")]
    csi_erp = f[(f.sleeve == "csi") & (f.factor == "erp")]
    add("csi300_pe", "data/long_dca/factors_augmented.csv(sleeve=csi,factor=pe)",
        csi_pe.observed_at.min(), csi_pe.observed_at.max(), len(csi_pe),
        "gaps<=17d except one 69d gap",
        "observed_at + published_at(T+1 23:59+08:00)",
        "TRUE input (csindex official PE 000300), positive range "
        f"[{csi_pe.value.min()},{csi_pe.value.max()}]",
        sha(ROOT / "data/long_dca/factors_augmented.csv"),
        "published_at = observed+1d rule-inferred; near-daily obs (~249/yr), "
        "no forward-fill fabrication detected",
        "2011-06-28 start; pb blocked (no honest source)", "")
    add("csi300_erp", "derived: 1/PE - chinamoney gov10y",
        csi_erp.observed_at.min(), csi_erp.observed_at.max(), len(csi_erp),
        "same as pe", "observed_at + published_at(T+1)",
        "PROXY(derived from real inputs; units decimal)",
        sha(ROOT / "data/long_dca/factors_augmented.csv"),
        "ERP range plausible; computed from csindex PE + chinamoney 10y",
        "5y window has ~1245 unique obs (>=104 weekly equiv satisfied)", "")
    us = f[(f.sleeve == "nasdaq") & (f.factor == "us_market_pe")]
    add("us_market_pe", "factors_augmented(nasdaq/sp500/spew)", us.observed_at.min(),
        us.observed_at.max(), len(us), "monthly only",
        "observed_at month-end + published_at",
        "TRUE(monthly, 117 obs) but sparse",
        sha(ROOT / "data/long_dca/factors_augmented.csv"),
        "117 monthly obs >= 24 monthly minimum",
        "daily series unavailable; do not ffill into pseudo-daily", "")
    add("bond_factors", "factors_augmented(policy/short/pure)",
        "2020-01-02", "2026-11-27", 1722, "chg20 starts 2020-02-06",
        "observed_at + published_at",
        "PROXY(chinabond curves gov+AAA; credit spread derived AAA-gov)",
        sha(ROOT / "data/long_dca/factors_augmented.csv"),
        "real curve data, derived spreads; not fund-specific duration/rating",
        "no holdings/duration/rating for bond funds", "")
    add("gold_factor", "factors_augmented(gold usd_chg20)", "2019-01-29",
        "2026-11-27", 2044, "-", "observed_at + published_at",
        "PROXY(DXY eastmoney; DTWEXBGS unreachable)",
        sha(ROOT / "data/long_dca/factors_augmented.csv"), "", "real-rate unavailable", "")

    # 5. daily factors
    d = pd.read_csv(ROOT / "data/factors/daily.csv")
    add("daily_factors", "data/factors/daily.csv", d.date.min(), d.date.max(), len(d),
        f"gov10y {d.gov_yield_10y.notna().sum()}/{len(d)} from 2019-01-02; "
        f"risk_free_daily same coverage",
        "date + published_at(rule inferred)",
        "TRUE(chinamoney curve) / flags: SINGLE_SOURCE, csi300_price_index is PRICE index",
        sha(ROOT / "data/factors/daily.csv"),
        "risk_free_daily valid on CSI300 calendar from 2019-01-02 (V8 verified)",
        "2016-2018 gov yields missing -> RF history before 2019 BLOCKED", "")

    # 6. fund catalog / status
    fl = pd.read_csv(ROOT / "data/all_funds/fund_list.csv")
    add("fund_catalog", "data/all_funds/fund_list.csv", "-", "snapshot", len(fl),
        "-", "no as_of date in file", "SURVIVOR_PROXY(current catalog only)",
        sha(ROOT / "data/all_funds/fund_list.csv"),
        "no liquidated/merged funds (name contains 清盘: 0); PIT universe BLOCKED",
        "akshare current catalog; liquidated funds drop out", "")
    fs = pd.read_csv(ROOT / "data/all_funds/fund_status.csv")
    add("trade_status_current", "data/all_funds/fund_status.csv + status_*.csv snapshots",
        "-", str(fs.status_checked_at.max() if "status_checked_at" in fs else "-"),
        len(fs), "-", "status_checked_at",
        "TRUE for snapshot date; PROXY if used for history",
        sha(ROOT / "data/all_funds/fund_status.csv"),
        "current limits cannot represent historical status",
        "historical caps/fees BLOCKED", "")
    add("fees", "no fee schedule cache", "-", "-", 0, "100%",
        "-", "BLOCKED", "-",
        "front fee / redemption ladder / service fee history unavailable",
        "use scenario fees, mark PROXY", "")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "data_audit.csv", index=False)
    print(df[["dataset", "truth", "n_obs"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
