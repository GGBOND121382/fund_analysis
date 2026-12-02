#!/usr/bin/env python3
"""基于 M0 双榜 full_rank 生成同花顺可交易过滤版榜单。

不改变官方榜单（东财渠道口径），仅在其基础上追加同花顺渠道过滤：
按各榜排名顺序逐只核查同花顺交易状态（fund.10jqka.com.cn），
剔除同花顺不可交易（buy!=1 或 sgstat 非 开放/限制大额）的基金，
顺延补位至 TOP_N 满员。THS 状态带本地缓存，跨期限/跨榜复用。

证据时间：运行时刻（晚于榜单 ASOF，属"当前可交易性"过滤，不回填历史榜）。
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_ths_tradeable import fetch_status, ths_tradeable  # noqa: E402

HORIZONS = ["5y", "3y", "1y", "6m"]
BOARDS = ["comprehensive", "robust"]


def load_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype={"code": str,"buy": str})
    return pd.DataFrame(columns=["code", "ths_name", "sgstat", "shstat", "buy",
                                 "zdsg", "error", "tradeable", "note", "checked_at"])


def ths_open_both(row):
    """Use raw evidence, not truthiness of cached boolean/NaN."""
    error=row.get("error")
    if pd.notna(error) and str(error).strip():
        return False,"查询失败"
    ok,note=ths_tradeable(dict(error=None,buy=str(row.get("buy")),sgstat=row.get("sgstat")))
    if ok is not True:
        return False,note
    if row.get("shstat")!="开放":
        return False,"同花顺赎回未确认开放"
    return True,note


def ensure_status(code: str, cache: pd.DataFrame, sleep: float) -> tuple:
    hit = cache[cache["code"] == code]
    if len(hit):
        r = hit.iloc[-1]
        return ths_open_both(r)
    s = fetch_status(code)
    ok, note = ths_open_both(s)
    s["tradeable"] = ok
    s["note"] = note
    s["checked_at"] = pd.Timestamp.utcnow().isoformat()
    cache.loc[len(cache)] = s
    time.sleep(sleep)
    return ok, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="M0 双榜输出目录（含 full_rank_*.csv.gz）")
    ap.add_argument("--cache", required=True, help="THS 状态缓存 CSV 路径")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=0.25)
    a = ap.parse_args()

    run = Path(a.run_dir)
    cache_path = Path(a.cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(cache_path)

    summary_rows = []
    for h in HORIZONS:
        fr = pd.read_csv(run / f"full_rank_{h}.csv.gz", dtype={"code": str},
                         low_memory=False)
        excluded_all = {}
        for board in BOARDS:
            rank_col = f"rank_{board}"
            pool = fr.sort_values(rank_col)
            picked, excluded, queried = [], [], 0
            for _, r in pool.iterrows():
                if len(picked) >= a.top:
                    break
                ok, note = ensure_status(str(r["code"]).zfill(6), cache, a.sleep)
                queried += 1
                if ok:
                    picked.append(r)
                else:
                    excluded.append({"code": str(r["code"]).zfill(6),
                                     "name": r["name"], "board": board,
                                     "rank": int(r[rank_col]), "ths_note": note})
            out = pd.DataFrame(picked)
            out.insert(0, "ths_rank", range(1, len(out) + 1))
            out.to_csv(run / f"ths_open_top{a.top}_{board}_{h}.csv", index=False)
            out.head(10).to_csv(run / f"ths_open_top10_{board}_{h}.csv", index=False)
            summary_rows.append({"horizon": h, "board": board,
                                 "ths_queried": queried,
                                 "excluded_in_top": len(excluded),
                                 "final_count": len(picked)})
            for e in excluded:
                excluded_all.setdefault(e["code"], e)
        if excluded_all:
            pd.DataFrame(list(excluded_all.values())).to_csv(
                run / f"excluded_ths_untradeable_{h}.csv", index=False)

    cache.to_csv(cache_path, index=False)
    pd.DataFrame(summary_rows).to_csv(run / "ths_open_boards_summary.csv", index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
