#!/usr/bin/env python3
"""Collect long_dca factor observations into data/long_dca/factors.csv.

Schema: sleeve,factor,observed_at,published_at,value,source,quality.
All series are PROXY: publication timestamps are rule-inferred (domestic T+1
23:59; eastmoney US series T+2 23:59), not verified vendor vintages.
CPI uses eastmoney's stated release date (still PROXY: re-published source).

Coverage deliberately excludes factors with no accessible honest source:
  - domestic index PB history (legulegu captcha-blocked, csindex has PE only)
  - NASDAQ100 / S&P500 / S&P500EW PE & EPS history (FRED/multpl unreachable,
    danjuan history requires login)
Missing factors block M2-M8 by design; nothing is fabricated or backfilled.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CN_PUB_LAG = pd.Timedelta(days=1, hours=23, minutes=59)   # domestic inferred
EM_US_PUB_LAG = pd.Timedelta(days=2, hours=23, minutes=59)  # eastmoney re-published US series


def rows(sleeve, factor, dates, values, pub, source):
    f = pd.DataFrame({"sleeve": sleeve, "factor": factor,
                      "observed_at": pd.to_datetime(dates), "value": values})
    f = f.dropna(subset=["value"])
    f["published_at"] = f["observed_at"] + pub
    f["source"] = source
    f["quality"] = "PROXY"
    return f[["sleeve", "factor", "observed_at", "published_at", "value", "source", "quality"]]


def chg20(v):
    return v - v.shift(20)


def fetch_chinabond(start="2020-01-01", end="2026-11-27"):
    """中债国债 + 中短期票据(AAA) 收益率曲线，同表同口径。年度分片。"""
    import akshare as ak
    frames = []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s < e:
        y = min(s + pd.DateOffset(years=1) - pd.Timedelta(days=1), e)
        df = ak.bond_china_yield(start_date=s.strftime("%Y%m%d"), end_date=y.strftime("%Y%m%d"))
        frames.append(df)
        s = y + pd.Timedelta(days=1)
        time.sleep(0.5)
    d = pd.concat(frames).drop_duplicates(subset=["曲线名称", "日期"]).sort_values("日期")
    return d


def fetch_fdr007(start="2020-01-01", end="2026-11-27"):
    import akshare as ak
    frames = []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s < e:
        y = min(s + pd.DateOffset(years=1) - pd.Timedelta(days=1), e)
        frames.append(ak.repo_rate_hist(start_date=s.strftime("%Y%m%d"), end_date=y.strftime("%Y%m%d")))
        s = y + pd.Timedelta(days=1)
        time.sleep(0.5)
    d = pd.concat(frames).drop_duplicates(subset=["date"]).sort_values("date")
    d["date"] = pd.to_datetime(d["date"])
    return d[["date", "FDR007"]].dropna()


def fetch_csindex_pe(code):
    import requests
    h = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.csindex.com.cn/"}
    r = requests.get(f"https://www.csindex.com.cn/csindex-home/perf/indexCsiDsPe?indexCode={code}",
                     headers=h, timeout=30)
    d = pd.DataFrame(r.json().get("data") or [])
    if d.empty:
        raise ValueError(f"csindex pe empty {code}")
    d["date"] = pd.to_datetime(d.tradeDate, format="%Y%m%d")
    return d[["date", "peg"]].rename(columns={"peg": "pe"}).dropna()


def fetch_index_close_tx(symbol):
    import akshare as ak
    df = ak.stock_zh_index_daily_tx(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "close"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/long_dca/factors.csv")
    ap.add_argument("--end", default="2026-11-27")
    a = ap.parse_args()
    end = a.end
    out = []
    issues = {}

    # ---- domestic rates: chinabond gov + AAA CP (same table, same tenor) ----
    cb = fetch_chinabond("2020-01-01", end)
    gov = cb[cb["曲线名称"] == "中债国债收益率曲线"].set_index("日期")
    aaa = cb[cb["曲线名称"] == "中债中短期票据收益率曲线(AAA)"].set_index("日期")
    for c in ["1年", "3年", "10年"]:
        gov[c] = pd.to_numeric(gov[c], errors="coerce") / 100
        aaa[c] = pd.to_numeric(aaa[c], errors="coerce") / 100
    gov_d = pd.to_datetime(gov.index)
    src = "chinabond_curves(国债+中短票AAA)"
    for sleeve, tenor in [("policy", "1年"), ("short", "1年"), ("pure", "3年")]:
        y = gov[tenor]
        out.append(rows(sleeve, "yield", gov_d, y, CN_PUB_LAG, src))
        out.append(rows(sleeve, "yield_chg20", gov_d, chg20(y), CN_PUB_LAG, src))
    pure_term = gov["10年"] - gov["3年"]
    out.append(rows("pure", "term_spread", gov_d, pure_term, CN_PUB_LAG, src + " derived(10y-3y)"))
    common = aaa["1年"].dropna().index.intersection(gov["1年"].dropna().index)
    spr1 = (aaa["1年"] - gov["1年"]).loc[common]
    out.append(rows("short", "credit_spread", common, spr1, CN_PUB_LAG, src + " spread(AAA1y-gov1y)"))
    common3 = aaa["3年"].dropna().index.intersection(gov["3年"].dropna().index)
    spr3 = (aaa["3年"] - gov["3年"]).loc[common3]
    for sl in ("short", "pure"):
        s20 = chg20(spr1 if sl == "short" else spr3)
        out.append(rows(sl, "credit_spread_chg20", s20.index, s20, CN_PUB_LAG,
                        src + (" spread(AAA1y-gov1y)" if sl == "short" else " spread(AAA3y-gov3y)")))

    # ---- DR007 (FDR007 fixing, chinamoney) ----
    try:
        dr = fetch_fdr007("2020-01-01", end)
        dr["FDR007"] = pd.to_numeric(dr["FDR007"], errors="coerce") / 100
        dr = dr.dropna().set_index("date")["FDR007"]
        for sl in ("short", "pure"):
            out.append(rows(sl, "dr007_chg20", dr.index, chg20(dr), CN_PUB_LAG,
                            "chinamoney FDR007(回购定盘利率)"))
    except Exception as e:  # noqa: BLE001
        issues["dr007"] = str(e)[:200]

    # ---- domestic index PE (csindex official) + derived eps_yoy + erp ----
    daily = pd.read_csv("data/factors/daily.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    gov10 = daily.set_index("date")["gov_yield_10y"]
    idx_map = {"csi": ("000300", "sh000300"), "active1": ("000906", "sh000906"),
               "active2": ("000932", "sh000932"), "active3": ("000906", "sh000906"),
               "active4": ("000300", "sh000300")}
    pe_cache, close_cache = {}, {}
    for sleeve, (code, txsym) in idx_map.items():
        try:
            if code not in pe_cache:
                pe_cache[code] = fetch_csindex_pe(code)
                close_cache[code] = fetch_index_close_tx(txsym)
            pe = pe_cache[code].set_index("date")["pe"]
            pe = pe[pe > 0]
            pe = pe.loc[:end]
            close = close_cache[code].set_index("date")["close"]
            src_pe = f"csindex_official_pe({code})"
            out.append(rows(sleeve, "pe", pe.index, pe, CN_PUB_LAG, src_pe))
            # erp = 1/PE - 10y gov, published at the later of the two (PE T+1 vs yield T+0 18:00)
            both = pe.to_frame("pe").join(gov10, how="inner").dropna()
            erp = 1 / both["pe"] - both["gov_yield_10y"]
            out.append(rows(sleeve, "erp", erp.index, erp, CN_PUB_LAG,
                            src_pe + " + chinamoney gov10y; erp=1/PE-y10"))
            # eps_yoy from close/PE, matched on common dates, yearly apart
            eps = (close.to_frame("close").join(pe.to_frame("pe"), how="inner")
                   .dropna())
            eps["eps"] = eps["close"] / eps["pe"]
            eps = eps.sort_index()
            ref = eps["eps"].reindex(eps.index - pd.DateOffset(years=1), method="ffill", tolerance=pd.Timedelta(days=10))
            yoy = eps["eps"] / ref.to_numpy() - 1
            yoy = yoy.dropna()
            out.append(rows(sleeve, "eps_yoy", yoy.index, yoy, CN_PUB_LAG,
                            src_pe + f" + tencent close({txsym}); eps=close/PE derived"))
        except Exception as e:  # noqa: BLE001
            issues[f"{sleeve}_pe"] = str(e)[:200]

    # ---- gold: real yield proxy (US10Y nominal - US CPI yoy) + DXY ----
    try:
        import akshare as ak
        us = ak.bond_zh_us_rate()
        us["日期"] = pd.to_datetime(us["日期"])
        us10 = us.set_index("日期")["美国国债收益率10年"] / 100
        us10 = us10.loc[:end]
        cpi = ak.macro_usa_cpi_yoy()
        cpi = cpi[["时间", "发布日期", "现值"]].dropna()
        cpi["时间"] = pd.to_datetime(cpi["时间"])
        cpi["发布日期"] = pd.to_datetime(cpi["发布日期"])
        cpi["v"] = cpi["现值"] / 100
        # Use the last CPI release available by the nominal yield observation.
        # Never align by reference month alone: the last month's CPI is often
        # still unpublished. Source remains a revised-vintage ex-post proxy.
        released=cpi.sort_values(["发布日期","时间"]).drop_duplicates("发布日期",keep="last")
        nominal=us10.rename("us10").rename_axis("obs").reset_index().sort_values("obs")
        real=pd.merge_asof(nominal,released[["发布日期","v"]].sort_values("发布日期"),
                           left_on="obs",right_on="发布日期",direction="backward",
                           tolerance=pd.Timedelta(days=62)).dropna(subset=["us10","v"])
        real=real.set_index("obs")
        real["real"]=real["us10"]-real["v"]
        out.append(rows("gold", "real_yield", real.index, real["real"], EM_US_PUB_LAG,
                        "eastmoney US10Y - US CPI yoy (ex-post real proxy; not TIPS)"))
        out.append(rows("gold", "real_yield_chg20", real.index, chg20(real["real"]), EM_US_PUB_LAG,
                        "eastmoney US10Y - US CPI yoy (ex-post real proxy; not TIPS)"))
        for sl in ("nasdaq",):
            out.append(rows(sl, "real_yield_chg20", real.index, chg20(real["real"]), EM_US_PUB_LAG,
                            "eastmoney US10Y - US CPI yoy (ex-post real proxy; not TIPS)"))
    except Exception as e:  # noqa: BLE001
        issues["gold_real"] = str(e)[:200]
    try:
        import akshare as ak
        dxy = ak.index_global_hist_em(symbol="美元指数")
        ccol = "收盘" if "收盘" in dxy.columns else "close"
        dcol = "日期" if "日期" in dxy.columns else "date"
        dxy[dcol] = pd.to_datetime(dxy[dcol])
        dxy = dxy.set_index(dcol)[ccol].astype(float).loc[:end]
        out.append(rows("gold", "usd_chg20", dxy.index, dxy / dxy.shift(20) - 1, EM_US_PUB_LAG,
                        "eastmoney 美元指数(DXY; DTWEXBGS 不可得, DXY 为代理)"))
    except Exception as e:  # noqa: BLE001
        issues["usd_chg20"] = str(e)[:200]

    # ---- assemble ----
    f = pd.concat(out, ignore_index=True)
    f["observed_at"] = pd.to_datetime(f["observed_at"]).dt.strftime("%Y-%m-%d")
    f["published_at"] = pd.to_datetime(f["published_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(a.out, index=False)
    import json
    Path(a.out).with_suffix(".coverage.json").write_text(json.dumps({
        "issues": issues,
        "blocked_factors": {
            "csi/active1-4": "pb 无诚实可得的历史来源(乐咕安全验证阻断, 中证官方仅PE)",
            "nasdaq": "pe 与 eps_yoy 无可得历史来源(danjuan历史需登录, multpl/FRED网络不可达)",
            "sp500": "erp/eps_yoy 同上(S&P官方xls 403)",
            "spew": "标普500等权 PE/EPS 历史无公开来源(不得用市值加权口径替代)",
        }}, ensure_ascii=False, indent=1))
    print(f.groupby(["sleeve", "factor"]).size().to_string())
    print("issues:", issues)


if __name__ == "__main__":
    main()
