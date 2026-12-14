"""Selection v3: task-frozen indicators, scoring weights and taxonomy.

Spec: docs/KIMICODE_SELECTION_PARAMETER_OPTIMIZATION_20261212.md (2026-12-12).
Indicators per horizon window on total-return series P_t:
  R = annualized window return; D = max drawdown (daily);
  L = sqrt(mean(min(r_month - rf_month, 0)^2)) on complete months;
  M = median of annualized rolling-63-trading-day returns;
  A = worst rolling-63-trading-day return (raw).
A/L definitions differ from the legacy M0 scripts -> all scores here are M0_v2.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

HORIZONS = {"6m": 183, "1y": 365, "3y": 1096, "5y": 1827}
MIN_COVERAGE = .95
ROLL = 63
WEIGHTS8 = {
    "RETURN": (.50, .25, .15, .10),
    "M0": (.45, .30, .15, .10),          # M0_v2: same weights, new A/L axes
    "BALANCED": (.40, .35, .15, .10),
    "NEAR_DRAWDOWN": (.35, .40, .15, .10),
    "DRAWDOWN": (.30, .45, .15, .10),
    "STRESS": (.30, .30, .30, .10),
    "DOWNSIDE": (.30, .30, .15, .25),
    "EQUAL": (.25, .25, .25, .25),
}
# (6m, 1y, 3y, 5y) fusion candidates; predeclared, only these three.
FUSION3 = {
    "FUSION_EQ": (.25, .25, .25, .25),
    "FUSION_LONG": (.10, .20, .35, .35),
    "FUSION_FRONT": (.20, .30, .30, .20),
}
H3 = ("6m", "1y", "3y")  # fallback fusion when 5y coverage is impossible


def classify_v3(name, typ):
    """Contract/catalog-first taxonomy. Name keywords only disambiguate the
    catalog type; this remains a proxy without PIT holdings."""
    n = str(name or ""); t = str(typ or "")
    import re
    if "货币" in t: return "货币", "money"
    if "REIT" in t.upper() or "REIT" in n.upper(): return "公募REITs", "reits"
    if t.startswith("FOF"): return "FOF", "fof"
    overseas = t.startswith("QDII") or "海外" in t
    if overseas or "QDII" in n.upper():
        if "债" in t or "债" in n: return "QDII债券", "qdii_bond"
        if "商品" in t or re.search(r"黄金|白银|原油|豆粕", n): return "商品黄金", "commodity"
        return "QDII权益", "qdii_equity"
    if "商品" in t or (t == "指数型-其他") or re.search(r"黄金|白银|豆粕|原油|有色金属", n):
        if "商品" in t or re.search(r"黄金|白银|豆粕|原油|有色金属|商品", n):
            return "商品黄金", "commodity"
    if t == "指数型-固收" or t == "债券型-利率债":
        if re.search(r"(?:0\s*[-至－—]\s*[123]|1\s*[-至－—]\s*3)\s*年", n) and \
           re.search(r"政金|政策性金融|国开|农发|进出口", n):
            return "短期政金债", "bond"
        return "利率债指数", "bond"
    if t == "债券型-中短债" or "短债" in n:
        return "短债/中短债", "bond"
    if t in ("债券型-长债", "债券型-信用债"):
        if re.search(r"转债|可转换", n): return "可转债", "convertible"
        return "主动纯债", "bond"
    if t in ("债券型-混合一级", "债券型-混合二级"):
        return "固收+", "bond_plus"
    if t == "指数型-股票":
        if re.search(r"300|500|800|1000|50指|A50|中证全指|上证综指|创业板|科创", n):
            return "指数权益-宽基", "index_equity"
        return "指数权益-行业", "index_equity"
    if t in ("混合型-偏股", "混合型-灵活", "混合型-平衡", "股票型", "混合型-绝对收益"):
        if re.search(r"价值|均衡|平衡", n): sub = "价值/均衡"
        elif re.search(r"红利|股息", n): sub = "价值/均衡"
        elif re.search(r"成长|科技|医药|消费|新能源|军工|半导体|互联网|制造", n): sub = "成长/行业"
        else: sub = "宽基/未细分"
        return f"主动权益-{sub}", "active_equity"
    return "其他", "other"


# Selection categories for portfolio construction (task section 3).
SELECTION_CLASSES = {
    "短期政金债": "bond", "短债/中短债": "bond", "主动纯债": "bond",
    "主动权益-宽基/未细分": "active_equity", "主动权益-成长/行业": "active_equity",
    "主动权益-价值/均衡": "active_equity",
}

LOCKED_RE = r"滚动|持有|定开|定期|封闭|养老.*持有|持有.*养老"
LISTED_RE = r"^(?!.*联接).*(ETF|LOF)|REIT"


def eligibility(name, typ):
    """Return (ok, reason). OTC-research eligibility; channel status applied
    separately for tradeable boards."""
    import re
    n = str(name or ""); t = str(typ or "")
    if re.search(LOCKED_RE, n): return False, "locked_or_hold_period_name"
    if "REIT" in t.upper(): return False, "reits"
    if re.search(r"ETF", n) and "联接" not in n: return False, "exchange_traded_etf"
    if re.search(r"LOF", n) and "联接" not in n: return False, "listed_lof"
    if "货币" in t: return False, "money_market"
    if t.startswith("FOF"): return False, "fof"
    return True, ""


def percentile(x, higher=True):
    n = int(x.notna().sum())
    if n < 2:
        return pd.Series(np.nan, index=x.index)
    p = (x.rank(method="average") - 1) / (n - 1)
    return p if higher else 1 - p


def score_cohort(metrics):
    """metrics: DataFrame indexed by code with columns R,D,L,M,A (one
    category x horizon cohort). Adds percentile and 8x2 scores."""
    z = metrics.copy()
    z["p_R"] = percentile(z.R, True)
    z["p_D"] = percentile(z.D, False)
    z["p_A"] = percentile(z.A, True)
    z["p_L"] = percentile(z.L, False)
    z["p_M"] = percentile(z.M, True)
    for name, (wr, wd, wa, wl) in WEIGHTS8.items():
        z[f"C_{name}"] = wr * z.p_R + wd * z.p_D + wa * z.p_A + wl * z.p_L
        z[f"B_{name}"] = wr * (z.p_R + z.p_M) / 2 + wd * z.p_D + wa * z.p_A + wl * z.p_L
    return z
