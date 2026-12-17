#!/usr/bin/env python3
"""CSI300 single-asset long-history S0-S3 timing backtest (deliverable).

Window 2019-01-02..2026-12-11 covers the 2020-21 valuation bubble (the only
period where S1's ERP trigger fires), the 2021-24 decline, the 2024-09 fast
rebound and 2025-26. Daily buy 100 CNY, same fees/semantics as the joint grid.

Outputs csi300_timing_backtest.csv (per strategy metrics + event counts) and
timing_events.csv with per-event attribution: forward 63-session sleeve return
after each sell (negative = avoided decline, positive = missed rebound) and the
re-entry completion status. A strategy that never trades is explicitly marked
UNTRIGGERED rather than validated.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.final_strategy import TakeProfitCfg, replay_csi300_combo
from fundkit.timing_v3 import SL1Cfg
from scripts.final_alloc_revision import load
from scripts.joint_grid_search import metrics_from_path

SL1_V4 = SL1Cfg(H=252, c=1, f=0.25, r=1, a=1.0)
START, END = "2019-01-02", "2026-12-11"
HORIZON = 63  # ~3 months of trading days for event attribution


def main():
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv \
        else ROOT / "reports/joint_grid"
    out.mkdir(parents=True, exist_ok=True)
    caps = pd.read_csv(ROOT / "reports/selection_parameter_v3/caps_asof.csv",
                       dtype={"code": str}).drop_duplicates("code").set_index("code")
    fee = float(pd.to_numeric(caps.loc["110020"].front_fee)) / 100.
    cap = float(pd.to_numeric(caps.loc["110020"].daily_cap))
    dly = pd.read_csv(ROOT / "data/factors/daily.csv")
    dly.date = pd.to_datetime(dly.date)
    cal = dly[dly.csi300_price_index.notna()].drop_duplicates("date") \
        .set_index("date").sort_index().index
    cal = cal[(cal >= START) & (cal <= END)]
    s = load("110020", ROOT / "data/all_funds/total_return")
    P = s.reindex(cal).to_numpy()
    from scripts.selection_v4_dynamic import V_SRC, factor_score
    fac = pd.read_csv(ROOT / "data/long_dca/factors_augmented.csv")
    score = np.asarray(factor_score(fac, *V_SRC["active_new"], cal), float)

    tp = TakeProfitCfg(fee_buy=fee, fee_redeem=.0005, cap=cap)
    strat = {
        "S0": replay_csi300_combo(cal, P, score, 100.,
                                  tp_cfg=TakeProfitCfg(score_threshold=-np.inf,
                                                       fee_buy=fee, cap=cap)),
        "S1": replay_csi300_combo(cal, P, score, 100., tp_cfg=tp),
        "S2": replay_csi300_combo(cal, P, score, 100., sl1_cfg=SL1_V4,
                                  settle_days=3, release_days=20, reinvest=True, rf_daily=pd.to_numeric(dly.drop_duplicates("date").set_index("date").risk_free_daily, errors="coerce").reindex(cal).to_numpy(), execution_cfg=tp),
        "S3": replay_csi300_combo(cal, P, score, 100., tp_cfg=tp, sl1_cfg=SL1_V4,
                                  settle_days=3, release_days=20, reinvest=True, rf_daily=pd.to_numeric(dly.drop_duplicates("date").set_index("date").risk_free_daily, errors="coerce").reindex(cal).to_numpy(), execution_cfg=tp),
    }
    rows = []
    for name, r in strat.items():
        m = metrics_from_path(r["wealth"], cal, 100.)
        n_tp = sum(1 for e in r["events"] if e["kind"] == "TP_SELL")
        n_sl = sum(1 for e in r["events"] if e["kind"] == "SL_SELL")
        rows.append({"strategy": name, **m,
                     "invested": r["invested"], "n_tp": n_tp, "n_sl": n_sl,
                     "n_recover": sum(1 for e in r["events"] if e["kind"] == "SL_RECOVER"),
                     "status": "TRADED" if (n_tp + n_sl) else "UNTRIGGERED"})
    pd.DataFrame(rows).to_csv(out / "csi300_timing_backtest.csv", index=False)

    # per-event attribution vs S0: forward 63d price return after each sell
    ev_rows = []
    for name in ("S1", "S2", "S3"):
        for e in strat[name]["events"]:
            if e["kind"] not in ("TP_SELL", "SL_SELL"):
                continue
            i = int(np.searchsorted(cal, e["date"]))
            fwd = np.nan
            if i + HORIZON < len(P):
                fwd = float(P[i + HORIZON] / P[i] - 1)
            ev_rows.append({"strategy": name, "date": e["date"], "kind": e["kind"],
                            "amount": e["amount"], "gain": e.get("gain"),
                            "score": e.get("score"), "fwd_63d_return": fwd})
    pd.DataFrame(ev_rows).to_csv(out / "timing_events.csv", index=False)
    for r in rows:
        print(r["strategy"], f"TWR={r['twr']:.3%} MDD={r['mdd']:.3%} "
              f"Sortino={r['sortino']:.2f} tp={r['n_tp']} sl={r['n_sl']} {r['status']}")


if __name__ == "__main__":
    main()
