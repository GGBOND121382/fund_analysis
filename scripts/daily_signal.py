#!/usr/bin/env python3
"""Daily signal CLI for the CSI300 sleeve (S1/S3 rules) - advice only.

Reads the persistent sleeve state, yesterday's published NAV and valuation
score, advances the combined machine by one session and emits today's
recommended actions. Never executes trades. Idempotent: re-running for the
same date returns the cached advice without changing the state.

Usage:
  python3 scripts/daily_signal.py --state state/sleeve_110020.json [--date YYYY-MM-DD]

State file (created on first run) tracks: lots (qty/cost), cash, in-transit
redemptions, TP lock/re-entry schedule, SL stop/recovery counters, release
schedule, price history (252+1 sessions), last advice. Holdings inputs are
reconciled from the state itself; on first run, seed holdings/cost with
--init-qty/--init-cost (default 0).
Outputs JSON advice to stdout and persists it alongside the state file.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fundkit.final_strategy import (TakeProfitCfg, combo_initial_state,
                                    combo_step)
from fundkit.timing_v3 import SL1Cfg

SL1_V4 = SL1Cfg(H=252, c=1, f=0.25, r=1, a=1.0)


def latest_inputs(date):
    """Latest published 110020 NAV (today/yesterday) and ERP score (yesterday)
    from the local caches. Today/yesterday are the last two calendar rows on
    or before `date` on the CSI300 trading calendar."""
    dly = pd.read_csv(ROOT / "data/factors/daily.csv")
    dly.date = pd.to_datetime(dly.date)
    cal = dly[dly.csi300_price_index.notna()].drop_duplicates("date") \
        .set_index("date").sort_index().index
    cal = cal[cal <= date]
    if len(cal) < 2:
        raise SystemExit(f"not enough calendar data on/before {date}")
    t = pd.read_csv(ROOT / "data/all_funds/total_return/110020.csv")
    s = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                  index=pd.DatetimeIndex(pd.to_datetime(t.date)))
    s = s[(s > 0) & np.isfinite(s)].sort_index().groupby(level=0).last()
    from scripts.selection_v4_dynamic import V_SRC, factor_score
    fac = pd.read_csv(ROOT / "data/long_dca/factors_augmented.csv")
    score = factor_score(fac, *V_SRC["active_new"], cal)
    i = len(cal) - 1
    return cal[i], float(s.reindex(cal).iloc[i]), float(s.reindex(cal).iloc[i - 1]), \
        float(score[i - 1]) if np.isfinite(score[i - 1]) else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--date", type=str, default=None,
                   help="signal date (default: latest calendar day in cache)")
    p.add_argument("--daily", type=float, default=100.)
    p.add_argument("--init-qty", type=float, default=0.)
    p.add_argument("--init-cost", type=float, default=0.)
    p.add_argument("--cap", type=float, default=None)
    p.add_argument("--research-only", action="store_true", help="S0 shadow replay only; not real holdings")
    a = p.parse_args()
    if not a.research_only:
        raise SystemExit("V8: trading advice blocked pending validation and real fill reconciliation")

    if a.state.exists():
        st = json.loads(a.state.read_text())
        if st.get("mode") != "V8_S0_SHADOW":
            raise SystemExit("Use a new shadow state file; V7 simulated holdings are not actual fills.")
    else:
        st = combo_initial_state()
        st["mode"] = "V8_S0_SHADOW"
        if a.init_qty > 0:
            st["lots"] = [[a.init_qty, a.init_cost]]
    date = a.date
    if date is None:
        d, *_ = latest_inputs(pd.Timestamp.today().normalize())
        date = str(d.date())
    if st.get("date") == date and "_last_advice" in st:
        print(json.dumps(st["_last_advice"], ensure_ascii=False, indent=2))
        return
    d, P_i, P_j, score_j = latest_inputs(pd.Timestamp(date))
    if str(d.date()) != date:
        raise SystemExit(f"{date} is not a CSI300 trading day (last: {d.date()})")
    caps = pd.read_csv(ROOT / "reports/selection_parameter_v3/caps_asof.csv",
                       dtype={"code": str}).drop_duplicates("code").set_index("code")
    fee = float(pd.to_numeric(caps.loc["110020"].front_fee)) / 100.
    cap = a.cap if a.cap is not None else float(pd.to_numeric(caps.loc["110020"].daily_cap))
    # final executable rule is S2 (SL1 stop only; S1 demoted to warning-only)
    tp = TakeProfitCfg(fee_buy=fee, fee_redeem=.0005, cap=cap)
    adv, st = combo_step(st, d, P_i, P_j, score_j, a.daily, tp_cfg=None,
                         sl1_cfg=None, execution_cfg=tp)
    adv["status"] = "RESEARCH_ONLY_S0"
    # valuation extreme is a manual-review warning, not a trade trigger
    qty = sum(q for q, _ in st["lots"])
    cost = sum(c for _, c in st["lots"])
    if cost > 0 and np.isfinite(score_j) and np.isfinite(P_j):
        gain = qty * P_j / cost - 1.
        if score_j <= tp.score_threshold and gain >= tp.gain_min:
            adv["valuation_warning"] = (
                f"ERP score {score_j:.2f} <= {tp.score_threshold} with gain "
                f"{gain:.1%}: extreme valuation, manual review suggested "
                f"(no automatic action; S1 demoted by joint-grid decision)")
    st["_last_advice"] = adv
    a.state.parent.mkdir(parents=True, exist_ok=True)
    a.state.write_text(json.dumps(st, ensure_ascii=False, indent=2))
    print(json.dumps(adv, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
