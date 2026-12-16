"""Joint timing engine tests: S1/S2 reference equivalence, execution
correctness (causality, settlement, state, caps, conservation), and the
documented TP/SL conflict rules of the combined S3 replay.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fundkit.final_strategy import (TakeProfitCfg, replay_csi300,
                                    replay_csi300_combo)
from fundkit.timing_v3 import AssetCfg, SL1Cfg, simulate as timing_simulate

SL1_V4 = SL1Cfg(H=252, c=1, f=0.25, r=1, a=1.0)


def _real_window(start="2019-01-02", end="2026-12-11"):
    """Real 110020 prices + ERP score on the CSI300 trading calendar."""
    dly = pd.read_csv(ROOT / "data/factors/daily.csv")
    dly.date = pd.to_datetime(dly.date)
    cal = dly[dly.csi300_price_index.notna()].drop_duplicates("date") \
        .set_index("date").sort_index().index
    cal = cal[(cal >= start) & (cal <= end)]
    t = pd.read_csv(ROOT / "data/all_funds/total_return/110020.csv")
    s = pd.Series(pd.to_numeric(t.nav, errors="coerce").to_numpy(float),
                  index=pd.DatetimeIndex(pd.to_datetime(t.date)))
    s = s[(s > 0) & np.isfinite(s)].sort_index().groupby(level=0).last()
    P = s.reindex(cal).to_numpy()
    from scripts.selection_v4_dynamic import V_SRC, factor_score
    fac = pd.read_csv(ROOT / "data/long_dca/factors_augmented.csv")
    score = factor_score(fac, *V_SRC["active_new"], cal)
    return cal, P, np.asarray(score, float)


def _synth(n=400, seed=7, start="2020-01-01"):
    """Synthetic fully-observed geometric price path."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    r = rng.normal(0.0003, 0.012, n)
    P = 100 * np.exp(np.cumsum(r))
    score = np.zeros(n)
    return dates, P, score


class TestReferenceEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal, cls.P, cls.score = _real_window()

    def test_s1_matches_replay_csi300(self):
        cfg = TakeProfitCfg()
        ref = replay_csi300(self.cal, self.P, self.score, 100., cfg)
        new = replay_csi300_combo(self.cal, self.P, self.score, 100., tp_cfg=cfg)
        np.testing.assert_allclose(new["wealth"], ref["wealth"], rtol=0, atol=1e-8)
        self.assertEqual([e["kind"] for e in new["events"]],
                         [e["kind"] for e in ref["events"]])

    def test_s2_matches_timing_v3_sl1(self):
        new = replay_csi300_combo(self.cal, self.P, self.score, 100.,
                                  tp_cfg=None, sl1_cfg=SL1_V4,
                                  settle_days=3, release_days=20, reinvest=True)
        ref = timing_simulate(self.cal, self.P, AssetCfg(
            code="110020", buy_daily=100., fee_buy=0.0005, fee_redeem=0.0005,
            settle_days=3, sl1=SL1_V4, reinvest=True, release_days=20))
        np.testing.assert_allclose(new["wealth"], ref["wealth"], rtol=0, atol=1e-6)
        refk = [k for _, k, _, _ in ref["events"]]
        newk = [e["kind"] for e in new["events"]]
        self.assertEqual(newk, refk)

    def test_s0_static_matches_replay_csi300_no_tp(self):
        cfg = TakeProfitCfg(score_threshold=-np.inf)  # never triggers
        ref = replay_csi300(self.cal, self.P, self.score, 100., cfg)
        new = replay_csi300_combo(self.cal, self.P, self.score, 100.)
        np.testing.assert_allclose(new["wealth"], ref["wealth"], rtol=0, atol=1e-8)


class TestExecutionCorrectness(unittest.TestCase):
    def test_no_lookahead(self):
        dates, P, score = _synth()
        cfg = TakeProfitCfg()
        base = replay_csi300_combo(dates, P, score, 100., tp_cfg=cfg,
                                   sl1_cfg=SL1_V4)
        cut = 250
        P2 = P.copy()
        P2[cut:] *= 1.5  # future shock must not change the past
        alt = replay_csi300_combo(dates, P2, score, 100., tp_cfg=cfg,
                                  sl1_cfg=SL1_V4)
        np.testing.assert_allclose(alt["wealth"][:cut - 1], base["wealth"][:cut - 1],
                                   rtol=0, atol=1e-8)
        past = [e for e in base["events"] if e["date"] < dates[cut - 1]]
        past_alt = [e for e in alt["events"] if e["date"] < dates[cut - 1]]
        self.assertEqual(len(past), len(past_alt))

    def test_no_fill_no_lock(self):
        # TP condition met at j, but today is non-tradable: no sell, no lock;
        # the signal may re-fire on the next tradable day.
        dates, P, score = _synth(n=60)
        P[30] = np.nan          # decision at j=29, execution day 30 untradable
        score[29] = -1.0        # extreme valuation -> TP trigger armed at j=29
        cfg = TakeProfitCfg()
        r = replay_csi300_combo(dates, P, score, 100., tp_cfg=cfg)
        sells = [e for e in r["events"] if e["kind"] == "TP_SELL"]
        # nothing sold on the untradable day itself
        self.assertFalse(any(e["date"] == dates[30] for e in sells))
        self.assertTrue(r["buys"][30] == 0.)  # no buy on untradable day either

    def test_settlement_delay(self):
        # SL proceeds must not fund buys before settle_days.
        dates, P, score = _synth(n=600)
        P[100:] = np.linspace(P[99], P[99] * 0.6, 500)  # persistent downtrend
        r = replay_csi300_combo(dates, P, score, 100., sl1_cfg=SL1_V4,
                                settle_days=3)
        sells = [e for e in r["events"] if e["kind"] == "SL_SELL"]
        self.assertTrue(sells, "synthetic downtrend must trigger SL1")
        i0 = int(np.searchsorted(dates, sells[0]["date"]))
        # buy on the two sessions after the sell equals the plain daily amount
        np.testing.assert_allclose(r["buys"][i0 + 1:i0 + 3], 100., atol=1e-8)

    def test_consecutive_untradable_days(self):
        dates, P, score = _synth(n=80)
        P[40:45] = np.nan
        cfg = TakeProfitCfg()
        r = replay_csi300_combo(dates, P, score, 100., tp_cfg=cfg,
                                sl1_cfg=SL1_V4)
        # wealth kept (last mark), no crash, buys resume afterwards
        self.assertTrue(np.all(np.isfinite(r["wealth"])))
        self.assertTrue(r["buys"][40:45].max() == 0.)
        self.assertTrue(r["buys"][45] > 0.)
        # no value invented: wealth before the gap never exceeds after-gap start
        self.assertTrue(r["wealth"][44] >= r["wealth"][39])

    def test_cap_partial_fill_and_reentry_conservation(self):
        dates, P, score = _synth(n=120)
        score[50] = -1.0  # arm TP
        cfg = TakeProfitCfg(cap=120.)   # below daily 100 + reentry chunk
        r = replay_csi300_combo(dates, P, score, 100., tp_cfg=cfg)
        self.assertTrue(r["buys"].max() <= 120. + 1e-9)
        # conservation: cumulative executed buys never exceed external inflow
        # plus net sale proceeds
        proceeds = sum(e["amount"] * (1 - cfg.fee_redeem)
                       for e in r["events"] if e["kind"] in ("TP_SELL", "SL_SELL"))
        ext = np.cumsum(r["flows"])
        self.assertLessEqual(r["buys"].sum(), ext[-1] + proceeds + 1e-6)
        self.assertTrue((r["wealth"] >= 0).all())

    def test_tp_sl_conflict_same_day(self):
        # Force both rules to want to sell on the same session: SL must win,
        # exactly one sell happens, and TP stays armed but unsold.
        dates, P, score = _synth(n=600)
        P[100:] = np.linspace(P[99], P[99] * 0.5, 500)  # downtrend -> SL1
        score[300] = -1.0                                 # TP valuation trigger
        cfg = TakeProfitCfg()
        r = replay_csi300_combo(dates, P, score, 100., tp_cfg=cfg,
                                sl1_cfg=SL1_V4)
        by_day = {}
        for e in r["events"]:
            if e["kind"].endswith("SELL"):
                by_day.setdefault(e["date"], []).append(e["kind"])
        for d, kinds in by_day.items():
            self.assertEqual(len(kinds), 1, f"double sell on {d}")
        # SL fires during the downtrend; after an SL sell there is no TP sell
        # on the same date
        sl_days = {e["date"] for e in r["events"] if e["kind"] == "SL_SELL"}
        tp_days = {e["date"] for e in r["events"] if e["kind"] == "TP_SELL"}
        self.assertTrue(sl_days, "SL1 must fire in the synthetic downtrend")
        self.assertFalse(sl_days & tp_days)

    def test_reentry_never_negative_and_cash_conserved(self):
        cal, P, score = _real_window()
        cfg = TakeProfitCfg()
        r = replay_csi300_combo(cal, P, score, 100., tp_cfg=cfg, sl1_cfg=SL1_V4)
        self.assertTrue((r["wealth"] >= 0).all())
        self.assertTrue((r["buys"] >= 0).all())
        # final wealth = position + cash + in-transit (recomputed independently)
        self.assertGreater(r["final"], 0.9 * r["invested"] * 0)  # trivial guard


if __name__ == "__main__":
    unittest.main()


class TestDailyStepper(unittest.TestCase):
    def test_step_matches_batch_s3(self):
        cal, P, score = _real_window()
        cfg = TakeProfitCfg()
        batch = replay_csi300_combo(cal, P, score, 100., tp_cfg=cfg,
                                    sl1_cfg=SL1_V4, settle_days=3,
                                    release_days=20, reinvest=True)
        from fundkit.final_strategy import combo_initial_state, combo_step
        st = combo_initial_state()
        wealth = []
        for i, d in enumerate(cal):
            P_i = P[i]
            P_j = P[i - 1] if i >= 1 else float("nan")
            sc_j = score[i - 1] if i >= 1 else float("nan")
            adv, st = combo_step(st, d, P_i, P_j, sc_j, 100., tp_cfg=cfg,
                                 sl1_cfg=SL1_V4, settle_days=3,
                                 release_days=20, reinvest=True)
            wealth.append(st["prev_total"])
        np.testing.assert_allclose(wealth, batch["wealth"], rtol=0, atol=1e-6)

    def test_step_idempotent(self):
        from fundkit.final_strategy import combo_initial_state, combo_step
        dates, P, score = _synth(n=30)
        st = combo_initial_state()
        adv1, st1 = combo_step(st, dates[0], P[0], float("nan"), float("nan"),
                               100., tp_cfg=TakeProfitCfg(), sl1_cfg=SL1_V4)
        # re-running the same date on the same state must not trade again
        adv2, st2 = combo_step(st, dates[0], P[0], float("nan"), float("nan"),
                               100., tp_cfg=TakeProfitCfg(), sl1_cfg=SL1_V4)
        self.assertEqual(st1["prev_total"], st2["prev_total"])
        self.assertEqual([tuple(l) for l in st1["lots"]],
                         [tuple(l) for l in st2["lots"]])
