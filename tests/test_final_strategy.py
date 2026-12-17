import unittest
import numpy as np
import pandas as pd
from fundkit.final_strategy import (TakeProfitCfg, replay_csi300, summarize,
                                    FINAL_PLAN, FIXED305, NEW_MONEY)


class TestFinalStrategy(unittest.TestCase):
    def test_plan_amounts(self):
        self.assertAlmostEqual(sum(FIXED305.values()), 305.)
        self.assertAlmostEqual(sum(NEW_MONEY.values()), 1195.)
        self.assertAlmostEqual(sum(FINAL_PLAN.values()), 1500.)
        # V8: executable sleeve is static S0; S2 (V4 SL1) is research-only
        # until revalidated. SL1 params are kept as frozen research constants.
        from fundkit.final_strategy import CSI300_STRATEGY, SL1_V4
        self.assertEqual(CSI300_STRATEGY, "S0")
        self.assertEqual((SL1_V4.H, SL1_V4.c, SL1_V4.f, SL1_V4.r, SL1_V4.a),
                         (252, 1, 0.25, 1, 1.0))
        self.assertEqual(len(set(FINAL_PLAN)), len(FINAL_PLAN))

    def test_no_trigger_without_gain_or_score(self):
        t = pd.date_range("2024-01-01", periods=100, freq="B")
        P = np.linspace(1., 1.5, 100)          # strong gains
        r1 = replay_csi300(t, P, np.full(100, 0.5), 100.)     # score cheap: no TP
        self.assertEqual(len(r1["events"]), 0)
        r2 = replay_csi300(t, np.linspace(1., 0.9, 100), np.full(100, -0.9), 100.)  # no gain
        self.assertEqual(len(r2["events"]), 0)

    def test_trigger_and_reentry(self):
        t = pd.date_range("2024-01-01", periods=120, freq="B")
        P = np.r_[np.linspace(1., 2., 60), np.full(60, 2.)]
        sc = np.r_[np.full(40, 0.), np.full(80, -0.9)]
        cfg = TakeProfitCfg(fee_buy=0., fee_redeem=0., sell_frac=.25, reentry_days=10)
        r = replay_csi300(t, P, sc, 100., cfg)
        sells = [e for e in r["events"] if e["kind"] == "TP_SELL"]
        self.assertEqual(len(sells), 1)            # locked after first sell
        self.assertAlmostEqual(sells[0]["amount"], .25 * (100 * 40 / np.linspace(1., 2., 60)[39:40].mean()), delta=2000)
        # with zero fees and flat post-sell prices, wealth only grows by inflows
        w = r["wealth"]
        self.assertTrue(np.allclose(np.diff(w[-30:]), 100.))
        self.assertEqual(r["invested"], 100 * 120)

    def test_rearm_hysteresis(self):
        t = pd.date_range("2024-01-01", periods=200, freq="B")
        P = np.r_[np.linspace(1., 2., 50), np.full(150, 2.)]
        sc = np.r_[np.full(30, 0.), np.full(20, -0.9), np.full(20, 0.), np.full(130, -0.9)]
        cfg = TakeProfitCfg(fee_buy=0., fee_redeem=0.)
        r = replay_csi300(t, P, sc, 100., cfg)
        # first episode sells once; re-arms when score back to 0; second episode sells again
        self.assertEqual(len(r["events"]), 2)

    def test_no_lookahead(self):
        t = pd.date_range("2024-01-01", periods=100, freq="B")
        P = np.r_[np.linspace(1., 2., 50), np.full(50, 2.)]
        sc = np.r_[np.full(40, 0.), np.full(60, -0.9)]
        cfg = TakeProfitCfg(fee_buy=0., fee_redeem=0.)
        a = replay_csi300(t, P, sc, 100., cfg)
        sc2 = sc.copy(); sc2[80:] = 1.            # future score change
        b = replay_csi300(t, P, sc2, 100., cfg)
        self.assertEqual([e["date"] for e in a["events"]][:1], [e["date"] for e in b["events"]][:1])
        self.assertTrue(np.allclose(a["wealth"][:60], b["wealth"][:60]))

    def test_fee_conservation(self):
        t = pd.date_range("2024-01-01", periods=100, freq="B")
        P = np.r_[np.linspace(1., 2., 50), np.full(50, 2.)]
        sc = np.r_[np.full(40, 0.), np.full(60, -0.9)]
        r_fee = replay_csi300(t, P, sc, 100., TakeProfitCfg(fee_buy=.001, fee_redeem=.001))
        r_free = replay_csi300(t, P, sc, 100., TakeProfitCfg(fee_buy=0., fee_redeem=0.))
        self.assertLess(r_fee["final"], r_free["final"])

    def test_nan_nav_keeps_cash(self):
        t = pd.date_range("2024-01-01", periods=50, freq="B")
        P = np.ones(50); P[10:15] = np.nan
        r = replay_csi300(t, P, np.full(50, 0.5), 100., TakeProfitCfg(fee_buy=0., fee_redeem=0.))
        # during NaN window no execution: wealth grows only by the daily inflow (held as cash)
        self.assertTrue(np.allclose(np.diff(r["wealth"][10:15]), 100., atol=1e-9))
        self.assertGreater(r["wealth"][-1], 100 * 50 * .99)


if __name__ == "__main__":
    unittest.main()
