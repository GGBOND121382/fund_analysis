"""Minimal sanity tests for selection v3 building blocks."""
import unittest
import numpy as np
import pandas as pd

from fundkit.selection_v3 import WEIGHTS8, FUSION3, classify_v3, eligibility, percentile, score_cohort
from fundkit.selection_v3_features import FundArrays, metrics_at
from fundkit.timing_v3 import AssetCfg, SL1Cfg, TP2Cfg, simulate


class TestSelectionV3(unittest.TestCase):
    def test_weights_sum(self):
        for w in WEIGHTS8.values():
            self.assertAlmostEqual(sum(w), 1.0)
        for f in FUSION3.values():
            self.assertAlmostEqual(sum(f), 1.0)

    def test_classify(self):
        self.assertEqual(classify_v3("南方中债0-2年国开行债券指数A", "指数型-固收")[0], "短期政金债")
        self.assertEqual(classify_v3("某某可转债债券A", "债券型-长债")[0], "可转债")
        self.assertEqual(classify_v3("某某纳斯达克100(QDII)A", "指数型-海外股票")[0], "QDII权益")
        self.assertEqual(eligibility("某某定开债券A", "债券型-长债")[0], False)
        self.assertEqual(eligibility("某某ETF", "指数型-股票")[0], False)
        self.assertEqual(eligibility("某某ETF联接A", "指数型-股票")[0], True)

    def test_metrics_no_fill(self):
        days = pd.date_range("2020-01-01", periods=600, freq="B")
        fa = FundArrays(days, np.linspace(1, 1.5, 600))
        cal = days.to_numpy().astype("datetime64[D]").astype(np.int64)
        rf = pd.Series(0.001, index=pd.period_range("2019-01", "2023-01", freq="M"))
        m = metrics_at(fa, pd.Timestamp("2021-06-01"), "1y", cal, rf)
        self.assertEqual(m["status"], "OK")
        self.assertGreater(m["R"], 0)
        # insufficient history -> no fabrication
        m2 = metrics_at(fa, pd.Timestamp("2020-02-01"), "5y", cal, rf)
        self.assertIn(m2["status"], ("NO_DATA", "SHORT_HISTORY"))


class TestTimingV3(unittest.TestCase):
    def test_baseline_no_events(self):
        days = pd.date_range("2020-01-01", periods=300, freq="B")
        P = np.linspace(1, 1.2, 300)
        r = simulate(days, P, AssetCfg(code="x", buy_daily=10.))
        self.assertEqual(len(r["events"]), 0)
        self.assertAlmostEqual(r["wealth"][-1], 10 * 300 * (1 - .0005) * 1.2 / 1.0, delta=10 * 300 * .15)

    def test_sl1_triggers_and_recovers(self):
        days = pd.date_range("2020-01-01", periods=400, freq="B")
        P = np.r_[np.linspace(1, 1.2, 300), np.linspace(1.2, 0.9, 60), np.linspace(0.9, 1.1, 40)]
        cfg = AssetCfg(code="x", buy_daily=10., sl1=SL1Cfg(H=63, c=1, f=.5, r=3))
        r = simulate(days, P, cfg)
        kinds = [e[1] for e in r["events"]]
        self.assertIn("SL_SELL", kinds)
        self.assertIn("SL_RECOVER", kinds)

    def test_leading_nan_no_future_leak(self):
        # fund starts trading at day 50: no order may execute before that,
        # the withheld money must stay in cash (wealth conservation).
        days = pd.date_range("2020-01-01", periods=300, freq="B")
        P = np.full(300, np.nan); P[50:] = np.linspace(1, 1.1, 250)
        r = simulate(days, P, AssetCfg(code="x", buy_daily=10.))
        # skipped buys accumulate as sleeve cash; no position before day 50
        self.assertTrue(np.allclose(r["cash"][:50], 10 * np.arange(1, 51)))
        self.assertTrue(np.allclose(r["wealth"][:50], r["cash"][:50]))
        # 50 skipped buys (500) in cash + 250 executed buys valued at final price
        qty = sum(10 * (1 - .0005) / p for p in P[50:])
        expect = 50 * 10 + qty * P[-1]
        self.assertAlmostEqual(r["wealth"][-1], expect, delta=1.)
        self.assertEqual(len(r["events"]), 0)

    def test_mid_series_nan_skips_buy_keeps_cash(self):
        days = pd.date_range("2020-01-01", periods=200, freq="B")
        P = np.linspace(1, 1.0, 200); P[100] = np.nan   # one non-trading day
        r = simulate(days, P, AssetCfg(code="x", buy_daily=10.))
        # 199 executed buys + 10 kept in cash; total invested accounted for
        self.assertAlmostEqual(r["wealth"][-1] + 199 * 10 * .0005, 200 * 10., delta=1.)

    def test_sl2_with_leading_nan(self):
        # nanmax guard: SL2 logic must not be silently disabled by leading NaN
        days = pd.date_range("2020-01-01", periods=300, freq="B")
        P = np.r_[np.full(20, np.nan), np.linspace(1, 1.3, 200), np.linspace(1.3, 0.8, 80)]
        from fundkit.timing_v3 import SL2Cfg
        cfg = AssetCfg(code="x", buy_daily=10., sl2=SL2Cfg(k=None, d_fixed=.1, c=1, f=.5, r=3))
        r = simulate(days, P, cfg)
        kinds = [e[1] for e in r["events"]]
        self.assertIn("SL_SELL", kinds)

    def test_tp_reentry_redeploys_proceeds(self):
        # after a TP2 sell settles, proceeds must be spread back in over K days
        days = pd.date_range("2020-01-01", periods=400, freq="B")
        P = np.r_[np.linspace(1, 1.3, 200), np.linspace(1.3, 1.15, 100), np.linspace(1.15, 1.3, 100)]
        base = simulate(days, P, AssetCfg(code="x", buy_daily=10.,
                        tp2=TP2Cfg(g0=.1, d=.1, f=.5, trend_confirm=False)))
        re = simulate(days, P, AssetCfg(code="x", buy_daily=10.,
                      tp2=TP2Cfg(g0=.1, d=.1, f=.5, trend_confirm=False), tp_reentry_days=10))
        n_tp = lambda r: sum(1 for e in r["events"] if "TP" in e[1])
        self.assertEqual(n_tp(base), n_tp(re))
        self.assertGreater(n_tp(re), 0)
        # re-entry keeps less idle cash at the end
        self.assertLess(re["cash"][-1], base["cash"][-1])
        # proceeds fully redeployed: no residual idle cash from the TP sell
        self.assertLess(re["cash"][-1], 1.0)


if __name__ == "__main__":
    unittest.main()
