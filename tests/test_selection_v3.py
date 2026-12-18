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

    def test_tp2_does_not_rearm_during_same_drawdown(self):
        days = pd.date_range("2020-01-01", periods=206, freq="B")
        P = np.r_[np.linspace(1.0, 4.0, 201), [3.8, 3.6, 3.4, 3.2, 3.0]]
        cfg = AssetCfg(code="x", buy_daily=10.,
                       tp2=TP2Cfg(g0=.1, d=.05, f=.25, trend_confirm=False))
        r = simulate(days, P, cfg)
        sells = [e for e in r["events"] if e[1] == "TP_SELL_TP2"]
        self.assertEqual(len(sells), 1)

    def test_tp2_rearms_after_a_new_high(self):
        days = pd.date_range("2020-01-01", periods=206, freq="B")
        P = np.r_[np.linspace(1.0, 4.0, 201), [3.8, 3.6, 4.1, 3.89, 3.88]]
        cfg = AssetCfg(code="x", buy_daily=10.,
                       tp2=TP2Cfg(g0=.1, d=.05, f=.25, trend_confirm=False))
        r = simulate(days, P, cfg)
        sells = [e for e in r["events"] if e[1] == "TP_SELL_TP2"]
        self.assertEqual(len(sells), 2)

    def test_tp2_rearms_after_nonprofit_to_profit_transition(self):
        # Buy only during the initial rise. Freezing contributions during the
        # drawdown makes the loss -> profit transition observable rather than
        # letting repeated low-price purchases continuously lower cost basis.
        P = np.r_[np.linspace(1.0, 4.0, 201), [3.8],
                  np.linspace(3.8, .5, 200), np.full(500, .5),
                  [3.5, 3.2, 3.0]]
        days = pd.date_range("2020-01-01", periods=len(P), freq="B")
        buys = np.r_[np.full(201, 10.), np.zeros(len(P) - 201)]
        cfg = AssetCfg(code="x", buy_daily=buys,
                       tp2=TP2Cfg(g0=.1, d=.05, f=.25, trend_confirm=False))
        r = simulate(days, P, cfg)
        sells = [e for e in r["events"] if e[1] == "TP_SELL_TP2"]
        self.assertEqual(len(sells), 2)
        # The second cycle starts below the first cycle's 4.0 peak, so this
        # second sale must have been enabled by the full loss-to-profit transition.
        self.assertGreater(sells[1][0], 700)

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
        # proceeds fully redeployed; V8 semantics leave only the deferred
        # sell-day daily amounts idle (no same-day buy on a sell day)
        n_sell_days = len({e[0] for e in re["events"] if "SELL" in e[1]})
        self.assertAlmostEqual(re["cash"][-1], n_sell_days * 10., places=6)


if __name__ == "__main__":
    unittest.main()


class TestPortfolioV4Flow(unittest.TestCase):
    def _mk(self, **kw):
        from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
        days = pd.date_range("2024-01-01", periods=400, freq="B")
        # bond leg: flat; equity leg: rises, crashes 30%, recovers
        Peq = np.r_[np.linspace(1, 1.4, 200), np.linspace(1.4, 0.98, 100), np.linspace(0.98, 1.6, 100)]
        Pbd = np.linspace(1, 1.05, 400)
        legs = [FundLeg(code="EQ", daily=50., sleeve="active_new", group="china"),
                FundLeg(code="BD", daily=50., sleeve="policy_new", group="bond")]
        P = {"EQ": Peq, "BD": Pbd}
        cfg = PortfolioCfg(legs=legs, budget=100., **kw)
        return replay_portfolio(days, P, cfg), days

    def test_flow_redirects_and_recovers(self):
        (s, frame, _), days = self._mk(risk_mode="flow", risk_dd=.05)
        # risk triggered at some point (equity crash causes >5% portfolio dd)
        self.assertGreater(int(frame.risk_level.sum()), 0)
        # during risk-on days, equity leg receives nothing, bond gets all
        on = frame.risk_level == 1
        self.assertTrue((frame.loc[on, "buy_EQ"].fillna(0) == 0).all())
        self.assertTrue((frame.loc[on, "buy_BD"].fillna(0) >= 100 - 1e-9).any())
        # recovers by the end (equity rebound pulls dd below threshold/2)
        self.assertEqual(int(frame.risk_level.iloc[-1]), 0)

    def test_flow_off_by_default(self):
        (s, frame, _), _ = self._mk()
        self.assertEqual(int(frame.risk_level.sum()), 0)

    def test_rebalance_waterfill_at_lambda0(self):
        # rebalance=True must trigger waterfill even with dynamic_lambda=0
        from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
        days = pd.date_range("2024-01-01", periods=300, freq="B")
        Peq = np.linspace(1, 1.6, 300)   # equity outgrows -> waterfill should underweight it
        Pbd = np.linspace(1, 1.02, 300)
        legs = [FundLeg(code="EQ", daily=50., sleeve="active_new", group="china"),
                FundLeg(code="BD", daily=50., sleeve="policy_new", group="bond")]
        P = {"EQ": Peq, "BD": Pbd}
        scores = {"active_new": np.zeros(300), "policy_new": np.zeros(300)}
        w = {"active_new": .5, "policy_new": .5}
        _, f0, _ = replay_portfolio(days, P, PortfolioCfg(legs=legs, budget=100.))
        _, f1, _ = replay_portfolio(days, P, PortfolioCfg(
            legs=legs, budget=100., dynamic_lambda=0., rebalance=True,
            dyn_weights=w, dyn_scores=scores))
        # waterfill directs more to the lagging bond sleeve than static 50/50
        self.assertGreater(f1.buy_BD.sum(), f0.buy_BD.sum())
        self.assertLess(f1.buy_EQ.sum(), f0.buy_EQ.sum())

    def test_fee_map_overrides_default(self):
        from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
        days = pd.date_range("2024-01-01", periods=100, freq="B")
        P = {"EQ": np.linspace(1, 1.1, 100), "BD": np.linspace(1, 1.01, 100)}
        legs = [FundLeg(code="EQ", daily=50., sleeve="active_new", group="china"),
                FundLeg(code="BD", daily=50., sleeve="policy_new", group="bond")]
        s0, _, _ = replay_portfolio(days, P, PortfolioCfg(legs=legs, budget=100.))
        s1, _, _ = replay_portfolio(days, P, PortfolioCfg(
            legs=legs, budget=100., fee_map={"EQ": .0015, "BD": .0}))
        # higher equity fee, zero bond fee -> different final wealth
        self.assertNotAlmostEqual(s0["final"], s1["final"], places=4)
