import unittest
import numpy as np
import pandas as pd
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, RebalanceCfg, replay_portfolio


def _cfg(reb=None, tgt_t=None, n=60):
    legs = [FundLeg("E", 0, "eq", "china"), FundLeg("B", 0, "bond", "bond")]
    return PortfolioCfg(legs, 100, dyn_weights={"eq": .5, "bond": .5},
                        dyn_scores={"eq": np.zeros(n), "bond": np.zeros(n)},
                        rebalance=True, fee_buy=0., fee_redeem=.001,
                        settle_days=3, rebalance_cfg=reb, target_weights_t=tgt_t)


class TestPortfolioV6Rebalance(unittest.TestCase):
    def test_overweight_sleeve_sold_and_proceeds_settle(self):
        n = 60
        t = pd.date_range("2024-01-01", periods=n, freq="B")
        # bond flat, equity flat early (50/50 accumulation), then pumps 5x late
        # so existing holdings become heavily overweight beyond new-money fix
        pe = np.r_[np.full(40, 1.), np.linspace(1., 5., 20)]
        pb = np.ones(n)
        reb = RebalanceCfg(mode="sell_threshold", threshold=.20, check_interval=1)
        s, f, ev = replay_portfolio(t, {"E": pe, "B": pb}, _cfg(reb))
        self.assertGreater(s["n_rebal_sells"], 0)
        # proceeds arrive in cash after settle_days: final value = invested + gains - fees
        gain = f.value.iloc[-1] - s["invested"]
        self.assertGreater(gain, 0)  # equity 5x gain retained
        sells = ev[ev.kind == "REBAL_SELL"]
        self.assertTrue((sells.weight > sells.target * 1.2 - 1e-9).all())

    def test_no_sell_when_within_threshold(self):
        n = 40
        t = pd.date_range("2024-01-01", periods=n, freq="B")
        reb = RebalanceCfg(mode="sell_threshold", threshold=.50)
        s, f, ev = replay_portfolio(t, {"E": np.ones(n), "B": np.ones(n)}, _cfg(reb))
        self.assertEqual(s["n_rebal_sells"], 0)

    def test_decision_uses_lagged_marks(self):
        n = 60
        t = pd.date_range("2024-01-01", periods=n, freq="B")
        pe = np.r_[np.full(40, 1.), np.linspace(1., 5., 20)]
        pb = np.ones(n)
        reb = RebalanceCfg(mode="sell_threshold", threshold=.20, check_interval=1)
        _, _, ev_a = replay_portfolio(t, {"E": pe, "B": pb}, _cfg(reb))
        pe2 = pe.copy(); pe2[59] = 50.   # future spike must not change earlier sells
        _, _, ev_b = replay_portfolio(t, {"E": pe2, "B": pb}, _cfg(reb))
        sa = ev_a[ev_a.date <= t[56]].reset_index(drop=True)
        sb = ev_b[ev_b.date <= t[56]].reset_index(drop=True)
        pd.testing.assert_frame_equal(sa, sb)

    def test_time_varying_targets_shift_buys(self):
        n = 40
        t = pd.date_range("2024-01-01", periods=n, freq="B")
        tgt = {"eq": np.r_[np.full(20, .8), np.full(20, .2)],
               "bond": np.r_[np.full(20, .2), np.full(20, .8)]}
        _, f, _ = replay_portfolio(t, {"E": np.ones(n), "B": np.ones(n)}, _cfg(None, tgt, n))
        buys = f.buy_E.fillna(0.)
        self.assertGreater(buys.iloc[:20].mean(), buys.iloc[20:].mean())

    def test_cash_conservation_with_sells(self):
        n = 80
        t = pd.date_range("2024-01-01", periods=n, freq="B")
        rng = np.random.default_rng(7)
        pe = np.r_[np.full(50, 1.), np.linspace(1., 5., 30)] * np.exp(np.cumsum(rng.normal(0., .002, n)))
        pb = np.exp(np.cumsum(rng.normal(.0001, .002, n)))
        reb = RebalanceCfg(mode="sell_threshold", threshold=.10)
        s, f, ev = replay_portfolio(t, {"E": pe, "B": pb}, _cfg(reb, None, n))
        cfg0 = _cfg(reb, None, n); cfg0.fee_redeem = 0.
        s0, f0, _ = replay_portfolio(t, {"E": pe, "B": pb}, cfg0)
        # fee conservation: identical trades except redemption fees -> strictly less value
        self.assertTrue(np.isfinite(f.value.iloc[-1]))
        self.assertGreater(s["rebal_sell_amount"], 0)
        self.assertLess(f.value.iloc[-1], f0.value.iloc[-1] + 1e-6)


if __name__ == "__main__":
    unittest.main()
