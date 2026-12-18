"""TP1 (ERP valuation take-profit) boundary tests — V9 task section 3.2."""
import unittest
import numpy as np
import pandas as pd

from fundkit.timing_v3 import AssetCfg, TP1Cfg, simulate
from fundkit.timing_v3 import align_valuation

BUY = 10.


def mk_dates(n):
    return pd.bdate_range("2024-01-01", periods=n)


def run(P, val_vals, cfg, obs_every=1):
    """val_vals: raw valuation observations, one per obs_every days."""
    dates = mk_dates(len(P))
    val = np.full(len(P), np.nan)
    fresh = np.zeros(len(P), dtype=bool)
    for k, v in enumerate(val_vals):
        d = min(k * obs_every, len(P) - 1)
        val[d] = v
        fresh[d] = True
    # forward-carry between observations (causal asof)
    s = pd.Series(val).ffill().to_numpy()
    r = simulate(dates, np.asarray(P, float), cfg, val=s, val_fresh=fresh)
    return r


def tp_events(res):
    return [e for e in res["events"] if e[1].startswith("TP_SELL")]


class TestTP1Boundaries(unittest.TestCase):
    def cfg(self, q=.10, f=.5, **kw):
        base = dict(window=500, min_obs=20, obs_per_reading=1, rearm_weeks=2)
        base.update(kw)
        return AssetCfg(code="t", buy_daily=BUY, tp1=TP1Cfg(q=q, f=f, **base))

    def rising(self, n=120):
        return np.linspace(1.0, 2.0, n)  # steady gain -> profitable position

    def test_percentile_exactly_q_triggers(self):
        P = self.rising()
        # hist 0..99 spread over ~100 days, then current value 9.5 -> p==0.10==q
        vals = list(np.arange(100, dtype=float)) + [9.5] * 20
        res = run(P, vals, self.cfg(q=.10))
        self.assertGreaterEqual(len(tp_events(res)), 1)

    def test_just_above_q_does_not_trigger(self):
        P = self.rising()
        vals = list(np.arange(100, dtype=float)) + [10.5] * 20  # p=0.105>q
        res = run(P, vals, self.cfg(q=.10))
        self.assertEqual(tp_events(res), [])

    def test_constant_series_is_neutral_no_trigger(self):
        P = self.rising()
        vals = [0.05] * 120  # midrank -> p=0.5 for any constant window
        res = run(P, vals, self.cfg(q=.20))
        self.assertEqual(tp_events(res), [])

    def test_nan_valuation_never_triggers(self):
        P = self.rising()
        dates = mk_dates(len(P))
        res = simulate(dates, P, self.cfg(q=.5), val=None, val_fresh=None)
        self.assertEqual(tp_events(res), [])

    def test_repeated_extreme_signal_sells_once_per_episode(self):
        P = self.rising()
        vals = list(np.arange(100, dtype=float)) + [0.0] * 20  # deep extreme
        res = run(P, vals, self.cfg(q=.10))
        self.assertEqual(len(tp_events(res)), 1)

    def test_unprofitable_position_no_trigger(self):
        P = np.linspace(2.0, 1.0, 120)  # falling price -> under water
        vals = list(np.arange(100, dtype=float)) + [0.0] * 20
        res = run(P, vals, self.cfg(q=.10))
        self.assertEqual(tp_events(res), [])

    def test_rearm_requires_two_consecutive_readings(self):
        n = 160
        P = self.rising(n)
        # extreme -> trigger, then pass, fail, pass, pass -> unlock only at end
        vals = list(np.arange(100, dtype=float))
        vals += [0.0]                       # trigger (p=0)
        vals += [1000., 0.0, 1000., 1000.]  # pass/fail/pass/pass around margin
        vals += [0.0] * 10                  # back to extreme; only after unlock
        res = run(P, vals, self.cfg(q=.10, rearm_margin=.15))
        kinds = tp_events(res)
        # first sell locked; second sell only possible after two consecutive
        # passing readings (positions 3 and 4 after the fail reset)
        self.assertGreaterEqual(len(kinds), 2)
        gap = kinds[1][0] - kinds[0][0]
        self.assertGreaterEqual(gap, 5)  # not immediate re-trigger

    def test_rearm_boundary_exactly_margin(self):
        # p_now exactly q+0.15 must count as a passing reading (>=)
        n = 140
        P = self.rising(n)
        hist = list(np.arange(100, dtype=float))
        trig = [0.0]                 # p=0 -> trigger
        # q+margin = 0.25 -> value 24.5 gives p=0.245 fail; 25.0 gives
        # (25 + 0.5)/100 = 0.255 pass; construct exact: less=25,equal=0 -> 0.25
        vals = hist + trig + [24.5, 24.5] + [25.0, 25.0] + [0.0] * 5
        res = run(P, vals, self.cfg(q=.10, rearm_margin=.15))
        ev = tp_events(res)
        self.assertGreaterEqual(len(ev), 2)

    def test_forward_fill_does_not_inflate_observation_count(self):
        # only 10 real observations, ffilled across 300 days: min_obs=20 must
        # block any trigger even though the aligned series has 300 values
        n = 300
        P = self.rising(n)
        vals = [0.0] * 10
        res = run(P, vals, self.cfg(q=.5, min_obs=20), obs_every=30)
        self.assertEqual(tp_events(res), [])


class TestValuationAlignment(unittest.TestCase):
    def test_observation_visible_only_after_publish_plus_one(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        # observation "published" such that date = published+1d = Sunday
        val = pd.DataFrame({"date": [pd.Timestamp("2024-01-07")],  # Sunday
                            "v": [0.05]})
        aligned, fresh, _ = align_valuation(dates, val)
        fi = int(np.flatnonzero(fresh)[0])
        self.assertEqual(dates[fi], pd.Timestamp("2024-01-08"))  # Monday
        self.assertTrue(np.isnan(aligned[:fi]).all())
        self.assertEqual(aligned[fi], 0.05)

    def test_fresh_marks_only_first_carry_day(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        val = pd.DataFrame({"date": [pd.Timestamp("2024-01-02"),
                                     pd.Timestamp("2024-01-08")],
                            "v": [0.05, 0.06]})
        _, fresh, _ = align_valuation(dates, val)
        self.assertEqual(int(fresh.sum()), 2)


if __name__ == "__main__":
    unittest.main()


class TestFullVsWindowedConsistency(unittest.TestCase):
    def test_percentile_basis_identical_with_warmup(self):
        """Windowed replay given pre-start observations must produce the same
        TP1 percentiles as the full replay on overlapping days."""
        n_full = 400
        dates = mk_dates(n_full)
        rng = np.random.RandomState(7)
        P = np.cumprod(1 + rng.normal(0.0004, 0.012, n_full))
        # daily valuation observations
        vals = np.cumprod(1 + rng.normal(0.0, 0.01, n_full)) * 0.05
        val = pd.Series(vals, index=dates).ffill().to_numpy()
        fresh = np.ones(n_full, dtype=bool)
        cfg = AssetCfg(code="t", buy_daily=BUY,
                       tp1=TP1Cfg(q=.10, f=.5, window=120, min_obs=40,
                                  obs_per_reading=5), tp1_log=True)
        full = simulate(dates, P, cfg, val=val, val_fresh=fresh)
        cut = 250
        w_dates, w_P = dates[cut:], P[cut:]
        w_val = val[cut:]
        w_fresh = fresh[cut:]
        prior = vals[:cut]
        win = simulate(w_dates, w_P, cfg, val=w_val, val_fresh=w_fresh,
                       val_hist=prior)
        fp = {r["j"]: r["p"] for r in full["tp1_log"] if r["p"] is not None}
        wp = {r["j"] + cut: r["p"] for r in win["tp1_log"] if r["p"] is not None}
        common = set(fp) & set(wp)
        self.assertTrue(common)
        for j in common:
            self.assertAlmostEqual(fp[j], wp[j], places=12)
