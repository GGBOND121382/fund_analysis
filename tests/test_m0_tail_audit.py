import unittest
import numpy as np
import pandas as pd
from fundkit.m0_tail_audit import tail_metrics, score_tail, daily_tail


class TestTailAudit(unittest.TestCase):
    def months(self,returns):
        return pd.DataFrame(dict(code="a",month=pd.period_range("2025-01",periods=len(returns),freq="M").astype(str),monthly_return=returns))

    def test_end_spike(self):
        d=tail_metrics(self.months([.01]*10+[.30]),"2025-12-20").iloc[0]
        self.assertAlmostEqual(d.drop1_ann,1.01**12-1)
        self.assertAlmostEqual(d.median3_ann,1.01**12-1)
        self.assertGreater(d.complete_ann,d.drop1_ann)
        self.assertAlmostEqual(d.last1_positive_share,np.log(1.30)/(10*np.log(1.01)+np.log(1.30)))
        self.assertEqual(d.largest_month,"2025-11")
        self.assertAlmostEqual(d.largest_month_positive_share,d.last1_positive_share)

    def test_stable_compounding(self):
        d=tail_metrics(self.months([.01]*5),"2025-06-20").iloc[0]
        for c in ("complete_ann","drop1_ann","drop3_ann","median3_ann"):
            self.assertAlmostEqual(d[c],1.01**12-1)
        self.assertAlmostEqual(d.last1_positive_share,.2)
        self.assertAlmostEqual(d.last3_positive_share,.6)

    def test_future_duplicate_and_missing(self):
        m=self.months([.01]*6)
        with self.assertRaises(ValueError):
            tail_metrics(m,"2025-06-20")
        with self.assertRaises(ValueError):
            tail_metrics(pd.concat([m,m.iloc[[0]]]),"2025-07-20")
        with self.assertRaises(ValueError):
            tail_metrics(m.drop(index=2),"2025-07-20")

    def test_daily_fixed_start(self):
        days=pd.bdate_range("2024-12-20","2025-06-20")
        v=1.001**np.arange(len(days));v[-1]*=1.1
        z=daily_tail(days,v,days[-1],6,v[-1]/v[0]-1,days)
        self.assertEqual(z["status"],"OK")
        self.assertEqual(z["cut20_date"],str(days[-21].date()))
        self.assertAlmostEqual(z["tail20_return"],1.001**20*1.1-1)
        self.assertEqual(z["largest_gain_date"],str(days[-1].date()))
        self.assertGreater(z["tail20_positive_share"],.2)
        self.assertEqual(daily_tail(days,v,days[-1],6,0,days)["status"],"BASELINE_MISMATCH")

    def test_fixed_risk_scores(self):
        d=pd.DataFrame(dict(code=["a","b","c"],annualized_return=[.03,.06,.12],D=[.01,.02,.03],
            L=[.01,.02,.03],L_daily=[.01,.02,.03],stress_proxy=[.01,.02,.03],
            sharpe=[1,2,3],sortino=[1,2,3],recovery=[.2,.3,.4],consistency=[.6,.7,.8],
            Aret=[.01,.02,.03],Add=[.01,.02,.03],period_return=[.03,.06,.12],
            total_log=[.02,.04,.10],complete_ann=[.03,.06,.11],drop1_ann=[.03,.06,.02],
            drop3_ann=[.03,.06,.01],median3_ann=[.03,.06,.01]))
        z=score_tail(d,True)
        np.testing.assert_allclose(z.FULL,z.NEAR_RETURN)
        np.testing.assert_allclose(z.DROP1-.45*z.P_DROP1,z.FULL-.45*z.P_R)
        np.testing.assert_allclose(z.BLEND,(z.FULL+z.MEDIAN3)/2)


if __name__=="__main__":
    unittest.main()
