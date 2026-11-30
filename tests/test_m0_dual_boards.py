import unittest
import numpy as np
import pandas as pd
from scripts.run_m0_dual_boards import filter_shares, score_products, add_tail_features
from fundkit.industry_rank import NavPath


class TestDualBoards(unittest.TestCase):
    def data(self):
        codes=["000001","000002","000003","000004","000005","000006","000007","000008"]
        d=pd.DataFrame(dict(code=codes,name=["甲债券A","甲债券C","乙债券A","丙债券持有A",
            "丁债券A","戊债券A","己ETF","庚债券A"],group="中长纯债",currency="CNY",
            product_key=["name:甲债券","name:甲债券","name:乙","name:丙","name:丁","name:戊","name:己","name:庚"],
            status="SCORED",is_long_periodic=False,is_periodic_unverified=False,
            pricing_basis="fund_nav",R=[.05,.04,.03,.09,.07,.06,.10,.02],
            D=[.01,.012,.008,.015,.01,.012,.015,.01],L=.002,Aret=.001,Add=.001,
            median3_ann=[.01,.03,.04,.02,.02,.02,.03,.025],zero_month_suffix=False))
        s=pd.DataFrame(dict(code=codes,known_at="2026-11-30T08:00:00Z",
            subscription_status=["PAUSED","OPEN","OPEN","OPEN","LIMITED","OPEN","OPEN","LIMITED"],
            redemption_status=["OPEN","OPEN","OPEN","OPEN","OPEN","PAUSED","OPEN","OPEN"],
            max_subscription_amount=[np.nan,np.nan,np.nan,np.nan,100,np.nan,np.nan,1000]))
        return d,s

    def test_filter_then_choose_share(self):
        d,s=self.data()
        audit,reps=filter_shares(d,s,500)
        self.assertEqual(set(reps.code),{"000002","000003","000008"})
        self.assertEqual(len(audit),8)
        self.assertEqual(audit.set_index("code").loc["000004","eligibility_reason"],"LOCKED_OR_PERIODIC_REVIEW")
        self.assertEqual(audit.set_index("code").loc["000006","eligibility_reason"],"REDEMPTION_NOT_OPEN")
        self.assertEqual(audit.set_index("code").loc["000007","eligibility_reason"],"EXCHANGE_ONLY_REVIEW")

    def test_exact_formulas_and_empty(self):
        d,s=self.data()
        _,r=filter_shares(d,s,500)
        z=score_products(r)
        np.testing.assert_allclose(z.score_comprehensive,.45*z.SR+.30*z.SD+.15*z.SA+.10*z.SL)
        np.testing.assert_allclose(z.score_robust,.225*z.SR+.225*z.SM+.30*z.SD+.15*z.SA+.10*z.SL)
        self.assertEqual(len(score_products(r.iloc[:0])),0)
        self.assertEqual(score_products(r.iloc[:1]).score_robust.iloc[0],50)

    def test_month_end_and_partial_month(self):
        days=pd.bdate_range("2025-01-01","2025-12-31")
        v=1.0001**np.arange(len(days))
        nav=NavPath(days,v)
        d=pd.DataFrame(dict(code=["000001"],status=["SCORED"],period_return=[.02]))
        for t in ("2025-12-19","2025-12-31"):
            z=add_tail_features(d,{"000001":nav},pd.Timestamp(t),"6m")
            self.assertTrue(np.isfinite(z.median3_ann.iloc[0]))
            self.assertEqual(z.largest_month.iloc[0][:4],"2025")


if __name__=="__main__":
    unittest.main()
