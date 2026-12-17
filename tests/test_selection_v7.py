import unittest
import numpy as np
import pandas as pd
from fundkit.selection_v7 import pareto_mask,compositions,choose_rule,factor_verdict,score_products
from fundkit.selection_v3_features import FundArrays,metrics_at
from scripts.selection_v7_allocation import replay,make_amounts,OLD
from fundkit.portfolio_v3 import replay_portfolio,PortfolioCfg,FundLeg

class TestV7(unittest.TestCase):
    def test_frontier(self):
        self.assertEqual(pareto_mask([.03,.05,.04,.05,.06],[.02,.04,.04,.05,.06]).tolist(),[True,True,False,False,True])
    def test_compositions(self):
        x=list(compositions(20,4))
        self.assertEqual(len(x),1771)
        self.assertTrue(all(sum(y)==20 for y in x))
    def test_paired_rules(self):
        rows=[]
        for f in range(4):
            rows += [dict(formation=f,rule="M0",net_ret=.02,mdd=.03),
                     dict(formation=f,rule="better",net_ret=.03,mdd=.02)]
        self.assertEqual(choose_rule(pd.DataFrame(rows))[0],"better")
    def test_factors_short_phase_not_reject(self):
        x=np.arange(24.)
        d=pd.DataFrame(dict(decision=pd.date_range("2020-01-01",periods=24,freq="MS"),
                  x=x,y=-x,pred=-x,baseline=np.zeros(24)))
        r=factor_verdict(d,-1,6)
        self.assertEqual(r["status"],"UNVALIDATED_PHASE")
        self.assertTrue(r["raw_direction_ok"])
        self.assertAlmostEqual(r["pred_ic"],1.)
    def test_score_products_respects_representative_order(self):
        d = pd.DataFrame([
            dict(code="000002", product_key="p1", front_fee=.001, R=.10, D=.05, A=.02, L=.01, M=.03),
            dict(code="000001", product_key="p1", front_fee=.003, R=.10, D=.05, A=.02, L=.01, M=.03),
            dict(code="000003", product_key="p2", front_fee=.002, R=.08, D=.03, A=.01, L=.02, M=.02),
        ])
        s = score_products(d, representative_order=("front_fee", "code"))
        self.assertIn("000002", set(s.code))
        self.assertNotIn("000001", set(s.code))
        self.assertIn("000003", set(s.code))

    def test_score_products_filters_incomplete_share_before_dedup(self):
        d = pd.DataFrame([
            dict(code="000001", product_key="p1", front_fee=.001, R=.10, D=.05, A=np.nan, L=.01, M=.03),
            dict(code="000002", product_key="p1", front_fee=.002, R=.09, D=.05, A=.02, L=.01, M=.03),
            dict(code="000003", product_key="p2", front_fee=.003, R=.08, D=.03, A=.01, L=.02, M=.02),
        ])
        s = score_products(d, representative_order=("front_fee", "code"))
        self.assertIn("000002", set(s.code))
        self.assertNotIn("000001", set(s.code))

    def test_equal_score_has_explicit_name(self):
        d = pd.DataFrame([
            dict(code="000001", product_key="p1", R=.10, D=.05, A=.02, L=.01, M=.03),
            dict(code="000002", product_key="p2", R=.08, D=.03, A=.01, L=.02, M=.02),
        ])
        s = score_products(d)
        self.assertIn("EQUAL_SCORE", s.columns)
        self.assertTrue(np.allclose(s["EQUAL_SCORE"], s["EQUAL"]))

    def test_future_month_no_leak(self):
        t=pd.date_range("2019-01-01","2021-01-31",freq="B")
        v=np.linspace(1,1.2,len(t));v2=v.copy();v2[t>"2020-12-15"]*=.3
        rf=pd.Series(0.,index=pd.period_range("2019-01","2021-01",freq="M"))
        ords=t.to_numpy().astype("datetime64[D]").astype(np.int64)
        a=metrics_at(FundArrays(t,v),pd.Timestamp("2020-12-15"),"1y",ords,rf)
        b=metrics_at(FundArrays(t,v2),pd.Timestamp("2020-12-15"),"1y",ords,rf)
        self.assertAlmostEqual(a["L"],b["L"])
    def test_static_replay_matches_v6(self):
        t=pd.date_range("2024-01-01",periods=100,freq="B")
        P=np.column_stack([np.linspace(1,1.3,100),np.linspace(1,1.02,100)])
        P[12,0]=np.nan
        a=np.array([[[60.,40.]]])
        s,_,_,_=replay(t,P,a,np.array([50.,100.]),np.array([.001,.002]),100.)
        b,_,_=replay_portfolio(t,{"a":P[:,0],"b":P[:,1]},PortfolioCfg(
            [FundLeg("a",60,"a","china",50),FundLeg("b",40,"b","bond",100)],100,fee_map={"a":.001,"b":.002}))
        self.assertAlmostEqual(s.final.iloc[0],b["final"],places=7)
        self.assertAlmostEqual(s.twr.iloc[0],b["twr_cagr"],places=7)
        self.assertAlmostEqual(s.mdd.iloc[0],b["mdd"],places=7)
    def test_fixed_305(self):
        c,a=make_amounts(np.array([[.25,.25,.25,.25]]),OLD,1500)
        self.assertEqual(a[0,:9].sum(),305)
        self.assertAlmostEqual(a.sum(),1500)
