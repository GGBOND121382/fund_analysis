import unittest
import numpy as np
import pandas as pd
from fundkit.economic_v6 import walk_forward, forward_samples, risk_contributions, scale_to_defensive, risk_frontier, event_study
from fundkit.portfolio_v3 import FundLeg, PortfolioCfg, replay_portfolio
from fundkit.timing_v3 import AssetCfg, SL1Cfg, simulate

class TestEconomicV6(unittest.TestCase):
    def test_purged_training(self):
        t=pd.date_range("2010-01-01",periods=60,freq="MS")
        x=np.arange(60,dtype=float)
        s=pd.DataFrame(dict(decision=t,entry=t,end=t+pd.DateOffset(months=3),
                            known_end=t+pd.DateOffset(months=3,days=1),x=x,y=.2*x))
        p=walk_forward(s,24,1)
        self.assertFalse(p.empty)
        self.assertTrue((p.train_last<p.decision).all())
        self.assertTrue(np.allclose(p.pred,p.y))
        self.assertTrue((p.beta>=0).all())

    def test_forward_label_availability(self):
        t=pd.date_range("2010-01-01",periods=1500,freq="B")
        nav=pd.Series(np.exp(np.arange(len(t))*.001),index=t)
        rf=pd.Series(0.,index=t); signal=pd.Series(1.,index=t)
        s=forward_samples(nav,signal,rf,3)
        self.assertTrue((s.known_end>s.end).all())
        self.assertTrue((s.entry>=s.decision).all())

    def test_risk_frontier(self):
        w=np.array([.4,.6]); risky=[True,False]
        self.assertTrue(np.allclose(scale_to_defensive(w,risky,.5),[.2,.8]))
        S=np.diag([.04,.0004]);rc=risk_contributions(w,S)
        self.assertAlmostEqual(rc.sum(),np.sqrt(w@S@w))
        R=np.tile([[-.01,.0001],[.012,.0001]],(150,1))
        F=risk_frontier(R,w,risky)
        self.assertEqual(len(F),101)
        self.assertTrue(F.feasible.any())

    def test_gap_decision_not_current_nav(self):
        t=pd.date_range("2024-01-01",periods=4,freq="B")
        legs=[FundLeg("E",50,"active","china"),FundLeg("B",50,"bond","bond")]
        cfg=PortfolioCfg(legs,100,dynamic_lambda=.25,dyn_weights={"active":.5,"bond":.5},
                         dyn_scores={"active":np.zeros(4),"bond":np.zeros(4)})
        _,a,_=replay_portfolio(t,{"E":np.array([1.,1.,1.,1.]),"B":np.ones(4)},cfg)
        _,b,_=replay_portfolio(t,{"E":np.array([1.,1.,10.,1.]),"B":np.ones(4)},cfg)
        self.assertAlmostEqual(a.buy_E.iloc[2],b.buy_E.iloc[2])

    def test_direct_valuation_no_waterfill(self):
        t=pd.date_range("2024-01-01",periods=4,freq="B")
        legs=[FundLeg("E",50,"active","china"),FundLeg("B",50,"bond","bond")]
        cfg=PortfolioCfg(legs,100,dynamic_lambda=.25,dyn_weights={"active":.5,"bond":.5},
                         dyn_scores={"active":np.ones(4),"bond":-np.ones(4)},allocation_mode="direct")
        _,f,_=replay_portfolio(t,{"E":np.array([1.,2.,3.,4.]),"B":np.ones(4)},cfg)
        self.assertTrue(np.allclose(f.buy_E,62.5))

    def test_stop_cash_conserved(self):
        t=pd.date_range("2024-01-01",periods=100,freq="B")
        P=np.r_[np.linspace(1.,1.1,20),np.linspace(1.1,.8,30),np.full(50,.8)]
        cfg=AssetCfg("X",100.,fee_buy=0.,fee_redeem=0.,sl1=SL1Cfg(10,1,.5,a=.5))
        r=simulate(t,P,cfg)
        self.assertTrue(any(k=="SL_SELL" for _,k,_,_ in r["events"]))
        # When NAV is constant, wealth must increase by the entire external flow.
        self.assertTrue(np.allclose(np.diff(r["wealth"][-30:]),100.))

    def test_v4_tier_pairs_fold_and_excludes_outer_events(self):
        from scripts.timing_v4_recovery import tiers
        rows=[]
        for f in ("inner1","inner2","inner3"):
            rows.extend([dict(asset="x",family="TP0",trial="TP0_SL0",fold=f,twr=.04,mdd=.05),
                         dict(asset="x",family="SL1",trial="test",fold=f,twr=.039,mdd=.03)])
        r=pd.DataFrame(rows)
        ev=pd.DataFrame([dict(asset="x",trial="test",kind="SL_SELL",fold=f)
                         for f in ("inner1","inner1","inner2","outer1")])
        import json
        out=tiers(r,ev)
        v=json.loads(out.iloc[0].bal_25bp)
        self.assertAlmostEqual(v["dR_median"],-.001)
        self.assertAlmostEqual(v["dD_median"],.02)
        self.assertEqual(v["events"],3)
        self.assertEqual(v["inner_folds_with_events"],2)
        out=tiers(r,ev[ev.fold.str.startswith("outer")])
        self.assertEqual(out.iloc[0].bal_25bp,"null")
