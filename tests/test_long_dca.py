import unittest
import numpy as np
import pandas as pd
from fundkit.long_dca_rules import *
from fundkit.long_dca_data import Signals, cutoff
from fundkit.long_dca_replay import replay, Ledger

class RulesTest(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(len(CODES),16)
        self.assertEqual(sum(FIXED.values()),305)
        self.assertAlmostEqual(BASE.sum(),1)
        for val in [-1,0,1]:
            w=bounded_weights({k:val if GROUP[k]=="bond" else -val for k in BASE.index},.5)
            self.assertAlmostEqual(w.sum(),1)
            for g,(lo,hi) in BOUNDS.items():
                x=sum(w[k] for k in w.index if GROUP[k]==g)
                self.assertTrue(lo-1e-9<=x<=hi+1e-9)
    def test_profiles_and_strategic_allocations(self):
        for name,amounts in STRATEGIC.items():
            w=strategic_base(name)
            self.assertAlmostEqual(w.sum(),1.)
            self.assertAlmostEqual(w["csi"],amounts[1])
            self.assertAlmostEqual(sum(w[k] for k in w.index if GROUP[k]=="foreign"),amounts[3])
            self.assertAlmostEqual(sum(w[k] for k in w.index if GROUP[k]=="bond"),amounts[0])
            np.testing.assert_allclose(bounded_weights({k:0 for k in w.index},0,w,scenario_bounds(w)),w)
        self.assertEqual(CORE_FACTORS["csi"]["V"],{"erp":1})
        self.assertEqual(CORE_FACTORS["nasdaq"]["V"],{})
        self.assertEqual(US_PROXY_FACTORS["spew"]["V"],{"us_market_pe":-1})
        self.assertNotIn("real_yield",CORE_FACTORS["gold"]["V"])
    def test_waterfill(self):
        a=allocate(100,[10,100,0],[1,1,1])
        np.testing.assert_allclose(a,[10,90,0])
        self.assertEqual(allocate(100,[10,10],[0,0]).sum(),0)
    def test_risk_states(self):
        r=RiskState();r.update(.13);self.assertEqual(r.level,3)
        for _ in range(9):r.update(.01)
        self.assertEqual(r.level,3)
        r.update(.01);self.assertEqual(r.level,2)
        l=LossState()
        self.assertEqual([l.update(3,i) for i in range(8)],[False]*4+[True]+[False]*3)
        for i in range(8,18):l.update(1,i)
        self.assertFalse(l.latched)
    def test_settlement(self):
        l=Ledger();l.cash=1000.;d=pd.Timestamp("2026-01-01")
        l.buy("009615",1000,1,0,d,.0005)
        l.sell("009615",500,1,1,1,d+pd.Timedelta(days=1),.0005,"test")
        self.assertEqual(l.cash,0)
        self.assertAlmostEqual(l.receivables(),492.5)
        l.settle(3);self.assertEqual(l.cash,0)
        l.settle(4);self.assertAlmostEqual(l.cash,492.5)
    def test_pending_marks_do_not_leak_execution_prices(self):
        d=pd.Timestamp("2026-01-05");last=d-pd.Timedelta(days=1)
        a,b=Ledger(),Ledger()
        for l,p in [(a,1.),(b,2.)]:
            l.cash=1000.;l.buy("009615",1000,p,0,d,.0005)
            self.assertAlmostEqual(l.known_value("009615",.8,last),999.5)
            l.sell("009615",500,.8,1.2,1,d+pd.Timedelta(days=1),.0005,"test",last)
            self.assertEqual(l.receivables(),0.)
        a.sell("009615",400,1.,1.2,2,d+pd.Timedelta(days=2),.0005,"test",d)
        self.assertAlmostEqual(a.receivables({"009615":d}),394.)
        self.assertAlmostEqual(a.receivables(),472.8)
        a.settle(10,{"009615":d});self.assertEqual(a.cash,0.)
        a.settle(10,{"009615":d+pd.Timedelta(days=2)})
        self.assertAlmostEqual(a.cash,472.8)
    def test_all_models_and_no_future(self):
        days=pd.bdate_range("2021-01-01","2025-02-28")
        pub=days.tz_localize("Asia/Shanghai")+pd.Timedelta(days=1,hours=20)
        nav=pd.concat([pd.DataFrame(dict(code=c,date=days,pub=pub,nav=np.exp(np.arange(len(days))*.0001))) for c in CODES],ignore_index=True)
        weeks=pd.date_range("2021-01-01","2025-02-28",freq="W-FRI").tz_localize("Asia/Shanghai")
        f=[]
        for k in BASE.index:
            keys=set(FACTORS[k]["V"])|set(FACTORS[k]["E"])|set(STRESS.get(k,{}))
            for x in keys:
                f.append(pd.DataFrame(dict(sleeve=k,factor=x,obs=weeks,pub=weeks+pd.Timedelta(days=1),value=np.arange(len(weeks),dtype=float))))
        f=pd.concat(f,ignore_index=True)
        rf=pd.DataFrame(dict(date=days,pub=pub,rf_daily=.00002))
        t=cutoff(pd.Timestamp("2025-02-10"));s=Signals(nav,f,rf)
        self.assertLess(s.visible("009615",t).date.max(),pd.Timestamp("2025-02-10"))
        z=s.macro_score("csi","erp",1,t)
        f.loc[f.pub>t,"value"]=1e20
        self.assertEqual(z,Signals(nav,f,rf).macro_score("csi","erp",1,t))
        for model in MODELS:
            summary,w,tr=replay(nav,f,rf,days,"2025-02-10","2025-02-21",model,budget=1500)
            self.assertEqual(summary["principal"],15000)
            self.assertGreater(summary["value"],0)
            self.assertTrue((w.cash>=-1e-6).all())
            self.assertTrue(np.isfinite(w.unit).all())
            self.assertTrue((tr.loc[tr.side=="BUY"].groupby(["date","code"]).amount.sum()>=0).all())
        for model in ("M2","M4","M8","I_M","I_E"):
            summary,w,tr=replay(nav,f,rf,days,"2025-02-10","2025-02-21",model,budget=1500,profile="core")
            self.assertGreater(summary["value"],0)
        for mode in ("uncapped","bond_spill"):
            summary,w,tr=replay(nav,None,rf,days,"2025-02-10","2025-02-21","M0",
                                budget=1500,profile="core",allocation="B",cap_mode=mode)
            self.assertLess(w.cash.iloc[-1],1)
        with self.assertRaisesRegex(ValueError,"DATA_BLOCKED"):
            replay(nav,None,rf,days,"2025-02-10","2025-02-21","M2")
if __name__=="__main__":unittest.main()
