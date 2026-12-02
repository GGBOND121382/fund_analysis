import unittest
import numpy as np
import pandas as pd
from fundkit.m0_diversified_selection import select, wealth_path, summarize_path, eligible_otc

class TestDiversifiedSelection(unittest.TestCase):
    def setUp(self):
        self.d=pd.DataFrame(dict(code=[str(i) for i in range(9)],
          name=["甲甲短债A","乙乙中债0-2年国开债指数A","丙丙利率债A","丁丁纯债A",
                "戊戊纯债A","己己混合A","庚庚股票A","丁丁另一纯债A","辛辛纯债A"],
          group=["短债/中短债","指数型-固收","利率债","中长纯债","中长纯债",
                 "混合型-灵活","股票型","中长纯债","中长纯债"],
          FULL=[90,89,88,87,85,70,69,86,83],BLEND=[90,89,88,87,85,70,69,86,83]))
    def test_sleeves(self):
        c=select(self.d,"C_DIVERSIFIED")
        self.assertEqual([x["code"] for x in c],list("0123456"))
        self.assertEqual(len({x["company_proxy"] for x in c}),7)
        self.assertAlmostEqual(sum(x["weight"] for x in c if x["sleeve"]=="equity"),.08)
        self.assertAlmostEqual(sum(x["weight"] for x in select(self.d,"D_BONDS")),1.)
        self.assertIsNone(select(self.d.loc[self.d.code.ne("1")],"C_DIVERSIFIED"))
    def test_otc_excludes_periodic_and_listed(self):
        z=pd.DataFrame(dict(name=["嘉实致信一年定期纯债债券","黄金ETF易方达","华夏消费REIT","博时中债0-3年国开行债券ETF联接A","普通纯债A"],group=["中长纯债","商品型","公募REITs","指数型-固收","中长纯债"]))
        self.assertEqual(eligible_otc(z).index.tolist(),[3,4])

    def test_weighted_path_and_missing(self):
        c=select(self.d,"C_DIVERSIFIED")
        w=pd.DataFrame([[1.,1.02]]*9,index=self.d.code)
        p,s=wealth_path(w,c)
        self.assertAlmostEqual(s["net_return"],1.02*(1-.0005)**2-1)
        self.assertAlmostEqual(summarize_path([p,p])["total_return"],p[-1]**2-1)
        w.loc["1",1]=np.nan
        self.assertEqual(wealth_path(w,c)[1]["status"],"REJECTED_MISSING_OUTCOME")

if __name__=="__main__":
    unittest.main()
