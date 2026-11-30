#!/usr/bin/env python3
"""Production M0 dual ranking: fixed 45/30/15/10 and half-robust return.

One full catalog, one feature pass per horizon, one common free-subscription/
redemption candidate cohort and one product representative. No EB/bootstrap,
parameter fitting, or risk veto. The older M0 pipeline is left intact.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import subprocess
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fundkit.industry_rank import HORIZONS, window_dates
from scripts.rank_all_funds_comprehensive import horizon_rows, CONFIG
from scripts.run_industry_fund_ranking import load_catalog, load_paths
from fundkit.model_ablation import identity_keys, cny_comparable
from fundkit.m0_score_research import percentile, product_representatives
from fundkit.m0_tail_audit import tail_metrics

LOCK_RE=r"滚动|持有|定开|定期开放|定期债券|封闭"
WEIGHTS={"comprehensive":[.45,0,.30,.15,.10],"robust":[.225,.225,.30,.15,.10]}
AXES=["SR","SM","SD","SA","SL"]


def status_snapshot(path):
    s=pd.read_csv(path,dtype={"code":str},encoding="utf-8-sig")
    cols=["code","known_at","subscription_status","redemption_status","max_subscription_amount"]
    if not set(cols)<=set(s) or s.empty:
        raise ValueError("missing/empty normalized transaction snapshot; use fetch_fund_trade_status.py")
    if s.code.duplicated().any() or not s.code.str.fullmatch(r"\d{6}").fillna(False).all():
        raise ValueError("duplicate or invalid status codes")
    stamp=pd.to_datetime(s.known_at,utc=True,errors="raise")
    if stamp.isna().any() or stamp.max()>pd.Timestamp.now(tz="UTC"):
        raise ValueError("invalid/future capture timestamp")
    return s[cols+[c for c in ("source_channel","raw_subscription","raw_redemption","front_fee_percent") if c in s]].copy()


def filter_shares(df,s,min_limit):
    z=df.merge(s,on="code",how="left",validate="one_to_one")
    for c in ("R","D","L","Aret","Add","period_return","median3_ann"):
        if c not in z: z[c]=np.nan
    z["product_key"]=identity_keys(z)
    z["eligibility_reason"]=""
    def mark(mask,reason):
        z.loc[z.eligibility_reason.eq("")&mask,"eligibility_reason"]=reason
    mark(z.status.ne("SCORED"),"FEATURE_NOT_SCORED")
    mark(~cny_comparable(z),"NON_CNY_OR_CURRENCY_REVIEW")
    mark(z.name.str.contains(LOCK_RE,na=False)|z.is_long_periodic.fillna(False)|
         z.is_periodic_unverified.fillna(False),"LOCKED_OR_PERIODIC_REVIEW")
    mark(z.pricing_basis.eq("adjusted_close") | (z.name.str.contains("ETF",case=False,na=False)&~z.name.str.contains("联接",na=False)),"EXCHANGE_ONLY_REVIEW")
    mark(z.known_at.isna(),"NO_CHANNEL_STATUS")
    mark(~z.subscription_status.isin(["OPEN","LIMITED"]),"SUBSCRIPTION_NOT_OPEN")
    mark(z.redemption_status.ne("OPEN"),"REDEMPTION_NOT_OPEN")
    limit=pd.to_numeric(z.max_subscription_amount,errors="coerce")
    mark(z.subscription_status.eq("LIMITED")&(~np.isfinite(limit)|limit.lt(min_limit)),"LIMIT_TOO_LOW_OR_UNKNOWN")
    mark(~np.isfinite(z[["R","D","L","Aret","Add","median3_ann"]]).all(axis=1),"MISSING_SCORE_FEATURE")
    mark(z.zero_month_suffix.fillna(False),"STALE_MONTH_SUFFIX_REVIEW")
    eligible=z.loc[z.eligibility_reason.eq("")].copy()
    reps=product_representatives(eligible)
    z.loc[z.eligibility_reason.eq("") & ~z.code.isin(reps.code),"eligibility_reason"]="OTHER_ELIGIBLE_SHARE"
    z.loc[z.code.isin(reps.code),"eligibility_reason"]="RANKED"
    return z,reps


def add_tail_features(df,paths,end,h):
    """Same complete-month definition as original feature(), including month-end.

    No separate rf, EB or bootstrap calculation. For an actual month-end,
    pass next calendar month as tail_metrics cutoff so completed month is legal.
    """
    n,_=HORIZONS[h]
    _,period,count=window_dates(end,n)
    labels=pd.period_range(end=period,periods=count,freq="M").astype(str)
    rows=[]
    for code in df.loc[df.status.eq("SCORED"),"code"]:
        m=paths[code].monthly(end,period,count)
        if m is None or len(m)!=count:continue
        rows.append(pd.DataFrame(dict(code=code,month=labels,monthly_return=m)))
    names=["median3_ann","last1_positive_share","last3_positive_share","largest_month_positive_share",
           "largest_month","drop1_ann","drop3_ann","complete_ann","total_log","zero_month_suffix"]
    if not rows:
        for c in names:df[c]=np.nan
        return df
    m=pd.concat(rows,ignore_index=True)
    t=tail_metrics(m,(period+1).to_timestamp())
    stale=(m.assign(x=np.log1p(m.monthly_return)).groupby("code").tail(5)
           .groupby("code").x.apply(lambda x:len(x)==5 and (x.abs()<=1e-10).all()))
    t=t.merge(stale.rename("zero_month_suffix"),on="code",validate="one_to_one")
    z=df.merge(t[["code",*names]],on="code",how="left",validate="one_to_one")
    z["boundary_log"]=np.log1p(z.period_return)-z.total_log
    return z


def score_products(d):
    z=d.copy()
    for c,src,higher in [("SR","R",True),("SM","median3_ann",True),("SD","D",False),("SL","L",False)]:
        z[c]=percentile(z[src],higher)
    z["SA"]=(percentile(z.Aret)+percentile(z.Add,False))/2
    for model,w in WEIGHTS.items():
        z["score_"+model]=z[AXES].to_numpy()@np.asarray(w)
        order=z.sort_values(["score_"+model,"code"],ascending=[False,True]).index
        z["rank_"+model]=pd.Series(np.arange(1,len(z)+1),index=order,dtype="int64").reindex(z.index)
    z["rank_delta_robust_minus_comprehensive"]=z.rank_robust-z.rank_comprehensive
    z["both_top10"]=z.rank_robust.le(10)&z.rank_comprehensive.le(10)
    z["both_top50"]=z.rank_robust.le(50)&z.rank_comprehensive.le(50)
    return z


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asof",required=True,help="latest completed common NAV date; exact endpoint required")
    ap.add_argument("--data-dir",type=Path,default=ROOT/"data/all_funds")
    ap.add_argument("--status",type=Path,required=True,help="fresh normalized channel snapshot")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--shock-start",default=CONFIG["shock"]["baseline"])
    ap.add_argument("--shock-end",default=CONFIG["shock"]["end"])
    ap.add_argument("--min-limit",type=float,default=500.)
    a=ap.parse_args(argv)
    t=pd.Timestamp(a.asof).normalize()
    start,stop=pd.Timestamp(a.shock_start),pd.Timestamp(a.shock_end)
    if not t-pd.DateOffset(months=6)<=start<stop<=t:
        ap.error("shock interval must fall inside the shortest ranking horizon")
    if not np.isfinite(a.min_limit) or a.min_limit<0:ap.error("invalid minimum limit")
    if a.output.exists() and any(a.output.iterdir()):ap.error("output already exists; use a new directory")
    s=status_snapshot(a.status)
    a.output.mkdir(parents=True,exist_ok=True)
    catalog=load_catalog(a.data_dir/"fund_list.csv")
    paths,nav_audit=load_paths(catalog,a.data_dir,t)
    nav_audit.to_csv(a.output/"nav_coverage.csv",index=False,encoding="utf-8-sig")
    stamp=pd.to_datetime(s.known_at,utc=True)
    meta=dict(asof=str(t.date()),status_file=str(a.status),status_known_at_min=str(stamp.min()),
        status_known_at_max=str(stamp.max()),status_snapshot_age_hours=float((pd.Timestamp.now(tz="UTC")-stamp.max()).total_seconds()/3600),
        status_scope="current channel indication, not historical PIT or verified contract/fees",
        git_sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        weights=WEIGHTS,axes=AXES,shock_start=a.shock_start,shock_end=a.shock_end,
        minimum_daily_subscription_limit=a.min_limit,catalog_codes=len(catalog),horizons={})
    all_tops=[]
    for h in HORIZONS:
        f=horizon_rows(catalog,paths,t,h,a.shock_start,a.shock_end)
        f=add_tail_features(f,paths,t,h)
        audit,reps=filter_shares(f,s,a.min_limit)
        z=score_products(reps)
        assert len(audit)==len(catalog) and audit.code.nunique()==len(catalog)
        assert not z.product_key.duplicated().any()
        assert len(z)==int(audit.eligibility_reason.eq("RANKED").sum())
        audit=audit.merge(z[["code",*AXES,"score_comprehensive","score_robust","rank_comprehensive","rank_robust"]],
                          on="code",how="left",validate="one_to_one")
        audit.to_csv(a.output/f"all_catalog_audit_{h}.csv.gz",index=False,encoding="utf-8-sig")
        z.to_csv(a.output/f"full_rank_{h}.csv.gz",index=False,encoding="utf-8-sig")
        for model in WEIGHTS:
            board=z.sort_values(["rank_"+model,"code"])
            for k in (10,50):
                top=board.head(k).copy()
                top.to_csv(a.output/f"top{k}_{model}_{h}.csv",index=False,encoding="utf-8-sig")
                if k==10:all_tops.append(top.assign(horizon=h,board=model,rank=top["rank_"+model]))
        z.loc[z.both_top50].sort_values(["rank_robust","rank_comprehensive"]).to_csv(
            a.output/f"consensus_top50_{h}.csv",index=False,encoding="utf-8-sig")
        meta["horizons"][h]=dict(ranked=len(z),both_top10=int(z.both_top10.sum()),both_top50=int(z.both_top50.sum()),
            status_counts=audit.status.value_counts().to_dict(),
            eligibility_counts=audit.eligibility_reason.value_counts().to_dict())
        print(h,json.dumps(meta["horizons"][h],ensure_ascii=False),flush=True)
    pd.concat(all_tops,ignore_index=True).to_csv(a.output/"top10_all_boards.csv",index=False,encoding="utf-8-sig")
    (a.output/"audit.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    (a.output/"README.md").write_text(
        "# M0 双榜\n"
        f"净值截止 {t.date()}；渠道状态捕获 {stamp.min()} 至 {stamp.max()}。\n"
        "两套榜单共同候选集，先检查申购与赎回状态、锁定名称与定开元数据，再选代表份额。\n"
        "限购金额须达到设定阈值。渠道快照不代表基金合同、费率或实时可交易保证。\n"
        "收益集中度仅供审查，不构成自动否决。正对数收益贡献分母不含负收益；"
        "boundary_log 为首尾不完整月合计残差，不能归因于单一末月。\n"
        "两套排名按原始事件抗跌指标打分；历史实验仅有一年形成日前特征、抗跌代理及七期开发样本。\n"
        "完整基金目录状态见 all_catalog_audit；没有对缺失净值补零或强行补满前十。\n",
        encoding="utf-8")


if __name__=="__main__":
    main()
