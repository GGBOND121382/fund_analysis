"""Cash-flow-aware daily replay, with no same-day signal NAV or sale-cash reuse."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from fundkit.long_dca_rules import *
from fundkit.long_dca_data import Signals, cutoff

class Ledger:
    def __init__(self):
        self.cash=0.;self.pending=[];self.lots=defaultdict(list);self.fees=0.;self.trades=[]
    def qty(self,c):return sum(x[0] for x in self.lots[c])
    def cost(self,c):return sum(x[1] for x in self.lots[c])
    def receivables(self,known_dates=None):
        return sum(x[1] if known_dates is None or x[3]<=known_dates[x[2]] else x[4] for x in self.pending)
    def settle(self,i,known_dates=None):
        ready=lambda x:x[0]<=i and (known_dates is None or x[3]<=known_dates[x[2]])
        self.cash+=sum(x[1] for x in self.pending if ready(x))
        self.pending=[x for x in self.pending if not ready(x)]
    def known_value(self,c,mark,known_date):
        # For unconfirmed subscriptions, value the paid amount net of assumed
        # subscription fee. Do not infer hidden execution price through shares.
        return sum(x[0]*mark if x[3]<=known_date else x[1]-x[4] for x in self.lots[c])
    def buy(self,c,b,p,i,d,fee):
        if b<=1e-8:return
        if b>self.cash+1e-6:raise ValueError("overspend")
        cost=b*fee;self.cash-=b;self.fees+=cost
        self.lots[c].append([(b-cost)/p,b,i,d,cost])
        self.trades.append((str(d.date()),c,"BUY",b,cost,"allocation"))
    def sell(self,c,amount,mark,p,i,d,fee,reason,known_date=None):
        if amount<=0:return
        q=min(self.qty(c),amount/mark)
        gross=cost=estimate=0.
        foreign=GROUP[CODE_TO_SLEEVE[c]]=="foreign"
        lag=3 if foreign else 1
        for lot in self.lots[c]:
            if q<=1e-10:break
            if i-lot[2]<lag or (known_date is not None and lot[3]>known_date):continue
            take=min(q,lot[0]);value=take*p
            rate=max(.015,fee) if (d-lot[3]).days<7 else fee
            charge=value*rate
            frac=take/lot[0];lot[0]-=take;lot[1]*=1-frac;lot[4]*=1-frac
            q-=take;gross+=value;cost+=charge;estimate+=take*mark*(1-rate)
        self.lots[c]=[x for x in self.lots[c] if x[0]>1e-10]
        if gross:
            self.pending.append((i+(7 if foreign else 3),gross-cost,c,d,estimate))
            self.fees+=cost;self.trades.append((str(d.date()),c,"SELL",gross,cost,reason))

def sleeve_values(ledger,prices,known_dates=None):
    return pd.Series({k:sum(ledger.qty(c)*prices[c] if known_dates is None else
                      ledger.known_value(c,prices[c],known_dates[c]) for c in cs)
                      for k,(_,cs,*_) in SLEEVES.items()})

def xirr(flows,final,days):
    # Contributions are beginning-of-day; terminal value at final close.
    years=(days-days[0]).days.to_numpy()/365.2425
    def f(r):return float(final/(1+r)**years[-1]-np.sum(np.asarray(flows)/(1+r)**years))
    try:return float(brentq(f,-.999,100.))
    except ValueError:return None

def replay(n,f,rf,calendar,start,end,model,budget=1500.,lam=.25,fee=.0005,caps=None,profile='strict',allocation='B',cap_mode='capped'):
    if model not in MODELS or budget<sum(FIXED.values()):raise ValueError("bad model or budget")
    cfg=MODELS[model];sig=Signals(n,f,rf,profile)
    protected=model in R_MODELS
    if protected and (allocation!="F" or cap_mode=="uncapped"):
        raise ValueError("R-series requires allocation F and a capped scenario")
    base=protected_base(budget) if protected else strategic_base(allocation)
    bounds=scenario_bounds(base)
    if cap_mode not in ('capped','uncapped','bond_spill'):raise ValueError('bad cap mode')
    if pd.Timestamp(start) not in calendar or pd.Timestamp(end) not in calendar:
        raise ValueError("DATA_BLOCKED requested start/end absent from trading calendar")
    days=calendar[(calendar>=pd.Timestamp(start))&(calendar<=pd.Timestamp(end))]
    if len(days)<2:raise ValueError("DATA_BLOCKED empty replay")
    wide=n.pivot(index="date",columns="code",values="nav").sort_index().reindex(columns=CODES)
    # Economic valuation only; never passed to decision signal.
    actual=wide.reindex(days)
    marks=wide.reindex(wide.index.union(days)).sort_index().ffill().reindex(days)
    if marks.isna().any().any():raise ValueError("DATA_BLOCKED no initial NAV")
    # Avoid claiming complete outcome with stale terminal valuation.
    if actual.iloc[-1].isna().any():raise ValueError("DATA_BLOCKED terminal NAV missing")
    # Every active series must have fresh NAV within a calendar week.
    for c in CODES:
        last=pd.Series(wide[c].dropna().index,index=wide[c].dropna().index)
        last=last.reindex(last.index.union(days)).sort_index().ffill().reindex(days)
        if ((days-pd.DatetimeIndex(last)).days>7).any():raise ValueError("DATA_BLOCKED stale NAV "+c)
    # Historical cap scenario: existing QDII daily amounts are conservative assumed caps,
    # not claimed PIT facts. User-supplied dated caps can be injected later.
    cap={c:float(FIXED[c]) if GROUP[CODE_TO_SLEEVE[c]]=="foreign" else 1e15 for c in CODES}
    if protected:cap.update(REPORTED_DOMESTIC_CAPS)
    if caps:
        for c,v in caps.items():
            if c not in cap or not np.isfinite(v) or v<0:raise ValueError("bad cap")
            cap[c]=float(v)
    if cap_mode=='uncapped':cap={c:1e15 for c in CODES}
    ledger=Ledger();risk=RiskState();loss={k:(ProtectedLossState() if protected else LossState()) for k in BASE.index}
    high={k:None for k in BASE.index};last_mark={};unit=1.;peak=1.;prev=0.
    out=[];flows=[];miss_fills=0;spill_total=0.;short_momentum_days=0
    decision_unit=1.;decision_peak=1.;previous_decision_value=None
    protected_normal_orders=0;protected_override_orders=0
    protected_cap_orders=0;protected_skipped_nav=0
    profit_sales=0;loss_sales=0;portfolio_sales=0;group_sales=0
    max_daily_purchase=0.
    for i,d in enumerate(days):
        t=cutoff(d)
        visible={c:sig.visible(c,t) for c in CODES}
        if any(g.empty for g in visible.values()):raise ValueError("DATA_BLOCKED no visible NAV at "+str(d.date()))
        price={c:float(g.nav.iloc[-1]) for c,g in visible.items()}
        known_dates={c:g.date.iloc[-1] for c,g in visible.items()}
        ledger.settle(i,known_dates)
        pre=sleeve_values(ledger,price,known_dates)
        a=pre.sum()+ledger.cash+ledger.receivables(known_dates)
        if previous_decision_value is not None:
            decision_unit*=a/(previous_decision_value+budget)
        previous_decision_value=a
        decision_peak=max(decision_peak,decision_unit)
        ledger.cash+=budget;flows.append(budget)
        equity_dd=1-decision_unit/decision_peak
        if cfg["risk"]:risk.update(equity_dd)
        vals={};scores={};risk_score={};dd={};theta={};trigger={};scales={}
        for k in BASE.index:
            need=cfg["V"] or cfg["M"] or cfg["E"]
            v=sig.weekly(k,t) if need else {}
            vals[k]=v
            # A profile can intentionally omit a dimension, not fill missing observations.
            dims=[v.get(x) for x in ("V","M","E") if cfg[x] and
                  (x=="M" or sig.factors[k][x])]
            if cfg["M"] and v.get("momentum_horizons")==2:short_momentum_days+=1
            if any(x is None for x in dims):raise ValueError(f"DATA_BLOCKED {model} {k} {d.date()} missing enabled dimension")
            scores[k]=float(np.mean(dims)) if dims else 0.
            z=visible[REP[k]];p=z.nav.to_numpy();stamp=z.date.iloc[-1]
            fresh=last_mark.get(k)!=stamp
            if high[k] is None or (pre[k]<=1e-8 and fresh):high[k]=p[-1]
            high[k]=max(high[k],p[-1]);last_mark[k]=stamp
            dd[k]=1-p[-1]/high[k]
            theta[k]=max(SLEEVES[k][3],2*np.std(p[-61:][1:]/p[-61:][:-1]-1,ddof=1)*np.sqrt(20)) if len(p)>=61 else SLEEVES[k][3]
            scales[k]=1.;trigger[k]=False
            if cfg["loss"]:
                stress=sig.stress(k,t)
                if stress is None:raise ValueError(f"DATA_BLOCKED {model} {k} credit stress {d.date()}")
                macro=[x for x in (v.get("E"),stress) if x is not None]
                s=int(v["M"]<0)+int(bool(macro) and min(macro)<-.4)+int(dd[k]>theta[k])
                risk_score[k]=s;trigger[k]=loss[k].update(s,stamp)
                scales[k]=loss[k].scale if protected else (1.,1.,.5,0.)[s]
        w=(protected_weights(base,scores,lam if cfg["dynamic"] else 0.) if protected
           else bounded_weights(scores,lam if cfg["dynamic"] else 0.,base,bounds))
        if cfg["risk"]:
            for k in w.index:
                if GROUP[k]!="bond":w[k]*=risk.multiplier
        reserve=max(0.,1-w.sum())
        total=a+budget
        known_receivables=ledger.receivables(known_dates)
        sold=set()
        # Decide all sales using only known marks, with loss/portfolio risk priority.
        for k,(_,cs,group,_,rho) in SLEEVES.items():
            if pre[k]<=1e-8:continue
            target=w[k]*total
            sell=0.;reason=""
            if cfg["risk"] and risk.level and group!="bond":
                sell=max(0.,pre[k]-target);reason="portfolio_risk"
            if cfg["loss"] and trigger[k] and (protected or k.startswith("active") or k in ("short","pure")):
                if .25*pre[k]>sell:sell=.25*pre[k];reason="loss"
            if cfg["profit"]:
                cost=sum(ledger.cost(c) for c in cs)
                gain=pre[k]/cost-1 if cost>0 else 0.
                if (profit_signal(vals[k],gain,rho,pre[k],target,dd[k],theta[k]) if protected else
                    (vals[k].get("V") is not None and vals[k].get("M") is not None and vals[k]["V"]<-.4 and vals[k]["M"]<=0 and gain>=rho and pre[k]>1.2*target)):
                    if pre[k]-target>sell:sell=pre[k]-target;reason="profit"
                group_value=sum(pre[x] for x in BASE.index if GROUP[x]==group)
                excess=max(0.,group_value-bounds[group][1]*total)*pre[k]/group_value
                if excess>sell:sell=excess;reason="group_cap"
            if sell>1e-8:
                before_qty=sum(ledger.qty(c) for c in cs)
                sold.add(k)
                for c in cs:
                    p=actual.at[d,c]
                    if not np.isfinite(p):miss_fills+=1;continue
                    amount=sell*ledger.known_value(c,price[c],known_dates[c])/pre[k]
                    ledger.sell(c,amount,price[c],float(p),i,d,fee,reason,known_dates[c])
                if trigger[k] and abs(sum(ledger.qty(c) for c in cs)-before_qty)<1e-9:
                    loss[k].latched=False
        # Fixed subscriptions are preserved within 1500, except same-sleeve sale
        # or M8 risk override. No purchase uses unsettled sale proceeds.
        post=sleeve_values(ledger,price,known_dates)
        if protected:
            # Normal protected amounts are exact; only explicit risk/sale/cap
            # exceptions may reduce them. No tactical extra buys in those sleeves.
            planned=np.zeros(len(CODES))
            reserve_cash=max(0.,reserve*total-ledger.receivables(known_dates))
            cash_limit=min(budget,max(0.,ledger.cash-reserve_cash))
            cap_blocked=0.
            for c,v in FIXED.items():
                k=CODE_TO_SLEEVE[c]
                mult=risk.multiplier if cfg["risk"] and risk.level and GROUP[k]!="bond" else 1.
                gap=max(0.,w[k]*total-post[k]) if mult<1. else np.inf
                # Allocate the sleeve's remaining risk target proportionally
                # across its constituent funds so five QDII funds cannot each
                # consume the full sleeve headroom.
                if np.isfinite(gap):
                    gap*=v/sum(FIXED[j] for j in SLEEVES[k][1])
                intended=protected_subscription(c,np.inf,scales[k],k in sold,mult,gap)
                amount=min(intended,cap[c])
                cap_blocked+=max(0.,intended-amount)
                planned[CODES.index(c)]=amount
            # If the portfolio reserve binds, risk-control overrides are explicit.
            if planned.sum()>cash_limit:
                planned*=cash_limit/planned.sum()
            for c,v in FIXED.items():
                k=CODE_TO_SLEEVE[c];amount=planned[CODES.index(c)]
                if np.isclose(amount,v,atol=1e-7):protected_normal_orders+=1
                elif k in sold or scales[k]<1 or (cfg["risk"] and risk.level):
                    protected_override_orders+=1
                elif cap[c]<v:protected_cap_orders+=1
                else:raise ValueError("PROTECTED_PLAN_DRIFT "+c)
            # Risk-paused funds remain cash. Only cap-constrained fixed orders
            # can transfer their unspent normal budget to defensive funds.
            fixed_cap_blocked=cap_blocked
            pool=min(max(0.,cash_limit-planned.sum()),
                     max(0.,budget-sum(FIXED.values())))
            gap=[];room=[];eligible=[]
            for k in NEW_SLEEVES:
                c=SLEEVES[k][1][0]
                target=max(0.,w[k]*total-post[k]) if cfg["dynamic"] else w[k]*budget
                gap.append(target);room.append(cap[c])
                eligible.append(k not in sold and scales[k]>0)
            gap=np.array(gap);room=np.array(room);eligible=np.array(eligible)
            capacity=np.where(eligible,np.minimum(gap,room),0.)
            normal=allocate(pool,capacity,gap)
            extra=normal*np.array([scales[k] for k in NEW_SLEEVES])
            # Reallocate only genuine cap shortfall, not risk-withheld money.
            # Difference in fully eligible allocations measures the cap-caused
            # unallocated amount. Do not spill money withheld by risk scaling.
            no_caps=allocate(pool,np.where(eligible,gap,0.),gap)
            cap_blocked=max(0.,float(no_caps.sum()-normal.sum()))
            for k,x in zip(NEW_SLEEVES,extra):
                planned[CODES.index(SLEEVES[k][1][0])]+=x
            if cap_mode=="bond_spill":
                amount=min(max(0.,cash_limit-planned.sum()),fixed_cap_blocked+cap_blocked)
                ks=["policy","short"];cs=[SLEEVES[k][1][0] for k in ks]
                room=[max(0.,cap[c]-planned[CODES.index(c)]) if k not in sold and scales[k]==1. else 0.
                      for k,c in zip(ks,cs)]
                spill=allocate(amount,room,[2.,1.])
                for c,x in zip(cs,spill):planned[CODES.index(c)]+=x
                spill_total+=float(spill.sum())
            if planned.sum()>budget+1e-6:raise ValueError("daily subscription budget exceeded")
            if any(planned[j]>cap[c]+1e-7 for j,c in enumerate(CODES)):
                raise ValueError("daily subscription cap exceeded")
            if any(planned[j]>1e-7 and CODE_TO_SLEEVE[c] in sold for j,c in enumerate(CODES)):
                raise ValueError("same sleeve buy/sell")
            max_daily_purchase=max(max_daily_purchase,float(planned.sum()))
        else:
            fixed={c:min(float(v),cap[c]) for c,v in FIXED.items()
                   if CODE_TO_SLEEVE[c] not in sold and not (cfg["risk"] and risk.level and GROUP[CODE_TO_SLEEVE[c]]!="bond" and post[CODE_TO_SLEEVE[c]]>=w[CODE_TO_SLEEVE[c]]*total)}
            planned=np.array([fixed.get(c,0.) for c in CODES])
            if planned.sum()>ledger.cash:planned*=ledger.cash/planned.sum()
            fixed_sleeve=pd.Series({k:sum(planned[CODES.index(c)] for c in cs) for k,(_,cs,*_) in SLEEVES.items()})
            planned_cash=ledger.cash-planned.sum()
            usable=max(0.,planned_cash-max(0.,reserve*total-known_receivables))
            if not cfg["dynamic"]:usable=min(usable,max(0.,budget-planned.sum()))
            capacity=[];pref=[];foreign_blocked=0.
            for k,(_,cs,*_) in SLEEVES.items():
                gap=max(0.,w[k]*total-post[k]-fixed_sleeve[k])
                if not cfg["dynamic"]:gap=max(0.,w[k]*budget-fixed_sleeve[k])
                room=sum(max(0.,cap[c]-planned[CODES.index(c)]) for c in cs)
                eligible=k not in sold and scales[k]>0
                capacity.append(min(gap,room) if eligible else 0.)
                pref.append(gap if eligible else 0.)
                if eligible and GROUP[k]=="foreign":
                    foreign_blocked+=max(0.,gap-room)
            # Apply risk coefficient to the unconstrained intended subscription,
            # rather than merely lowering its relative priority (which could still
            # allocate 100% when it is the only eligible sleeve).
            before_risk=allocate(usable,capacity,pref)
            extra=before_risk*np.array([scales[k] for k in BASE.index])
            residual=max(0.,usable-extra.sum())
            safe_room=[max(0.,c-a) if scales[k]==1. else 0.
                       for k,c,a in zip(BASE.index,capacity,extra)]
            extra+=allocate(residual,safe_room,pref)
            for k,buy in zip(BASE.index,extra):
                cs=SLEEVES[k][1]
                room=[max(0.,cap[c]-planned[CODES.index(c)]) for c in cs]
                proportions=[FIXED.get(c,1) for c in cs]
                for c,amount in zip(cs,allocate(float(buy),room,proportions)):planned[CODES.index(c)]+=amount
            # Explicit cap-spill scenario only: idle money attributable to the
            # foreign cap is placed in the policy-bank/short-bond sleeves. Keep the
            # portfolio risk cash reserve untouched and never buy a sold/risk-off sleeve.
            if cap_mode=="bond_spill":
                amount=min(max(0.,usable-extra.sum()),foreign_blocked)
                ks=["policy","short"]
                cs=[SLEEVES[k][1][0] for k in ks]
                room=[max(0.,cap[c]-planned[CODES.index(c)]) if k not in sold and scales[k]==1. else 0.
                      for k,c in zip(ks,cs)]
                spill=allocate(amount,room,[base[k] for k in ks])
                for c,x in zip(cs,spill):planned[CODES.index(c)]+=x
                spill_total+=float(spill.sum())
        for c,b in zip(CODES,planned):
            if b<=1e-8:continue
            p=actual.at[d,c]
            if not np.isfinite(p):
                miss_fills+=1
                if protected and c in FIXED:protected_skipped_nav+=1
                continue
            ledger.buy(c,float(b),float(p),i,d,fee)
        final=sleeve_values(ledger,marks.loc[d])
        value=float(final.sum()+ledger.cash+ledger.receivables())
        if value<=0 or ledger.cash<-.001:raise ValueError("invalid cash/wealth")
        unit*=value/(prev+budget);peak=max(peak,unit);prev=value
        out.append(dict(date=d,value=value,unit=unit,drawdown=1-unit/peak,cash=ledger.cash,
                        receivables=ledger.receivables(),risk_level=risk.level,decision_drawdown=equity_dd,fees=ledger.fees,
                        **{"weight_"+k:float(final[k]/value) for k in BASE.index},
                        **({"risk_score_"+k:risk_score.get(k,0) for k in BASE.index} if protected else {}),
                        **({"buy_scale_"+k:scales[k] for k in BASE.index} if protected else {})))
    frame=pd.DataFrame(out)
    years=(days[-1]-days[0]).days/365.2425
    r=float(unit**(1/years)-1);mdd=float(frame.drawdown.max())
    summary=dict(model=model,profile=profile,allocation=allocation,cap_mode=cap_mode,spill_planned=spill_total,short_momentum_sleeve_days=short_momentum_days,start=str(days[0].date()),end=str(days[-1].date()),days=len(days),
        budget=budget,lam=lam,principal=float(sum(flows)),value=prev,profit=prev-sum(flows),
        twr_cagr=r,xirr=xirr(flows,prev,days),mdd=mdd,calmar=r/mdd if mdd>0 else None,
        fees=ledger.fees,sells=sum(x[2]=="SELL" for x in ledger.trades),buys=sum(x[2]=="BUY" for x in ledger.trades),
        turnover=sum(x[3] for x in ledger.trades if x[2]=="SELL")/float(frame.value.mean())/years,
        mean_cash_share=float(((frame.cash+frame.receivables)/frame.value).mean()),
        missing_nav_order_cancellations=miss_fills)
    if protected:
        summary.update(protected_normal_orders=protected_normal_orders,
            protected_override_orders=protected_override_orders,
            protected_cap_orders=protected_cap_orders,protected_skipped_nav=protected_skipped_nav,
            max_daily_purchase=max_daily_purchase,
            baseline_amounts={k:float(base[k]*budget) for k in base.index},
            final_weights={k:float(frame["weight_"+k].iloc[-1]) for k in BASE.index},
            sale_reasons={reason:sum(x[2]=="SELL" and x[5]==reason for x in ledger.trades)
                          for reason in ("profit","loss","portfolio_risk","group_cap")},
            risk_days=int((frame.risk_level>0).sum()))
    return summary,frame,pd.DataFrame(ledger.trades,columns=["date","code","side","amount","fee","reason"])
