"""从 testCk 9eed187 根目录运行，结果写到此脚本旁。"""
from pathlib import Path
import numpy as np
import pandas as pd
from etf_analyzer.execution import Costs,execute
from etf_analyzer.backtest import _compute_xirr, _rebalance_dates, flow_nav
from etf_analyzer.analysis import compute_return_metrics

out = Path(__file__).resolve().parent
def read(code):
    fname = 'research/tech/sz159819.csv' if code=='159819' else 'data/prices/'+code+'_SH.csv'
    return pd.read_csv(fname,parse_dates=['date'],index_col='date').close

prices=pd.DataFrame({c:read(c) for c in ['513100','512890','518880','513500','159819']}).dropna()
nv=pd.read_csv('research/tech/nav513100.csv',parse_dates=[0],index_col=0)['单位净值']
# 只作敏感性分析。以信号日往前两个共同交易日或更早的净值代替实时参考价。
proxy=prices['513100']/nv.reindex(prices.index,method='ffill').shift(2)-1.
signal=proxy.rolling(5).median().shift(1)
weights={'B':{'513100':.35,'512890':.35,'518880':.30},
         'B2':{'513100':.25,'159819':.10,'512890':.35,'518880':.30}}
methods=['不卖只补','季度5个百分点','每季回目标','每月5个百分点','涨20%减半','回撤10%减半','溢价估计15%减半']
def run(frame,plan,rule):
    w=weights[plan]
    codes=list(w)
    p=frame[codes]
    dates=p.index[61:]
    pxs=p.to_numpy()
    base=np.array(list(w.values()))
    month=_rebalance_dates(dates,'monthly')
    quarter=_rebalance_dates(dates,'quarterly')
    costs=Costs()
    qty=np.zeros(len(w),int)
    cash=100000.
    fees=0.
    flows=[]; values=[]; logs=[]; events=[]
    growth=[j for j in range(len(w)) if codes[j] in ('513100','159819')]
    # 固定收益与回撤规则按单只基金检查，仅覆盖增长仓位。
    reduced=np.zeros(len(w),bool)
    until=np.zeros(len(w),int)
    anchor=pxs[61].copy()
    peak=anchor.copy()
    for i,dt in enumerate(dates):
        px=pxs[61+i]; prior=pxs[60+i]
        if i:
            cash*=1.02**((dt-dates[i-1]).days/365.2425)
        add=3000 if i and dt in month else 0
        cash+=add
        flows.append(add if i else 100000)
        changed=[]
        if i:
            for j in growth:
                peak[j]=max(peak[j],prior[j])
                if reduced[j]:
                    if rule=='溢价估计15%减半':
                        back=signal[dt]<=.05
                    else:
                        back=i>=until[j]
                    if back:
                        reduced[j]=False
                        peak[j]=anchor[j]=prior[j]
                        changed.append(j)
                elif ((rule=='涨20%减半' and prior[j]>=1.2*anchor[j]) or
                      (rule=='回撤10%减半' and prior[j]<=.9*peak[j]) or
                      (rule=='溢价估计15%减半' and j==0 and signal[dt]>=.15)):
                    reduced[j]=True
                    until[j]=i+63
                    changed.append(j)
        for j in changed:
            events.append((dt,codes[j],'减仓' if reduced[j] else '恢复'))
        if dt in month or changed:
            budget=qty@prior+cash
            goal=base*np.where(reduced,.5,1)
            gap=goal*budget-qty*prior
            sell=((dt in (month if rule=='每月5个百分点' else quarter)) and rule!='不卖只补'
                  and (rule=='每季回目标' or np.abs(gap).max()>=.05*budget))
            for j in np.argsort(gap):
                if not sell and j not in changed:continue
                units=int(max(-gap[j],0)/prior[j]//100)*100
                if units:
                    value=units*px[j]; fee=costs.charge(value)
                    cash+=value-fee;qty[j]-=units;fees+=fee
                    logs.append((dt,codes[j],-units,px[j],fee))
            for j in np.argsort(-gap):
                if dt not in month and j not in changed:continue
                units=int(max(0.,min(cash,gap[j]))/prior[j]//100)*100
                while units and units*px[j]+costs.charge(units*px[j])>cash:units-=100
                if units:
                    value=units*px[j];fee=costs.charge(value)
                    qty[j]+=units;cash-=value+fee;fees+=fee
                    logs.append((dt,codes[j],units,px[j],fee))
        values.append(cash+qty@px)
        assert cash>=-1e-6 and min(qty)>=0
    nav=flow_nav(pd.Series(values,index=dates),pd.Series(flows,index=dates))
    m=compute_return_metrics(nav,initial=1.)
    cfs=[(d.date(),-v) for d,v in zip(dates,flows) if v]+[(dates[-1].date(),values[-1])]
    if rule=='季度5个百分点':
        ref,_=execute(frame,w,mode='full')
        assert abs(ref['value']-values[-1])<1e-5 and abs(ref['mdd']-m['max_drawdown'])<1e-7
    stats=dict(方案=plan,规则=rule,起始日=dates[0].date(),结束日=dates[-1].date(),累计投入=sum(flows),
        期末资产=values[-1],XIRR=_compute_xirr(cfs),最大回撤=m['max_drawdown'],卖出笔数=sum(t[2]<0 for t in logs),
        费用=fees,减仓信号=sum(e[2]=='减仓' for e in events),纳指份额=qty[0],期末现金=cash,
        期末纳指按净值估算=values[-1]-qty[0]*(px[0]-nv.loc[:dates[-1]].iloc[-1]))
    return stats,logs,events
if __name__=='__main__':
    rows=[]; trades=[];marks=[]
    for plan in weights:
        for rule in methods:
            for label,frame in [('全区间',prices),('前段',prices.loc[:'2024-12-31']),('后段',prices.iloc[prices.index.searchsorted('2025-01-01')-61:])]:
                stat,logs,events=run(frame,plan,rule)
                rows.append(dict(区间=label,**stat))
                if label=='全区间':
                    trades.extend([(plan,rule,*t) for t in logs])
                    marks.extend([(plan,rule,*t) for t in events])
    df=pd.DataFrame(rows)
    print(df.loc[df['区间']=='全区间'].round(4).to_string(index=False))
    print(df.pivot(index=['方案','规则'],columns='区间',values='XIRR').round(4))
    print([x for x in marks if x[1].startswith('溢价')])
    df.to_csv(out/'results.csv',encoding='utf-8-sig',index=False)
    pd.DataFrame(trades,columns=['方案','规则','日期','代码','份额','价格','费用']).to_csv(out/'trades.csv',encoding='utf-8-sig',index=False)
    pd.DataFrame(marks,columns=['方案','规则','日期','代码','信号']).to_csv(out/'events.csv',encoding='utf-8-sig',index=False)
