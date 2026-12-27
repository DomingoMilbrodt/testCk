"""Offline ETF exit study, Python 3.12 / pandas 2.2.3 / numpy."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
data=pd.read_csv(root/'market.csv',index_col=0,parse_dates=[0])
pe=pd.read_csv(root/'pe.csv',index_col=0)[['QQQ','AI']]
pe.index=pd.PeriodIndex(pe.index,freq='M')
assert pe.index.equals(pd.period_range('2016-01','2026-11',freq='M'))
assert data.index.is_unique and data.index.is_monotonic_increasing
assert (pe>0).all().all() and (data>0).all().all()
dates=data.index
N,A='513100','159819'
weights={'B':{N:.35,'512890':.35,'518880':.30},
         'B2':{N:.25,A:.10,'512890':.35,'518880':.30}}
base='季度'
rules={base:{}, '月度溢价风险2%':dict(limit=.02), '月度溢价风险3%':dict(limit=.03), '纳指PE':dict(assets='N'), 'AI_PE':dict(assets='A'),
       '两项PE':dict(assets='NA'), '溢价停买':dict(premium=.15,remain=1),
       '溢价减四分之一':dict(premium=.15,remain=.75), '溢价减半':dict(premium=.15),
       '溢价减半转AI':dict(premium=.15,switch=True),
       '两项PE与溢价减半':dict(assets='NA',premium=.15),
       'AI_PE与溢价减半':dict(assets='A',premium=.15)}

def charge(v):
    return max(5,.0003*v)+.0002*v

def xirr(days,flows,value):
    times=((days-days[0]).days.to_numpy()/365.)[flows>0]
    amounts=flows[flows>0]
    last=(days[-1]-days[0]).days/365.
    lo,hi=-.9999,10.
    for _ in range(80):
        r=(lo+hi)/2
        if amounts@((1+r)**(last-times))>value: hi=r
        else: lo=r
    return (lo+hi)/2

def latch(s,high,low):
    state=pd.Series(np.nan,index=s.index)
    state[s>=high]=1.
    state[s<=low]=0.
    return state.ffill().fillna(0).astype(bool)

@lru_cache(None)
def signals(assets='',high=.90,low=.70,delay=2,window=60,premium=None,remain=.5,lag=2,switch=False):
    rank=pe.rolling(window).rank(pct=True)
    # 例：1 月估值最早在 3 月使用。先在完整历史上计算状态。
    def align(s):
        return s.reindex(dates.to_period('M')-delay).set_axis(dates)
    na=align(latch(rank.QQQ,high,low)).eq(True) & ('N' in assets)
    ai=align(latch(rank.AI,high,low)).eq(True) & ('A' in assets)
    proxy=(data[N]/data.nav513100.shift(lag)-1).rolling(5).median().shift(max(1,3-lag))
    block=latch(proxy,premium or 99,.05)
    return pd.DataFrame({'纳指PE分位':align(rank.QQQ),'AI分位':align(rank.AI),
        '溢价估计':proxy,'纳指PE触发':na,'AI触发':ai,'纳指停买':block,
        N:np.minimum(np.where(na,.5,1),np.where(block,remain,1)),
        A:np.where(ai,.5,1)},index=dates)

def run(plan,label,params,start=61,stop=None,rate=.02,details=False,*,gold_factor=None,reserve=None,extra_targets=None,allocation=None,
        base_path=None,drawdown_rule=None,fee_fn=charge):
    w0=weights[plan].copy()
    if allocation is not None:
        if set(allocation)!=set(w0):
            raise ValueError("配置必须包含方案中的全部品种")
        w0={code:float(allocation[code]) for code in w0}
        if (not all(np.isfinite(x) and x>=0 for x in w0.values())
                or not 0<sum(w0.values())<=1+1e-9):
            raise ValueError("权重必须非负、有限，合计大于零且不超过100%")
    if params.get('switch'):w0.setdefault(A,0.)
    codes=list(w0)
    px=data[codes].to_numpy()
    w=np.array(list(w0.values()))
    days=dates[start:stop]
    limit=params.get('limit')
    s=signals(**{k:v for k,v in params.items() if k!='limit'}).iloc[start:stop]
    factors=s[[N,A]].to_numpy()
    block=s['纳指停买'].to_numpy()
    goals=np.tile(w,(len(days),1))
    if base_path is not None:
        if allocation is not None or params.get("switch") or limit is not None:
            raise ValueError("动态配置不能同时使用固定配置或替换规则")
        goals=base_path.loc[days,codes].to_numpy(dtype=float,copy=True)
        if (goals.shape!=(len(days),len(codes)) or not np.isfinite(goals).all()
                or (goals<0).any() or (goals.sum(axis=1)>1+1e-9).any()):
            raise ValueError("动态权重必须非负、有限且合计不超过100%")
    goals[:,0]*=factors[:,0]
    if A in codes:
        goals[:,codes.index(A)]*=factors[:,1]
        if params.get('switch'):
            goals[:,codes.index(A)]+=w[0]-goals[:,0]
    if limit:
        # 只在月初检查。上限下调期间暂停加仓，解除上限后按正常日程补仓。
        first=~days.to_period('M').duplicated()
        spread=s['溢价估计'].where(first).ffill().clip(lower=1e-9)
        cap=limit*(1+spread)/spread
        goals[:,0]=np.minimum(w[0],cap)
        block=goals[:,0]<w[0]
    if gold_factor is not None:
        # 黄金目标倍数由外部信号提供，索引为可执行日期。
        scale=gold_factor.reindex(days)
        if not scale.between(0,1).all():
            raise ValueError("黄金仓位倍数缺失或超出范围")
        goals[:,codes.index("518880")]*=scale.to_numpy()
    if extra_targets is not None:
        # 新增目标只能占用减仓腾出的权重，停买期间禁止调高纳指目标。
        extra=extra_targets.loc[days,codes].to_numpy(dtype=float)
        if not np.isfinite(extra).all() or (extra<0).any() or (extra[block,0]>0).any():
            raise ValueError("加仓目标缺失、负值或违反纳指停买约束")
        goals+=extra
        if (goals.sum(axis=1)>1+1e-9).any():
            raise ValueError("加仓超过可用目标权重")
    assert (goals.sum(axis=1)<=1+1e-9).all()
    changes=np.vstack([np.zeros(len(codes),bool),np.diff(goals,axis=0)!=0])
    months=~days.to_period('M').duplicated()
    quarters=~days.to_period('Q').duplicated()
    trade=months|changes.any(axis=1)
    flows=np.where(months,3000.,0.)
    flows[0]=100000.
    growth=(1+rate)**(np.diff(days.to_numpy(),prepend=days[0].to_datetime64())/np.timedelta64(1,'D')/365.2425)
    cash=fees=0.
    qty=np.zeros(len(w),int)
    logs=[]
    value=np.empty(len(days))
    unit=high=1.
    for i,dt in enumerate(days):
        if drawdown_rule is not None:
            # 用上一交易日收盘后的账户净值决定当日风险仓位，新增资金不改变回撤。
            scale=drawdown_rule(1-unit/high)
            if not 0<=scale<=1:
                raise ValueError("风险仓位倍数须在0和1之间")
            goals[i]*=scale
            if i:
                changes[i]=goals[i]!=goals[i-1]
                trade[i]=months[i] or changes[i].any()
        p=px[start+i]
        cash=cash*growth[i]+flows[i]
        # 上一日持仓估值含应收分红。到账时只改变可用现金，不重复计入资产。
        parked = 0.
        if reserve is not None:
            parked, paid = reserve.open_day(dt)
            cash += paid
            parked -= paid
        if trade[i]:
            prior=px[start+i-1]
            gap=goals[i]*(qty@prior+cash+parked)-qty*prior
            for j in np.argsort(gap):
                if not (quarters[i] or changes[i,j]):continue
                units=int(max(-gap[j],0)/prior[j]//100)*100
                if units:
                    v=units*p[j];fee=fee_fn(v)
                    cash+=v-fee;qty[j]-=units;fees+=fee
                    logs.append((plan,label,dt,codes[j],-units,p[j],fee))
            if reserve is not None:
                reduced = goals[i].sum() < 1 - 1e-9
                need = 0.
                for j in range(len(w)):
                    if (months[i] or changes[i,j]) and not (j==0 and block[i]):
                        order = int(max(0,gap[j])/prior[j]//100)*100*prior[j]
                        if order:
                            need += order + fee_fn(order)
                cash += reserve.release(need-cash, reduced)
            for j in np.argsort(-gap):
                if not (months[i] or changes[i,j]) or (j==0 and block[i]):continue
                units=int(max(0,min(cash,gap[j]))/prior[j]//100)*100
                while units and units*p[j]+fee_fn(units*p[j])>cash:units-=100
                if units:
                    v=units*p[j];fee=fee_fn(v)
                    qty[j]+=units;cash-=v+fee;fees+=fee
                    logs.append((plan,label,dt,codes[j],units,p[j],fee))
            if reserve is not None:
                cash -= reserve.invest(cash, reduced)
            assert cash>=-1e-6 and min(qty)>=0
        value[i]=cash+qty@p
        if reserve is not None:
            value[i] += reserve.close_day(cash)
        if drawdown_rule is not None:
            prior_value=value[i-1] if i else 0.
            unit*=1+(value[i]-(prior_value+flows[i]))/(prior_value if i else flows[i])
            high=max(high,unit)
    previous=np.r_[0,value[:-1]]
    nav=np.cumprod(1+(value-(previous+flows))/np.where(previous>0,previous,flows))
    dd=nav/np.maximum.accumulate(np.maximum(nav,1))-1
    summary=dict(方案=plan,规则=label,开始=days[0],结束=days[-1],投入=flows.sum(),
        期末资产=value[-1],XIRR=xirr(days,flows,value[-1]),最大回撤=dd.min(),谷底=days[dd.argmin()],
        卖出笔数=sum(t[4]<0 for t in logs),费用=fees,现金=cash,纳指份额=qty[0],
        纳指市值占比=qty[0]*p[0]/value[-1])
    if details:return summary,logs,nav
    return summary

def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(root/(name+'.csv'),encoding='utf-8-sig',index=False)
    return df

def episodes():
    all_signals=signals(**rules['两项PE与溢价减半']).iloc[61:]
    save(all_signals.reset_index(),'signals')
    events=[]
    for col,asset in [('纳指PE触发',N),('AI触发',A),('纳指停买',N)]:
        state=all_signals[col]
        p=data.loc[state.index,asset]
        onset=state[state & ~state.shift(fill_value=False)].index
        finish=state[~state & state.shift(fill_value=False)].index
        for i,start in enumerate(onset):
            end=finish[i] if i<len(finish) else p.index[-1]
            x=p[start:end]/p[start]-1
            events.append(dict(信号=col,代码=asset,执行日=start,结束日=end,是否已恢复=i<len(finish),
                起价=p[start],终价=p[end],持有涨跌=x.iloc[-1],期间相对起点最高=x.max(),
                期间相对起点最低=x.min(),现金涨幅=1.02**((end-start).days/365.2425)-1))
    save(events,'episodes')

def cases():
    for plan in weights:
        for name,config in rules.items():
            if plan=='B' and 'A' in config.get('assets',''):continue
            yield plan,name,config

def full():
    rows=[];logs=[];stress=[]; paths={'日期':dates[61:]}
    for plan,name,config in cases():
        record,trades,nav=run(plan,name,config,details=True)
        logs+=trades
        paths[plan+'_'+name]=nav
        rows.append(record)
        if name==base:
            assert abs(record['期末资产']-{'B':441888.03875,'B2':439979.25149}[plan])<.01
            assert abs(record['最大回撤']-{'B':-.127689825,'B2':-.127770275}[plan])<1e-7
        for premium in [0,.05,.10,.15,data[N].iloc[-1]/data.nav513100.iloc[-1]-1,.25]:
            delta=record['纳指份额']*(data.nav513100.iloc[-1]*(1+premium)-data[N].iloc[-1])
            stress.append(dict(方案=plan,规则=name,假设期末溢价=premium,期末资产=record['期末资产']+delta,变动=delta))
    save(paths,'paths')
    save(stress,'stress')
    save(pd.DataFrame(logs,columns=['方案','规则','交易日','代码','份额','收盘价','成本']),'trades')
    df=save(rows,'results')
    print(df[['方案','规则','期末资产','XIRR','最大回撤','纳指份额']].round(5).to_string(index=False))

def variants():
    rows=[]
    for plan in weights:
        for asset in (['N','A'] if plan=='B2' else ['N']):
            for window in (36,60):
                for delay in (1,2,3):
                    for high in (.85,.9,.95):
                        for low in (.60,.70,.80):
                            cfg=dict(assets=asset,window=window,delay=delay,high=high,low=low)
                            rows.append(dict(**cfg,**run(plan,asset,cfg)))
        for lag in (0,1,2,3):
            for premium in (.08,.10,.12,.15,.18,.20):
                for switch in (False,True):
                    cfg=dict(lag=lag,premium=premium,switch=switch)
                    b=signals(**cfg)['纳指停买'].iloc[61:]
                    rows.append(dict(**cfg,首次触发=b[b].index.min(),触发次数=int((b&~b.shift(fill_value=False)).sum()),
                        **run(plan,'转AI' if switch else '溢价',cfg)))
        for lag in (0,1,2,3):
            for limit in (.02,.03,.04):
                cfg=dict(lag=lag,limit=limit)
                rows.append(dict(**cfg,**run(plan,'月度风险',cfg)))
    save(rows,'sensitivity')
    save([dict(现金收益=rate,**run(plan,k,v,rate=rate)) for plan,k,v in cases() for rate in (0.,.02,.04)],'cash_rate')

def rolling():
    spans=[('前段',61,dates.searchsorted('2025-01-01')),('后段',dates.searchsorted('2025-01-01'),None)]
    for d in dates[61:][~dates[61:].to_period('M').duplicated()]:
        stop=d.to_period('M')+24
        if stop>dates[-1].to_period('M'):break
        spans.append(('滚动24个月',dates.get_loc(d),dates.searchsorted(stop.start_time)))
    assert len(spans)==35
    x=save([dict(区间=span,**run(plan,k,v,start,stop)) for span,start,stop in spans
            for plan,k,v in cases()],'windows')
    rows=[]
    for plan in weights:
        y=x[(x.方案==plan)&(x.区间=='滚动24个月')]
        for col in ('XIRR','最大回撤'):
            mat=y.pivot(index='开始',columns='规则',values=col)
            for k in mat:
                diff=mat[k]-mat[base]
                rows.append(dict(方案=plan,指标=col,规则=k,改善=(diff>1e-8).sum(),
                    持平=(diff.abs()<=1e-8).sum(),变差=(diff< -1e-8).sum(),差值中位数=diff.median()))
    save(rows,'rolling_summary')

if __name__=='__main__':
    episodes()
    full()
    variants()
    rolling()
