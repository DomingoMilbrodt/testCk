from pathlib import Path
import numpy as np, pandas as pd
from etf_analyzer.backtest import backtest_rebalanced_portfolio
from etf_analyzer.execution import execute
base=Path(__file__).resolve().parent
paths={'513100':'513100_SH','512890':'512890_SH','518880':'518880_SH','588000':'588000_SH','159915':'159915_SZ','515000':'sh515000','512480':'sh512480','515050':'sh515050','159819':'sz159819'}
names={'513100':'国泰纳指','512890':'红利低波','518880':'黄金','588000':'科创50','159915':'创业板','515000':'科技龙头','512480':'半导体','515050':'5G通信','159819':'人工智能','NAV':'纳指净值参照','cash':'现金2%'}
def read(x):
 f=Path('data/prices')/(x+'.csv') if '_' in x else base/(x+'.csv')
 c=pd.read_csv(f,parse_dates=['date'],index_col='date').close
 assert c.index.is_unique and c.index.is_monotonic_increasing and c.min()>0
 return c
allc=pd.DataFrame({k:read(v) for k,v in paths.items()})
raw=allc.dropna().loc['2022-03-31':].copy()
n=pd.read_csv(base/'nav513100.csv',parse_dates=[0],index_col=0)['单位净值'].sort_index()
# A股收盘前已经结束的最近美股交易日（事后分析用，非可成交净值）
raw['NAV']=n.reindex(raw.index-pd.Timedelta(days=1),method='ffill').values
raw['cash']=1.02**((raw.index-raw.index[0]).days/365.2425)
p=raw.loc['2022-04-01':].copy()
print('sample',len(p),p.index.min(),p.index.max(),p.iloc[[0,-1]])
r=raw.pct_change().dropna()
weekly=raw.resample('W-FRI').last().dropna().iloc[1:].pct_change(fill_method=None).dropna()
monthly=raw.resample('ME').last().iloc[:-1].pct_change().dropna()
print('monthly',len(monthly),monthly.index.min(),monthly.index.max())
roll=r.rolling(120).corr(r['513100']).dropna(how='all')
ind=pd.DataFrame({'名称':pd.Series(names),'日相关_场内':r.corr()['513100'],'周相关_场内':weekly.corr()['513100'],'月相关_场内':monthly.corr()['513100'],'月相关_净值':monthly.corr()['NAV'],'周相关_净值':weekly.corr()['NAV'],'月度同涨跌':monthly.apply(lambda s:(s*monthly['513100']>0).mean()),'净值上涨月中下跌数':monthly[monthly.NAV>0].lt(0).sum(),'年化波动':r.std()*np.sqrt(252),'年化跟踪偏差波动_净值':monthly.sub(monthly.NAV,axis=0).std()*np.sqrt(12),'单品最大回撤':(p/p.cummax()-1).min(),'120日相关最低':roll.min(),'120日相关最高':roll.max(),'与红利日相关':r.corr()['512890']})
ind["最近120日场内"]=r.tail(120).corr()['513100']
ind["最近120日净值"]=r.tail(120).corr()['NAV']
ind["最近12整月净值"]=monthly.tail(12).corr()['NAV']
ind["净值月度同方向"]=monthly.apply(lambda s:(s*monthly.NAV>0).mean())
ind["月度相关_当月末中美各自收盘"]=monthly.corrwith(n.resample("ME").last().pct_change())
print('NAV positive months',sum(monthly.NAV>0));print(ind.round(3).to_string())
ann=raw.resample("YE").last().pct_change().fillna(raw.loc["2022"].iloc[-1]/raw.iloc[0]-1)
ann.index=ann.index.year
ann.to_csv(base/"annual.csv",encoding='utf-8-sig',float_format='%.7f')
print('yearly returns', (raw.resample("YE").last().pct_change().fillna(raw.loc["2022"].iloc[-1]/raw.iloc[0]-1)).round(3).to_string())
ind.to_csv(base/'correlations.csv',encoding='utf-8-sig',float_format='%.6f')
monthly.to_csv(base/'monthly.csv',encoding='utf-8-sig',float_format='%.7f')
p.to_csv(base/'series.csv',encoding='utf-8-sig')
plans={}
for c in ['513100','NAV','588000','159915','515000','512480','515050','159819','cash']:
 plans['35%'+names[c]]={c:.35}
for c in ['588000','515000','159819','515050','cash']:
 for n in ['513100','cash','NAV']:
  if c!=n: plans['25%'+names[n]+'+10%'+names[c]]={n:.25,c:.1}
plans['17.5%科创50+17.5%科技龙头']={'588000':.175,'515000':.175}
summary=[];navs={}
for label,leg in plans.items():
 w={**leg,'512890':.35,'518880':.30}
 stats=backtest_rebalanced_portfolio(p,w,name=label)
 navs[label]=stats.nav
 x=stats.metrics
 row={'方案':label,'累计收益':x['total_return'],'年化收益':x['cagr'],'年化波动':x['ann_volatility'],'最大回撤':x['max_drawdown'],'夏普':x['sharpe']}
 for start,end,tag in [('2022-04-01','2024-12-31','前段'),('2025-01-01','2026-12-25','后段')]:
  y=backtest_rebalanced_portfolio(p.loc[start:end],w,name=label).metrics
  row[tag+'年化']=y['cagr'];row[tag+'回撤']=y['max_drawdown']
 summary.append(row)
out=pd.DataFrame(summary).set_index('方案')
print(out.round(4).to_string());out.to_csv(base/'plans.csv',encoding='utf-8-sig',float_format='%.6f')
daily=pd.DataFrame(navs)
daily.to_csv(base/'portfolios.csv',encoding='utf-8-sig',float_format='%.7f')
t=daily.resample('ME').last().iloc[:-1].pct_change(12).dropna()
print('12m windows',len(t));print(pd.DataFrame({'worst':t.min(),'best':t.max(),'beatNAV':t.gt(t['35%纳指净值参照'],axis=0).sum()}).round(3))
# 复用原项目相同的共同交易日、整手交易与费用假设
allc['513500']=read('513500_SH')
actual=[]
for label,leg in plans.items():
 if not set(leg)<={'513100','588000','159915','159819'}:continue
 x,orders=execute(allc.dropna(),{**leg,'512890':.35,'518880':.3},mode='full')
 actual.append(dict(label=label,**x))
print(pd.DataFrame(actual).round(4).to_string(index=False))
pd.DataFrame(actual).to_csv(base/'account.csv',encoding='utf-8-sig',index=False)

assert abs(out.iloc[0]['年化收益']-.1522)<.0001
assert abs(actual[0]['value']-433347.5972)<.01
assert len(monthly)==56
assert (raw.iloc[1:].eval('NAV > 0')).all()
