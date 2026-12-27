"""动态现金目标与纳指溢价减仓资金的去向。离线读取上一轮行情。"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"rebalance"))
from bands import Policy, b

D, FIRST, CUT = b.DATES, b.FIRST, b.CUT
BASE = b.targets("超额",.35,0.,"现金")
POLICY = Policy("M",.05,topup=True,all_caps=True)
MONTH = ~D.to_period("M").duplicated()
TRIGGERS = ("估值","趋势","波动")
RULES = ("原组合","固定",*TRIGGERS,"双信号","分档")
PARK = {"现金":None,"5年":4,"10年":4,"黄金":3,"AI":1,"红利":2}
START = int(np.flatnonzero(b.BLOCK)[0])


def indicators(prices, pe, look=60, threshold=.20):
    """等权三只股票 ETF 作风险温度计。执行日只用此前行情与已滞后估值。"""
    equity = prices[["513100","159819","512890"]]
    prior = equity.shift()
    below = (prior<prior.rolling(look).mean()).sum(axis=1)
    vol = equity.pct_change().mean(axis=1).shift().rolling(20).std()*np.sqrt(252)
    monthly = ~equity.index.to_period("M").duplicated()
    frame = pd.DataFrame({"低于均线数":below,"年化波动":vol,
                          "纳指估值分位":pe.纳指PE分位,"AI估值分位":pe.AI分位,
                          "估值":pe.纳指PE触发 | pe.AI触发,"趋势":below>=2}).loc[monthly].copy()
    frame["波动"] = b.dyn.study.latch(frame.年化波动,threshold,threshold-.05)
    frame["信号数"] = frame[list(TRIGGERS)].sum(axis=1)
    return frame.reindex(equity.index,method="ffill")


@lru_cache(None)
def signals(look=60,threshold=.20):
    return indicators(b.dyn.PRICE,b.dyn.study.signals(assets="NA"),look,threshold)


def floors(rule,level,ind):
    if not np.isfinite(level) or not 0<=level<=.60:
        raise ValueError("现金比例须在 0 到 60% 之间")
    if rule=="原组合":
        return np.zeros(len(ind))
    if rule=="固定":
        return np.full(len(ind),level)
    if rule in TRIGGERS:
        return level*ind[rule].to_numpy(dtype=float)
    if rule=="双信号":
        return level*(ind.信号数>=2).to_numpy()
    if rule=="分档":
        return level*np.minimum(ind.信号数.to_numpy()/2,1.)
    raise ValueError(rule)


def route(base, blocked, ai_high, park):
    """只转移停买带来的目标差额，其他来源的现金不动。"""
    result = base.copy()
    j = PARK[park]
    if j is None:
        return result
    # 513100 在停买时恰好减半，因此减去的比例等于剩下的目标。
    amount = np.where(blocked,base[:,0],0.)
    if j!=4:
        room = np.maximum([.50,.20,.35,.50][j]-base[:,j],0.)
        amount = np.minimum(amount,room)
        if j==1:
            amount = np.where(ai_high,0.,amount)
    result[:,j] += amount
    return result


@lru_cache(None)
def allocation(rule,level,park,look,threshold):
    ind = signals(look,threshold)
    floor = floors(rule,level,ind)
    raw = route(BASE,b.BLOCK,b.SIGNALS.AI触发.to_numpy(),park)
    scale = np.minimum(1.,(1.-floor)/raw.sum(axis=1))
    scale[scale>1-1e-12] = 1.
    goal = raw*scale[:,None]
    return goal,floor,scale,raw


class CashPolicy:
    freq = "M"

    def __init__(self,scale,park,fast,raw):
        self.scale = scale
        self.asset = PARK[park]
        self.fast = fast
        self.assigned = np.zeros(len(D),bool) if self.asset is None else raw[:,self.asset]>BASE[:,self.asset]+1e-12

    def masks(self,k,first,month,quarter,delta,goal):
        sell,buy = POLICY.masks(k,first,month,quarter,delta,goal)
        if self.fast and month and self.scale[k]<1-1e-12:
            sell[:] = True
        if self.asset is not None and k and (self.assigned[k]!=self.assigned[k-1] or (month and self.assigned[k])):
            # 停买或恢复时及时调整被替代品种；停买期间每月核对其目标。
            sell[self.asset] = buy[self.asset] = True
        return sell,buy


def run(rule="原组合",level=.20,park="现金",*,start=FIRST,stop=None,look=60,threshold=.20,
        fast=True,detail=False,**options):
    goal,floor,scale,raw = allocation(rule,level,park,look,threshold)
    fund = park if park in b.BONDS else "现金"
    policy = CashPolicy(scale,park,fast,raw)
    r,t,o = b.simulate("超额",.35,0.,fund,policy=policy,target_path=goal,
                       start=start,stop=stop,detail=True,**options)
    periods = slice(start,stop)
    t["现金门槛"] = floor[periods]
    t["风险倍数"] = scale[periods]
    t["原有现金目标"] = (1-raw[periods].sum(axis=1)).clip(min=0.)
    t["额外现金目标"] = (t.目标现金-t.原有现金目标).clip(lower=0.)
    active = t.风险倍数 < 1-1e-12
    row = dict(规则=rule,门槛=level if rule!="原组合" else 0.,停买用途=park,主动减仓=fast,
               开始=t.index[0],结束=t.index[-1],投入=r["投入"],期末资产=r["期末资产"],
               XIRR=r["XIRR"],最大回撤=r["最大回撤"],谷底=r["谷底"],年化波动=r["年化波动"],
               费用=r["费用"],笔数=len(o),卖出笔数=(o.份额<0).sum(),
               目标现金均值=t.目标现金.mean(),实际现金均值=t.实际现金.mean(),
               平均追加现金目标=t.额外现金目标.mean(),追加现金天数=active.sum(),
               追加现金次数=(active & ~active.shift(fill_value=False)).sum(),
               期末现金=t.实际现金.iloc[-1],期末纳指份额=r["期末纳指份额"],
               国债笔数=r["国债笔数"])
    return (row,t,o) if detail else row


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rule",choices=RULES,default="原组合")
    parser.add_argument("--level",type=float,default=.20,help="现金门槛，0.20 代表 20%%")
    parser.add_argument("--park",choices=PARK,default="现金")
    parser.add_argument("--slow",action="store_true",help="额外目标仍沿用普通卖出门槛")
    parser.add_argument("--rate",type=float,default=.02,help="现金假设年利率")
    parser.add_argument("--out",help="输出文件名前缀")
    args = parser.parse_args()
    row,table,orders = run(args.rule,args.level,args.park,fast=not args.slow,rate=args.rate,detail=True)
    print(pd.Series(row).to_string())
    if args.out:
        table.to_csv(args.out+"_daily.csv",encoding="utf-8-sig",float_format="%.10g")
        orders.to_csv(args.out+"_orders.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
