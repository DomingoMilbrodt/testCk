"""组合回撤后释放现金。每个账户按自身上一日收盘净值独立产生信号。"""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"cash"))
import cash as c

D, b, FIRST = c.D, c.b, c.FIRST
SOURCES = ("固定","双信号","红利余款")
METHODS = ("不加仓","立即","分档","分时","反弹","常投")
CAPS = np.array([.5,.2,.35,.5,0.])


class Trigger:
    def __init__(self,method,levels=(.05,.08,.10),interval=5,bounce=.02,reset=0.,enabled_from=0):
        if (method not in METHODS or len(levels)!=3 or
                not 0<=reset<levels[0]<levels[1]<levels[2]<1 or
                not 0<bounce<1 or interval<1):
            raise ValueError("无效的加仓规则")
        self.method,self.levels = method,levels
        self.interval,self.bounce,self.reset = interval,bounce,reset
        self.enabled_from = enabled_from
        self.high = self.low = 1.
        self.stage = self.cycle = 0
        self.start = None

    def step(self,k,nav):
        self.high = max(self.high,nav)
        dd = 1-nav/self.high
        if k<self.enabled_from:
            return dd,0
        if self.start is not None and dd<=self.reset+1e-12:
            self.stage,self.start = 0,None
        if self.start is None and dd>=self.levels[0]-1e-12:
            self.start,self.low = k,nav
            self.cycle += 1
        if self.start is not None:
            self.low = min(self.low,nav)
            if self.method=="立即":
                self.stage = 3
            elif self.method=="分档":
                self.stage = max(self.stage,sum(dd>=level-1e-12 for level in self.levels))
            elif self.method=="分时":
                self.stage = min(3,1+(k-self.start)//self.interval)
            elif self.method=="反弹" and nav>=self.low*(1+self.bounce)-1e-12:
                self.stage = 3
        return dd,3 if self.method=="常投" else self.stage


@lru_cache(None)
def paths(source,budget):
    """low 是未加仓目标，high 是全部释放时目标。"""
    if source not in SOURCES or not 0<budget<=.30:
        raise ValueError("预留或可释放比例应在 0 至 30% 之间")
    base = c.BASE.copy()
    if source!="红利余款":
        level = budget if source=="固定" else .20
        low = c.allocation(source,level,"现金",60,.20)[0]
        # 双信号最多释放 budget，单品风险信号与红利限仓造成的现金不可动用。
        diff = np.maximum(0.,(base-low).sum(axis=1))
        portion = np.minimum(1.,budget/np.maximum(diff,1e-12))
        return low,low+(base-low)*portion[:,None]
    # 只用红利目标被截去的部分，按其余合格资产的目标比例分配。
    high = base.copy()
    spare = (b.BASE["512890"]-.35).clip(lower=0).to_numpy()
    blocked = b.SIGNALS.AI触发.to_numpy()
    for k in np.flatnonzero(spare>1e-12):
        amount = min(budget,spare[k])
        weights = base[k].copy()
        weights[2] = 0.
        if b.BLOCK[k]:
            weights[0] = 0.
        if blocked[k]:
            weights[1] = 0.
        for _ in range(3):
            weights[high[k]>=CAPS-1e-12] = 0.
            if weights.sum()==0 or amount<1e-12:
                break
            extra = np.minimum(CAPS-high[k],amount*weights/weights.sum())
            high[k] += extra
            amount -= extra.sum()
    return base,high


class Account:
    freq = "M"

    def __init__(self,source,low,high,trigger):
        self.source,self.low,self.high,self.trigger = source,low,high,trigger
        self.history = []
        self.stage = 0

    def target(self,k,nav,goal):
        dd,stage = self.trigger.step(k,nav)
        self.delta = stage-self.stage
        self.stage = stage
        increase = (self.high[k]-goal)*(stage/3)
        self.extra = increase
        updated = goal+increase
        # 月初用新目标再平衡。月中只允许购买本次新增权重，费用计入预算。
        limit = np.full(5,np.inf)
        floor = 0.
        if self.delta>0 and not c.MONTH[k]:
            limit = (self.high[k]-goal)*(self.delta/3)
            limit = np.maximum(limit,0.)
            floor = max(0.,1.-updated.sum())
        elif increase.sum()>1e-12:
            floor = max(0.,1.-updated.sum())
        self.history.append((nav,dd,self.trigger.cycle,self.trigger.start is not None,
                             stage,self.delta,increase.sum()))
        return updated,limit,floor

    def masks(self,k,first,month,quarter,delta,goal):
        sell,buy = c.POLICY.masks(k,first,month,quarter,delta,goal)
        # 固定现金目标的常规执行与上一轮主动减仓相同，双信号沿用普通卖出门槛。
        if self.source=="固定" and month and (c.BASE[k]-goal).sum()>1e-12:
            sell[:] = True
        if self.delta>0:
            buy |= self.extra>1e-12
        # 恢复时撤销加仓目标。卖出仍遵循正常月度纪律和风险信号。
        return sell,buy


def run(source="固定",method="分档",budget=.10,*,start=FIRST,stop=None,
        levels=(.05,.08,.10),interval=5,bounce=.02,reset=0.,enabled_from=0,detail=False,**kwargs):
    trigger = Trigger(method,levels,interval,bounce,reset,enabled_from)
    low,high = paths(source,budget)
    account = Account(source,low,high,trigger)
    r,t,o = b.simulate("超额",.35,0.,"现金",policy=account,target_path=low,
                       daily_target=account.target,start=start,stop=stop,detail=True,**kwargs)
    history = pd.DataFrame(account.history,index=t.index,
        columns=["前日净值","前日回撤幅度","轮次","回撤中","已释放档数","档数变化","额外目标"])
    np.testing.assert_allclose(history.前日净值,np.r_[1.,t.净值.values[:-1]],rtol=1e-10)
    np.testing.assert_allclose(history.前日回撤幅度,np.r_[0.,-t.回撤.values[:-1]],atol=1e-10)
    t = t.join(history)
    t["未释放现金目标"] = (1-low[start:stop].sum(axis=1)).clip(min=0)
    buy = o[o.份额>0]
    t["当日买入额"] = (buy.份额*buy.价格).groupby(buy.日期).sum().reindex(t.index,fill_value=0.)
    fired = (t.档数变化>0) & (method!="常投")
    active = t.额外目标>1e-12
    row = dict(来源=source,方式=method,额度=budget,开始=r["开始"],结束=r["结束"],投入=r["投入"],
               期末资产=r["期末资产"],XIRR=r["XIRR"],最大回撤=r["最大回撤"],谷底=r["谷底"],
               年化波动=r["年化波动"],实际现金均值=r["现金均值"],笔数=r["笔数"],费用=r["费用"],
               触发轮次=trigger.cycle,释放信号=fired.sum(),释放当日有额度=(active&fired).sum(),
               有额外目标天数=active.sum(),额外目标均值=t.额外目标.mean(),
               最深信号档=sum(t.前日回撤幅度.max()>=level-1e-12 for level in levels))
    return (row,t,o) if detail else row


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",choices=SOURCES,default="固定")
    parser.add_argument("--method",choices=METHODS,default="分档")
    parser.add_argument("--budget",type=float,default=.10)
    parser.add_argument("--reset",type=float,default=0.)
    parser.add_argument("--interval",type=int,default=5)
    parser.add_argument("--bounce",type=float,default=.02)
    parser.add_argument("--out",help="输出路径前缀")
    args = parser.parse_args()
    row,table,orders = run(args.source,args.method,args.budget,interval=args.interval,
                           bounce=args.bounce,reset=args.reset,detail=True)
    print(pd.Series(row).to_string())
    if args.out:
        table.to_csv(args.out+"_daily.csv",encoding="utf-8-sig",float_format="%.10g")
        orders.to_csv(args.out+"_orders.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
