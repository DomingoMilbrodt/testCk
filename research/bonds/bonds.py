"""红利低波目标上限与国债 ETF 的离线整手模拟。"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "dynamic"))
import dynamic as dyn
from idle import QUOTES, DIV

DATES, FIRST, CUT = dyn.DATES, dyn.FIRST, dyn.CUT
SIGNALS = dyn.study.signals(**dyn.EXITS)
BLOCK = SIGNALS["纳指停买"].to_numpy()
BONDS = {"5年":"511010", "10年":"511260"}
NAMES = ["纳指", "AI", "红利低波", "黄金", "国债"]
RAW = dyn.path("erc")
BASE = dyn.capped(60,"M",0,0.,.5)
MODES = ("重分配", "超额", "固定")
FUNDS = ("现金", *BONDS)
PRICE = {code:np.column_stack([dyn.PRICE.to_numpy(),QUOTES[code]])
         for code in BONDS.values()}
assert all(np.isfinite(x).all() and (x>0).all() for x in PRICE.values())


@lru_cache(None)
def targets(mode, cap, share, fund, freq="M"):
    """先分配防守资产，再计算四只原基金的目标，最后叠加停买和估值。"""
    if (mode not in MODES or fund not in FUNDS or not .2 <= cap <= .5
            or not 0 <= share <= .4 or (mode!="固定" and share)
            or (mode=="重分配" and fund!="现金")):
        raise ValueError("配置组合无效")
    if freq not in ("M","Q"):
        raise ValueError("目标只支持月度或季度更新")
    raw = RAW if freq=="M" else dyn.path("erc",60,freq)
    base = BASE if freq=="M" else dyn.capped(60,freq,0,0.,.5)
    weights = np.full((len(DATES),5),np.nan)
    for i in np.flatnonzero(~DATES.to_period(freq).duplicated() & (np.arange(len(DATES))>=FIRST)):
        if mode=="超额":
            w = base.iloc[i].to_numpy(copy=True)
            reserve = max(w[2]-cap,0.)
            w[2] -= reserve
        else:
            reserve = share
            limits = np.array([.50,.20,cap,.50])/(1-reserve)
            w = dyn.apply_caps(raw.iloc[i].to_numpy(),limits)*(1-reserve)
        weights[i,:4] = w
        weights[i,4] = reserve if fund!="现金" else 0.
    w = pd.DataFrame(weights,index=DATES).ffill().to_numpy(copy=True)
    w[:,:2] *= SIGNALS[dyn.CODES[:2]].to_numpy()
    live = w[FIRST:]
    assert np.isfinite(live).all() and live.min()>=0 and live.sum(axis=1).max()<=1+1e-10
    return w


def simulate(mode="重分配", cap=.50, share=0., fund="现金", *, start=FIRST, stop=None,
             rate=.02, cost=1., size=1., monthly=False, detail=False, policy=None, target_path=None, daily_target=None,
             initial=100000., monthly_in=3000.):
    """从空仓开始。债券除息日记录应收，发放后才能用于交易。"""
    if not FIRST<=start<(stop or len(DATES))<=len(DATES) or initial<=0 or monthly_in<0 or size<=0 or cost<0 or rate<=-1:
        raise ValueError("起止日期、资金或费用无效")
    days = DATES[start:stop]
    code = BONDS.get(fund,"511010")  # 纯现金组国债目标恒为零
    prices, dividends = PRICE[code], DIV[code]
    if monthly and policy is not None:
        raise ValueError("额外月卖与自定义交易规则不可同时使用")
    freq = "M" if policy is None else policy.freq
    if target_path is None:
        goal = targets(mode,cap,share,fund,freq)[start:stop]
    else:
        path = np.asarray(target_path,dtype=float)
        if path.shape!=(len(DATES),5):
            raise ValueError("目标路径必须与完整行情日期和品种对齐")
        goal = path[start:stop]
        if (not np.isfinite(goal).all() or (goal<0).any() or (goal.sum(axis=1)>1+1e-10).any()
                or (fund not in BONDS and (goal[:,4]>0).any())):
            raise ValueError("目标仓位或国债品种无效")
    changes = np.vstack([np.zeros(5,bool),np.diff(goal,axis=0)!=0])
    months = ~days.to_period("M").duplicated()
    quarters = ~days.to_period("Q").duplicated()
    flow = np.where(months,monthly_in,0.)*size
    flow[0] = initial*size
    growth = (1+rate)**(np.diff(days.values,prepend=days.values[0])/np.timedelta64(1,"D")/365.2425)
    units = np.zeros(5,dtype=int)
    positions = np.empty_like(goal)
    cash_book = np.zeros((len(days),3))
    cash = fees = income = 0.
    pending, orders = {}, []
    if daily_target is not None:
        goal = goal.copy()
        unit,previous_value = 1.,0.
    for i,dt in enumerate(days):
        k = start+i
        if daily_target is not None:
            # 只传递截至前一收盘的单位净值。回调不得改变缓存的目标路径。
            goal[i],buy_limit,cash_floor = daily_target(k,unit,goal[i].copy())
            if not 0<=cash_floor<=1 or buy_limit.shape!=(5,) or not (buy_limit>=0).all():
                raise ValueError("买入预算无效")
            if (not np.isfinite(goal[i]).all() or goal[i].min()<0 or goal[i].sum()>1+1e-10
                    or (fund not in BONDS and goal[i,4]>0)):
                raise ValueError("动态目标无效")
            if i:
                changes[i] = goal[i]!=goal[i-1]
        p = prices[k]
        cash = cash*growth[i]+flow[i]+pending.pop(dt,0.)
        prior_due = sum(pending.values())
        if dt in dividends:
            pay, amount = dividends[dt]
            credit = units[4]*amount
            pending[pay] = pending.get(pay,0.)+credit
            income += credit
        if months[i] or changes[i].any():
            prior = prices[k-1]
            prior_value = units@prior+cash+prior_due
            gap = goal[i]*prior_value-units*prior
            adjust = changes[i].copy()
            if quarters[i]:
                adjust[:] = True
            elif monthly and months[i]:
                adjust[2] = True
            buy = changes[i] | months[i]
            if policy is not None:
                adjust,buy = policy.masks(k,i==0,months[i],quarters[i],gap/prior_value,goal[i])
            for j in np.argsort(gap):
                if not adjust[j] or gap[j]>=0:
                    continue
                count = min(units[j],int(-gap[j]/prior[j]//100)*100)
                if count:
                    v = count*p[j]
                    fee = cost*dyn.study.charge(v)
                    cash += v-fee
                    fees += fee
                    units[j] -= count
                    orders.append((dt,j,-count,p[j],fee))
            for j in np.argsort(-gap):
                if gap[j]<=0 or not buy[j] or (j==0 and BLOCK[k]):
                    continue
                available = cash
                request = gap[j]
                if daily_target is not None:
                    available -= cash_floor*prior_value
                    request = min(request,buy_limit[j]*prior_value)
                count = int(max(0.,min(request,available))/prior[j]//100)*100
                while count:
                    v = count*p[j]
                    fee = cost*dyn.study.charge(v)
                    if available>=v+fee and (daily_target is None or v+fee<=buy_limit[j]*prior_value):
                        cash -= v+fee
                        fees += fee
                        units[j] += count
                        orders.append((dt,j,count,p[j],fee))
                        break
                    count -= 100
        positions[i] = units*p
        cash_book[i] = cash,sum(pending.values()),flow[i]
        if daily_target is not None:
            value = positions[i].sum()+cash_book[i,0]+cash_book[i,1]
            unit *= 1+(value-(previous_value+flow[i]))/(previous_value if i else flow[i])
            previous_value = value
    assert positions.min()>=0 and cash_book.min()>=-1e-6
    wealth = positions.sum(axis=1)+cash_book[:,0]+cash_book[:,1]
    previous = np.r_[0.,wealth[:-1]]
    nav = np.cumprod(1+(wealth-(previous+flow))/np.where(previous>0,previous,flow))
    drawdown = nav/np.maximum.accumulate(np.maximum(1.,nav))-1
    weights = positions/wealth[:,None]
    bond = weights[:,4]
    excess = weights[:,2]-cap
    label = f"红利{cap:.0%}" + ("重分配" if mode=="重分配" else
                        ("超额" if mode=="超额" else f"固定{share:.0%}")+fund)
    row = dict(方案=label,用途=mode,红利上限=cap,固定比例=share,防守资产=fund,
               开始=days[0],结束=days[-1],投入=flow.sum(),期末资产=wealth[-1],
               XIRR=dyn.study.xirr(days,flow,wealth[-1]),最大回撤=drawdown.min(),
               谷底=days[drawdown.argmin()],年化波动=np.std(nav[1:]/nav[:-1]-1,ddof=1)*np.sqrt(252),
               红利实际峰值=weights[:,2].max(),超上限天数=int((excess>1e-10).sum()),
               超40天数=int((weights[:,2]>.4+1e-10).sum()),红利实际均值=weights[:,2].mean(),
               国债目标均值=goal[:,4].mean(),国债实际均值=bond.mean(),持债天数=int((bond>0).sum()),
               现金均值=(cash_book[:,0]/wealth).mean(),费用=fees,笔数=len(orders),
               国债笔数=sum(int(o[1]==4) for o in orders),国债分红含应收=income,
               期末纳指份额=units[0],期末国债份额=units[4])
    if not detail:
        return row
    table = pd.DataFrame(goal,index=days,columns=["目标"+x for x in NAMES])
    table["目标现金"] = (1-goal.sum(axis=1)).clip(min=0)
    table[["实际"+x for x in NAMES]] = weights
    table[["现金元","应收元","入金元"]] = cash_book
    table["实际现金"] = cash_book[:,0]/wealth
    table["资产"] = wealth
    table["净值"] = nav
    table["回撤"] = drawdown
    table["纳指停买"] = BLOCK[start:stop]
    table.index.name = "日期"
    trades = pd.DataFrame(orders,columns=["日期","代码","份额","价格","费用"])
    trades["代码"] = trades.代码.map(dict(enumerate(dyn.CODES+[code])))
    return row,table,trades


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=MODES,default="重分配")
    parser.add_argument("--cap",type=float,default=.4)
    parser.add_argument("--share",type=float,default=0.)
    parser.add_argument("--fund",choices=FUNDS,default="现金")
    parser.add_argument("--monthly",action="store_true",help="每月额外卖出红利超配")
    parser.add_argument("--size",type=float,default=1.,help="初始资金和月供的倍数")
    parser.add_argument("--rate",type=float,default=.02,help="闲置现金年利率")
    parser.add_argument("--out",help="文件名前缀，追加 _daily.csv 和 _orders.csv")
    args = parser.parse_args()
    row,table,orders = simulate(args.mode,args.cap,args.share,args.fund,monthly=args.monthly,
                                size=args.size,rate=args.rate,detail=True)
    print(pd.Series(row).to_string())
    if args.out:
        table.to_csv(args.out+"_daily.csv",encoding="utf-8-sig",float_format="%.10g")
        orders.to_csv(args.out+"_orders.csv",encoding="utf-8-sig",index=False,float_format="%.10g")
