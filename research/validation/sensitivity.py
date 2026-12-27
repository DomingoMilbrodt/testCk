"""把组合损益分解到成交记录，测试不同重开日期和加仓恢复门槛。"""
import numpy as np
import pandas as pd
from walk import ROOT, D, TEST, BENCH, GRID, SWEEP, b, dips, save, run_all


def saved_plans():
    params = {p.key:p for p in GRID}
    data = pd.read_csv(ROOT/"decisions.csv",parse_dates=["执行日"])
    return {name:{D.get_loc(d):params[p] for d,p in zip(data.执行日,data[name])} for name in SWEEP}


def decompose(plans):
    _,tables,logs = run_all(plans)
    rows = []
    for name,t in tables.items():
        o = logs[name]
        pnl = {}
        for code,label in zip(b.dyn.CODES,["纳指","AI","红利低波","黄金"]):
            part = o[o.代码==code]
            pnl[label] = (part.份额*(b.dyn.PRICE[code].iloc[-1]-part.价格)-part.费用).sum()
        growth = 1.02**(np.diff(t.index.values,prepend=t.index.values[0])/np.timedelta64(1,"D")/365.2425)
        interest = (t.现金元.shift(fill_value=0)*(growth-1)).sum()
        profit = t.资产.iloc[-1]-t.入金元.sum()
        np.testing.assert_allclose(sum(pnl.values())+interest,profit,atol=1e-5)
        rows.append(dict(方案=name,**pnl,现金利息=interest,净收益=profit,黄金占净收益=pnl["黄金"]/profit))
    return save(rows,"pnl")


def restarts(plans):
    rows = []
    for start in sorted(plans[SWEEP[0]])[:5]:
        stop = D.searchsorted((D[start].to_period("M")+21).start_time)
        # 每个账户连续持有 21 个月，沿用当时已选出的历史参数。
        x,_,_ = run_all(plans,start=start,stop=stop)
        rows.append(x.assign(年化差=x.XIRR-x.XIRR.iloc[0],回撤差=x.最大回撤-x.最大回撤.iloc[0]))
    return save(pd.concat(rows),"starts")


def branch():
    rows = []
    for cost in (1.,1.25,1.5,1.75,2.):
        for reset in (0.,.005,.01,.02):
            r,t,o = dips.run("红利余款","分时",start=TEST,cost=cost,reset=reset,detail=True)
            rows.append(dict(费用倍数=cost,恢复回撤=reset,XIRR=r["XIRR"],最大回撤=r["最大回撤"],
                             期末资产=r["期末资产"],费用=r["费用"],笔数=len(o),
                             恢复日=" ".join(t.index[t.档数变化<0].strftime("%Y-%m-%d")),
                             九月停买日额外目标=t.at["2026-09-23","额外目标"],
                             九月停买日现金占比=t.at["2026-09-23","实际现金"]))
    return save(rows,"dip_paths")


if __name__=="__main__":
    plans = saved_plans()
    print(decompose(plans).round(3).to_string(index=False))
    print(restarts(plans).pivot(index="开始",columns="方案",values="XIRR").round(4))
    print(branch().pivot(index="费用倍数",columns="恢复回撤",values="XIRR").round(4))
