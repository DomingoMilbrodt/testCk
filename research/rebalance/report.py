"""整手账户、分段、滚动窗口和参数敏感性。"""
import pandas as pd
from bands import ROOT, Policy, FUNDS, run, b

D = b.DATES
CORE = [None]+[Policy(f,v/100) for f in ("M","Q") for v in (0,3,5,8)]
CORE += [Policy("M",v/100,True,guard,all_caps) for v in (3,5,8)
         for guard,all_caps in [(False,False),(True,False),(False,True)]]
CORE += [Policy("Q",.05,True,False,True)]
GRID = CORE+[Policy("M",v/100,top,False,top) for v in (1,2,4,6,7) for top in (False,True)]
SELECTED = [None,Policy("M",.05),Policy("M",.05,True,True),Policy("M",.05,True,False,True),
            Policy("Q",.05)]
SUMMARY = ["防守","规则","开始","结束","XIRR","最大回撤","笔数","交易日数","费用","红利峰值","AI峰值"]


def save(rows,name,cols=None):
    df = pd.DataFrame(rows)
    if cols:
        df = df[cols]
    df.to_csv(ROOT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
    return df


def full():
    data,monthly,orders = [],[],[]
    for fund in FUNDS:
        for policy in GRID:
            r,t,o = run(fund,policy,detail=True)
            data.append(r)
            if policy in SELECTED:
                key = dict(防守=fund,规则=r["规则"])
                months = ~t.index.to_period("M").duplicated(keep="last")
                monthly.append(t.loc[months].reset_index().assign(**key))
                orders.append(o.assign(**key))
    save(pd.concat(monthly),"monthly",["防守","规则","日期","实际红利低波","实际AI","实际国债",
                                     "实际现金","组合偏离","净值","回撤"])
    save(pd.concat(orders),"orders",["防守","规则","日期","代码","份额","价格","费用"])
    return save(data,"results")


def rolling():
    dates = D[b.FIRST:]
    rows = []
    for day in dates[~dates.to_period("M").duplicated()]:
        end = day.to_period("M")+24
        if end>dates[-1].to_period("M"):
            break
        for fund in FUNDS:
            for p in CORE:
                rows.append(run(fund,p,start=D.get_loc(day),stop=D.searchsorted(end.start_time)))
    x = save(rows,"windows",SUMMARY)
    stats = []
    for fund,part in x.groupby("防守"):
        ref = part[part.规则=="原规则"].set_index("开始")
        for name,w in part.groupby("规则",sort=False):
            g = w.set_index("开始")
            assert len(g)==33 and g.index.equals(ref.index)
            gain = g.XIRR-ref.XIRR
            dd = g.最大回撤-ref.最大回撤
            stats.append(dict(防守=fund,规则=name,年化胜=(gain>1e-8).sum(),
                              回撤胜=(dd>1e-8).sum(),同时胜=((gain>1e-8)&(dd>1e-8)).sum(),
                              少交易=(g.笔数<ref.笔数).sum(),年化差中位=gain.median(),
                              年化差最低=gain.min(),年化差最高=gain.max(),回撤差中位=dd.median(),
                              最深回撤=g.最大回撤.min(),少交易中位=(ref.笔数-g.笔数).median(),
                              省费中位=(ref.费用-g.费用).median(),红利峰值最高=g.红利峰值.max(),
                              红利超40窗口=(g.红利峰值>.4).sum(),AI峰值最高=g.AI峰值.max()))
    return save(stats,"rolling")


def other():
    periods = [("前段",b.FIRST,b.CUT),("后段",b.CUT,None),("2026重开",D.searchsorted("2026-01-01"),None)]
    save([dict(时段=tag,**run(f,p,start=a,stop=z)) for tag,a,z in periods for f in FUNDS for p in CORE],
         "segments")
    scenarios = {"原假设":{}, "零费":{"cost":0.}, "双倍费用":{"cost":2.},
                 "零息":{"rate":0.},"现金1%":{"rate":.01},
                 "半倍资金":{"size":.5},"三倍资金":{"size":3.}}
    save([dict(情景=tag,**run(f,p,**opts)) for tag,opts in scenarios.items()
          for f in FUNDS for p in SELECTED],"stress")


if __name__=="__main__":
    x = full()
    print(x[x.防守=="现金"][["规则","期末资产","XIRR","最大回撤","笔数","卖出笔数","费用",
                          "红利峰值","AI峰值","平均偏离"]].round(5).to_string(index=False),flush=True)
    other()
    w = rolling()
    print(w[w.防守=="现金"].round(5).to_string(index=False))
