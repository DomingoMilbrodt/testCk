"""生成离线研究数据。"""
import numpy as np
import pandas as pd
from bonds import ROOT, FIRST, CUT, DATES, FUNDS, BONDS, PRICE, simulate, dyn

BASE = ("重分配",.50,0.,"现金")
PICK = ("超额",.35,0.,"10年")
GRID = [BASE]
for cap in (.45,.40,.35,.30):
    GRID.append(("重分配",cap,0.,"现金"))
    GRID.extend(("超额",cap,0.,f) for f in FUNDS)
for cap in (.50,.40,.35):
    for pct in (.10,.20):
        GRID.extend(("固定",cap,pct,f) for f in FUNDS)
FOCUS = [p for p in GRID if p[1] in (.35,.40,.50) and
         (p[0]!="固定" or p[1]==.35)]
FIELDS = ["方案","开始","结束","XIRR","最大回撤","期末资产","红利实际峰值","国债实际均值","持债天数"]


def save(rows,name,cols=None):
    data = pd.DataFrame(rows)
    if cols:
        data = data[cols]
    data.to_csv(ROOT/(name+".csv"),encoding="utf-8-sig",index=False,float_format="%.10g")
    return data


def full():
    rows, snapshots, series = [],[],{}
    for params in GRID:
        r,t,logs = simulate(*params,detail=True)
        name = r["方案"]
        if params==BASE:
            original,_,orders = dyn.run("风险平价限仓",omit="黄金",detail=True)
            assert abs(original["期末资产"]-r["期末资产"])<.01
            assert [x[2:] for x in orders] == list(logs.itertuples(index=False,name=None))
        code = BONDS.get(params[3])
        if code:
            trades = logs[logs.代码==code]
            value = r["期末国债份额"]*PRICE[code][-1,4]
            r["国债净损益"] = value-(trades.份额*trades.价格+trades.费用).sum()+r["国债分红含应收"]
            r["首次持债"] = trades.日期.min()
            r["期末国债跌5%损失"] = value*.05
        rows.append(r)
        if params in FOCUS:
            series[name] = t.净值
            month = ~t.index.to_period("M").duplicated(keep="last")
            snapshots.append(t.loc[month].reset_index().assign(方案=name))
        if params==PICK:
            save(logs,"orders")
            save(t.loc[month].reset_index(),"candidate_monthly")
    x = save(rows,"results")
    save(pd.concat(snapshots),"monthly",["方案","日期","目标红利低波","实际红利低波","目标国债","实际国债","实际现金","净值","回撤"])
    nav = pd.DataFrame(series)
    dates = nav.index
    periods = [("前段",FIRST,CUT),("后段",CUT,None),("2026重开",DATES.searchsorted("2026-01-01"),None)]
    save([dict(时段=tag,**simulate(*p,start=a,stop=b)) for tag,a,b in periods for p in FOCUS],"segments")
    # 从全程建仓的同一时点比较净值，另列重新开户的区间，不混用。
    first_buy = x.loc[x.方案=="红利35%超额10年","首次持债"].iloc[0]
    segment = nav.loc[first_buy:]/nav.loc[first_buy]
    save([dict(方案=k,开始=first_buy,结束=dates[-1],期间收益=v.iloc[-1]-1,
               最大回撤=(v/v.cummax()-1).min()) for k,v in segment.items()],"since_buy")
    return x


def windows():
    dates = DATES[FIRST:]
    rows = []
    for d in dates[~dates.to_period("M").duplicated()]:
        end = d.to_period("M")+24
        if end>dates[-1].to_period("M"):
            break
        for p in FOCUS:
            rows.append(simulate(*p,start=DATES.get_loc(d),stop=DATES.searchsorted(end.start_time)))
    w = save(rows,"windows",FIELDS)
    samples = {k:g.set_index("开始") for k,g in w.groupby("方案")}
    summary = []
    for name,s in samples.items():
        assert len(s)==33
        refs = ["红利50%重分配"]
        if name.endswith("年"):
            refs.append(name.rsplit("5年",1)[0]+"现金" if name.endswith("5年") else name[:-3]+"现金")
        for ref in refs:
            if name==ref:
                continue
            benchmark = samples[ref]
            delta = s.XIRR-benchmark.XIRR
            difference = s.最大回撤-benchmark.最大回撤
            summary.append(dict(方案=name,对照=ref,年化胜=(delta>1e-8).sum(),
                                年化平=(delta.abs()<=1e-8).sum(),回撤胜=(difference>1e-8).sum(),
                                回撤平=(difference.abs()<=1e-8).sum(),
                                同时胜=((delta>1e-8)&(difference>1e-8)).sum(),
                                年化差中位=delta.median(),回撤差中位=difference.median(),
                                最大回撤最差=s.最大回撤.min(),红利峰值最高=s.红利实际峰值.max(),
                                持债窗口=(s.持债天数>0).sum()))
    return save(summary,"rolling")


def stress():
    scenarios = {"基准":{}, "现金0%":{"rate":0.}, "现金1%":{"rate":.01},
                 "现金3%":{"rate":.03}, "双倍费用":{"cost":2.},
                 "半倍资金":{"size":.5},"三倍资金":{"size":3.},"十倍资金":{"size":10.},
                 "红利每月卖超配":{"monthly":True}}
    save([dict(情景=label,**simulate(*p,**options)) for label,options in scenarios.items()
          for p in FOCUS],"stress",["情景","投入",*FIELDS,"费用","国债笔数","超40天数"])


if __name__=="__main__":
    x = full()
    print(x.loc[x.红利上限==.35,["方案","XIRR","最大回撤","期末资产","红利实际峰值","国债净损益","期末国债跌5%损失"]].round(5).to_string(index=False),flush=True)
    print(windows().round(5).to_string(index=False),flush=True)
    stress()
