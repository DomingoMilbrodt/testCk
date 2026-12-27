"""资金来源、释放方式、滚动对照和样本敏感性。"""
import numpy as np
import pandas as pd
from dips import ROOT, D, FIRST, SOURCES, METHODS, c, run

GRID = [(s,m) for s in SOURCES for m in METHODS if m!="常投" or s=="红利余款"]
REF = ("红利余款","不加仓")


def save(name,rows):
    x = pd.DataFrame(rows)
    x.to_csv(ROOT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
    return x


def compare(**options):
    rows = {p:run(*p,**options) for p in GRID}
    for (s,m),r in rows.items():
        base = rows[s,"不加仓"]
        r.update(相对同资金对照=r["期末资产"]-base["期末资产"],
                 相对原组合=r["期末资产"]-rows[REF]["期末资产"])
    return list(rows.values())


def full():
    result = save("results",compare())
    events,orders,cycles,months = [],[],[],[]
    for s,m in GRID:
        r,t,o = run(s,m,detail=True)
        if m=="不加仓":
            prior = {"固定":("固定",.1,True),"双信号":("双信号",.2,False),"红利余款":("原组合",.2,True)}
            rule,amount,fast = prior[s]
            _,old,logs = c.run(rule,amount,fast=fast,detail=True)
            pd.testing.assert_frame_equal(o,logs)
            np.testing.assert_allclose(t.净值,old.净值,atol=1e-12)
        tags = dict(来源=s,方式=m)
        if s=="红利余款" or m=="立即":
            orders.append(o.assign(**tags))
        me = ~t.index.to_period("M").duplicated(keep="last")
        months.append(t.loc[me,["净值","回撤","实际现金","未释放现金目标","额外目标","目标现金"]].reset_index().assign(**tags))
        if m in ("不加仓","常投"):
            continue
        selected = t[(t.档数变化!=0)|((t.额外目标>1e-12)&(t.额外目标.shift()<=1e-12))]
        for day,row in selected.iterrows():
            idx = D.get_loc(day)
            events.append(dict(**tags,轮次=row.轮次,观察日=D[idx-1],执行日=day,前日回撤幅度=row.前日回撤幅度,
                               已释放档数=row.已释放档数,档数变化=row.档数变化,额外目标=row.额外目标,
                               月初=c.MONTH[idx],全部买入额=row.当日买入额,目标现金=row.目标现金,
                               实际现金=row.实际现金,纳指停买=row.纳指停买))
        for n,sub in t[t.回撤中].groupby("轮次"):
            end = t.index.get_loc(sub.index[-1])+1
            cycles.append(dict(**tags,轮次=n,首日=sub.index[0],恢复日=t.index[end] if end<len(t) else pd.NaT,
                               最深观察回撤=sub.前日回撤幅度.max(),最大额外目标=sub.额外目标.max(),
                               执行日数=len(sub),有额外目标天数=(sub.额外目标>1e-12).sum(),
                               月中释放成交日数=((sub.档数变化>0)&(sub.当日买入额>0)&
                                         ~c.MONTH[D.get_indexer(sub.index)]).sum()))
    save("monthly",pd.concat(months))
    save("orders",pd.concat(orders))
    save("events",events)
    save("cycles",cycles)
    return result


def rolling():
    days = D[FIRST:]
    records = []
    for d in days[~days.to_period("M").duplicated()]:
        stop = d.to_period("M")+24
        if stop>days[-1].to_period("M"):
            break
        for r in compare(start=D.get_loc(d),stop=D.searchsorted(stop.start_time)):
            records.append({k:r[k] for k in ("来源","方式","开始","结束","XIRR","最大回撤",
                                            "期末资产","触发轮次","有额外目标天数","最深信号档")})
    x = save("windows",records)
    groups = {p:g.set_index("开始") for p,g in x.groupby(["来源","方式"],sort=False)}
    summary = []
    for (s,m),g in groups.items():
        assert len(g)==33
        for bs,bm in dict.fromkeys([(s,"不加仓"),REF]):
            if (s,m)==(bs,bm):
                continue
            ref = groups[bs,bm]
            assert g.index.equals(ref.index)
            gain = g.XIRR-ref.XIRR
            dd = g.最大回撤-ref.最大回撤
            summary.append(dict(来源=s,方式=m,对照来源=bs,对照方式=bm,年化胜=(gain>1e-8).sum(),
                                年化平=(gain.abs()<=1e-8).sum(),年化负=(gain< -1e-8).sum(),
                                回撤胜=(dd>1e-8).sum(),回撤平=(dd.abs()<=1e-8).sum(),
                                同时胜=((gain>1e-8)&(dd>1e-8)).sum(),年化差中位=gain.median(),
                                年化差最低=gain.min(),年化差最高=gain.max(),回撤差中位=dd.median(),
                                最深回撤=g.最大回撤.min(),有额外目标窗口=(g.有额外目标天数>0).sum(),
                                到8窗口=(g.最深信号档>=2).sum(),到10窗口=(g.最深信号档>=3).sum()))
    return save("rolling",summary)


def stress():
    variants = {"基准":{},"额度5%":{"budget":.05},"额度15%":{"budget":.15},
                "现金零息":{"rate":0.},"双倍费用":{"cost":2.},"三倍资金":{"size":3.},
                "回撤3/5/8":{"levels":(.03,.05,.08)},"回撤6/8/10":{"levels":(.06,.08,.10)},
                "回撤7/8/10":{"levels":(.07,.08,.10)},"恢复到2%":{"reset":.02},
                "间隔3日":{"interval":3},"间隔10日":{"interval":10},
                "反弹1%":{"bounce":.01},"反弹3%":{"bounce":.03}}
    rows = []
    for label,opts in variants.items():
        for r in compare(**opts):
            if label.startswith("间隔") and r["方式"]!="分时":
                continue
            if label.startswith("反弹") and r["方式"]!="反弹":
                continue
            rows.append(dict(情景=label,**r))
    save("stress",rows)
    ranges = [("至2024年底",FIRST,c.CUT),("至2025年底",FIRST,D.searchsorted("2026-01")),
              ("2025重开",c.CUT,None),("2026重开",D.searchsorted("2026-01"),None),
              ("最近一轮前",FIRST,D.searchsorted("2026-11-20"))]
    save("segments",[dict(区间=name,**r) for name,start,stop in ranges
                     for r in compare(start=start,stop=stop)])


if __name__=="__main__":
    print(full()[["来源","方式","期末资产","XIRR","最大回撤","相对同资金对照","相对原组合"]].round(5).to_string(index=False),flush=True)
    stress()
    print(rolling().round(5).to_string(index=False))
