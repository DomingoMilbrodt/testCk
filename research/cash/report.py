"""生成现金仓位的样本内、分段、等目标现金和滚动检验。"""
import numpy as np
import pandas as pd
from cash import (ROOT, FIRST, CUT, START, D, MONTH, BASE, PARK, RULES,
                  b, run, signals, allocation)

GRID = [("原组合",.2),("固定",.05)]+[(rule,level) for rule in RULES[1:] for level in (.10,.20,.30)]
FOCUS = [p for p in GRID if p[1] in (.05,.20) or (p[1]==.10 and p[0] in ("固定","波动","双信号","分档"))]


def save(rows,name):
    df = pd.DataFrame(rows)
    df.to_csv(ROOT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
    return df


def full():
    results,events,monthly,orders = [],[],[],[]
    _,base,ref = run(detail=True)
    assert abs(base.资产.iloc[-1]-502413.21025)<.01
    for rule,level in GRID:
        r,t,o = run(rule,level,detail=True)
        results.append(r)
        if (rule,level) not in FOCUS:
            continue
        tags = dict(规则=rule,门槛=r["门槛"])
        me = ~t.index.to_period("M").duplicated(keep="last")
        monthly.append(t.loc[me,["目标现金","实际现金","现金门槛","风险倍数","净值","回撤"]].reset_index().assign(**tags))
        if rule in ("波动","双信号","分档","原组合") and level==.20:
            orders.append(o.assign(**tags))
        active = t.风险倍数<1
        ends = t.index[~active & active.shift(fill_value=False)]
        for i,dt in enumerate(t.index[active & ~active.shift(fill_value=False)]):
            end = ends[i] if i<len(ends) else t.index[-1]
            events.append(dict(**tags,执行日=dt,结束日=end,已恢复=i<len(ends),
                               天数=t.index.get_loc(end)-t.index.get_loc(dt),
                               区间收益=t.at[end,"净值"]/t.at[dt,"净值"]-1,
                               原组合收益=base.at[end,"净值"]/base.at[dt,"净值"]-1))
    save(pd.concat(monthly),"monthly")
    save(pd.concat(orders),"orders")
    save(events,"episodes")
    ind = signals().copy()
    ind["原现金目标"] = 1-BASE.sum(axis=1)
    for rule in RULES[2:]:
        goal,_,_,_ = allocation(rule,.20,"现金",60,.20)
        ind[rule+"现金目标"] = 1-goal.sum(axis=1)
    save(ind[MONTH & (D>=D[FIRST])].rename_axis("日期").reset_index(),"signals")
    return save(results,"results")


def match(rate_path,stop):
    """只使用截止日前的目标路径，使常设门槛对应的平均现金目标等于动态方案。"""
    cash = 1-BASE[FIRST:stop].sum(axis=1)
    target = rate_path[FIRST:stop].mean()
    lo,hi = 0.,.6
    for _ in range(50):
        mid = (lo+hi)/2
        if np.maximum(cash,mid).mean()<target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def matched():
    rows = []
    for rule,level in GRID:
        if rule in ("原组合","固定"):
            continue
        goal,_,_,_ = allocation(rule,level,"现金",60,.20)
        for label,cut,start in [("全程事后匹配",len(D),FIRST),("前段校准后段重开",CUT,CUT)]:
            fixed = match(1-goal.sum(axis=1),cut)
            d = run(rule,level,start=start)
            c = run("固定",fixed,start=start)
            rows.append(dict(区间=label,规则=rule,门槛=level,固定对照门槛=fixed,
                       动态平均目标=d["目标现金均值"],对照平均目标=c["目标现金均值"],
                       动态平均现金=d["实际现金均值"],对照平均现金=c["实际现金均值"],
                       动态年化=d["XIRR"],对照年化=c["XIRR"],年化差=d["XIRR"]-c["XIRR"],
                       动态最大回撤=d["最大回撤"],对照最大回撤=c["最大回撤"],
                       回撤差=d["最大回撤"]-c["最大回撤"]))
    return save(rows,"matched")


def windows(fast=True):
    days = D[FIRST:]
    rows = []
    for d in days[~days.to_period("M").duplicated()]:
        end = d.to_period("M")+24
        if end>days[-1].to_period("M"):
            break
        for rule,level in FOCUS:
            r = run(rule,level,start=D.get_loc(d),stop=D.searchsorted(end.start_time),fast=fast)
            rows.append({k:r[k] for k in ["规则","门槛","开始","结束","XIRR","最大回撤","费用","实际现金均值"]})
    suffix = "" if fast else "_slow"
    x = save(rows,"windows"+suffix)
    base = x[x.规则=="原组合"].set_index("开始")
    stats = []
    for (rule,level),part in x.groupby(["规则","门槛"],sort=False):
        g = part.set_index("开始")
        assert len(g)==33 and g.index.equals(base.index)
        delta = g.XIRR-base.XIRR
        dd = g.最大回撤-base.最大回撤
        stats.append(dict(规则=rule,门槛=level,年化胜=(delta>1e-8).sum(),回撤胜=(dd>1e-8).sum(),
                          同时胜=((delta>1e-8)&(dd>1e-8)).sum(),年化差中位=delta.median(),
                          回撤差中位=dd.median(),最深回撤=g.最大回撤.min(),回撤超过8=(g.最大回撤<-.08).sum()))
    return save(stats,"rolling"+suffix)


def premium():
    assert b.BLOCK[START:].all() and not b.BLOCK[:START].any()
    _,base,_ = run(detail=True)
    rows, orders = [],[]
    for rate in (0.,.01,.02,.03):
        reference = run(rate=rate)
        for park in PARK:
            r,t,o = run(park=park,rate=rate,detail=True)
            if rate==.02:
                pd.testing.assert_frame_equal(base.loc[:D[START-1]],t.loc[:D[START-1]])
                orders.append(o[o.日期>=D[START]].assign(停买用途=park))
            nav = t.净值.loc[D[START-1]:]
            raw = allocation("原组合",.2,park,60,.20)[3]
            extra = (raw[START:]-BASE[START:]).sum(axis=1)
            trade = o[o.日期>=D[START]]
            code = b.BONDS.get(park)
            units = trade.loc[trade.代码==code,"份额"].sum() if code else 0
            value = units*b.QUOTES[code][-1] if code else 0.
            exit_fee = b.dyn.study.charge(value) if units else 0.
            rows.append(dict(现金利率=rate,停买用途=park,开始=D[START],结束=D[-1],
                             增配目标平均=extra.mean(),可增配天数=(extra>1e-12).sum(),
                             期间收益=nav.iloc[-1]/nav.iloc[0]-1,期间最大回撤=(nav/nav.cummax()-1).min(),
                             期末资产=r["期末资产"],相对现金=r["期末资产"]-reference["期末资产"],
                             成交笔数=len(trade),费用=trade.费用.sum(),期末纳指份额=r["期末纳指份额"],
                             期末国债市值=value,国债清仓费用=exit_fee,
                             国债跌1后相对现金=r["期末资产"]-.01*value-reference["期末资产"] if code else np.nan))
    save(pd.concat(orders),"premium_orders")
    return save(rows,"premium")


def stress():
    trials = {"基准":{}, "慢减仓":{"fast":False}, "现金零息":{"rate":0.},
              "双倍费用":{"cost":2.},"波动触发18":{"threshold":.18},"波动触发22":{"threshold":.22},
              "趋势40日":{"look":40},"半倍资金":{"size":.5},"三倍资金":{"size":3.}}
    save([dict(情景=label,**run(rule,level,**opts)) for label,opts in trials.items()
          for rule,level in FOCUS],"stress")
    save([dict(情景=label,**run(rule,level,fast=False,**opts))
          for label,opts in trials.items() if label!="慢减仓"
          for rule,level in FOCUS],"stress_slow")
    save([dict(区间=tag,**run(rule,level,start=a,stop=z,fast=fast))
          for tag,a,z in [("前段",FIRST,CUT),("后段",CUT,None),("2026重开",D.searchsorted("2026-01"),None)]
          for rule,level in GRID for fast in (True,False)],"segments")


if __name__=="__main__":
    full()
    print(matched().query("门槛==.20").round(5).to_string(index=False),flush=True)
    print(premium().query("现金利率==.02").round(5).to_string(index=False),flush=True)
    stress()
    print(windows().round(5).to_string(index=False))
    print(windows(False).round(5).to_string(index=False))
