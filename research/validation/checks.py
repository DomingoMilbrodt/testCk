"""参数稳定性、历史弱市、压力假设与改变训练长度的复核。"""
import numpy as np
import pandas as pd
from walk import (ROOT, D, GRID, CORE, TEST, BENCH, SWEEP, b, account, walk, run_all,
                  folds, quarterly, save, summary)


def grid_checks(plans,scores):
    fixed,ranking = [],[]
    for cfg in GRID:
        r = account(cfg)
        fixed.append(dict(窗口=cfg.look,红利上限=cfg.cap,卖出门槛=cfg.band,
                          **summary(cfg.key,r)))
    fixed = save(fixed,"grid")
    for _,k,z in folds():
        train = scores[scores.执行日==D[k]].set_index("参数").训练年化
        # 每组均重开，隔离参数本身的影响。这里的结果只用于事后检查训练排名。
        future = pd.Series({p.key:account(p,k,z,detail=True)[1].净值.iloc[-1]-1 for p in GRID})
        rank = future.rank(ascending=False,method="average")
        ranking.append(dict(执行日=D[k],测试结束=D[z-1],
                            排名相关=train.rank().corr(future.rank()),参数收益中位=future.median(),
                            **{n+"次季排名":rank.loc[plans[n][k].key] for n in SWEEP},
                            追收益次季收益=future.loc[plans["追收益"][k].key],
                            追收益较中位=future.loc[plans["追收益"][k].key]-future.median()))
    return fixed,save(ranking,"rank")


def variants(plans):
    # 交易环境压力沿用原选择表，单独隔离成交影响。时间窗口变化需重新选择。
    rows = []
    for tag,options in {"基准":{},"双倍费用":{"cost":2.},"现金零息":{"rate":0.},
                        "初始及月供减半":{"size":.5},"风险估计再滞后3日":{"lag":3}}.items():
        data,_,_ = run_all(plans,**options)
        rows.append(data.assign(情景=tag))
    for tag,months,step in [("训练12个月",12,3),("训练18个月",18,3),("半年选一次",24,6)]:
        new,_,_ = walk(months=months,stride=step)
        data,_,_ = run_all(new)
        rows.append(data[data.方案.isin(SWEEP)].assign(情景=tag))
    return save(pd.concat(rows),"stress")


def regimes(tables):
    # 由同期三只股票 ETF 的月内累计涨跌等权划分月份，只描述结果。
    px = b.dyn.PRICE[["513100","159819","512890"]]
    index = px.index.to_period("M")
    market = px.groupby(index).last().pct_change().mean(axis=1)
    bins = pd.cut(market,[-np.inf,-.03,.03,np.inf],labels=["下跌","震荡","上涨"])
    rows,detail = [],[]
    for name,t in tables.items():
        month = t.index.to_period("M")
        nav = t.净值.groupby(month).last()
        r = nav/nav.shift(1,fill_value=1)-1
        for m,v in r.items():
            detail.append(dict(月份=m,方案=name,三只股票等权涨跌=market[m],分类=bins[m],月收益=v))
        for group in ["下跌","震荡","上涨"]:
            values = r[bins.reindex(r.index)==group]
            rows.append(dict(方案=name,分类=group,月数=len(values),平均收益=values.mean(),
                             最差月=values.min(),下跌月数=(values<0).sum()))
    save(detail,"months")
    return save(rows,"regimes")


def repricing(tables):
    premium = b.dyn.study.data.nav513100.iloc[-1]/b.dyn.PRICE["513100"].iloc[-1]-1
    scenarios = {"纳指溢价归零":[premium,0.,0.,0.],"三股跌15黄金不变":[-.15,-.15,-.15,0.],
                 "三股跌15黄金跌10":[-.15,-.15,-.15,-.1],"三股跌15黄金涨10":[-.15,-.15,-.15,.1]}
    rows = []
    for name,t in tables.items():
        w = t[["实际"+s for s in b.NAMES[:4]]].iloc[-1].to_numpy()
        for label,shocks in scenarios.items():
            impact = w@shocks
            rows.append(dict(方案=name,假设=label,纳指=w[0],AI=w[1],红利=w[2],黄金=w[3],
                             现金=1.-w.sum(),变动比例=impact,变动金额=t.资产.iloc[-1]*impact))
    return save(rows,"repricing")


def quarter_checks(quarters):
    r = quarters.pivot(index="季度",columns="方案",values="期间收益")
    reduced = []
    for q in r.index:
        kept = r.drop(q)
        total = (1+kept).prod()-1
        for n in total.index:
            reduced.append(dict(去掉=q,方案=n,其余季度复合收益=total[n],较原规则=total[n]-total["原规则"]))
    save(reduced,"omit_quarter")
    # 同时抽取所有组合的同一季度，保留横截面相关性。
    ids = np.random.default_rng(42).integers(len(r),size=(10000,len(r)))
    returns = (1+r.to_numpy()[ids]).prod(axis=1)-1
    rows = []
    for j,n in enumerate(r.columns):
        delta = returns[:,j]-returns[:,r.columns.get_loc("原规则")]
        rows.append(dict(方案=n,季度领先=(r[n]-r.原规则>1e-8).sum(),
                         季度落后=(r[n]-r.原规则< -1e-8).sum(),
                         净值累计收益=(1+r[n]).prod()-1,
                         抽样差下界=np.quantile(delta,.025),抽样差中位=np.median(delta),
                         抽样差上界=np.quantile(delta,.975),抽样差为正占比=(delta>1e-8).mean()))
    return save(rows,"resample")


def main():
    plans,_,scores = walk()
    _,tables,_ = run_all(plans)
    quarter_checks(quarterly(tables,plans))
    repricing(tables)
    regimes(tables)
    fixed,ranking = grid_checks(plans,scores)
    print(fixed.groupby("窗口").XIRR.agg(["min","median","max"]))
    print(ranking.round(4).to_string(index=False),flush=True)
    x = variants(plans)
    print(x.pivot(index="情景",columns="方案",values="XIRR").round(4).to_string())


if __name__=="__main__":
    main()
