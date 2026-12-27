"""两项换手限制同时使用，复核邻近阈值、账户规模和实际仓位。"""
import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from selection import CUT, END, features, j, save, trade_pnl

RULE = (10, 3.)
BUDGETS = ((.20,.05),(.25,.05),(.30,.05),(.35,.05),(.35,.10))


def run(out, capital, monthly):
    out.mkdir(parents=True, exist_ok=True)
    inp = j.load_inputs()
    pool = inp.candidates("连续二板", j.bt.signal_ma10_shrink_lowbuy, "fixed_tp30",
                          min_breadth=4, use_hs_ma20=True, sl=-.10, take_profit=.25,
                          consecutive=True)
    f = features(inp, pool)
    pools = {(u,v):[t for t,x in zip(pool,f.itertuples()) if x.启动换手<=u and x.回踩换手<=v]
             for u,v in product((8,9,10,11,12),(2.,2.5,3.,3.5,4.))}
    replay, hot, _ = j.accounts(inp, pools, capital, monthly)
    scans, sizes, ledgers, books = [], [], {}, {}
    for tag,i,z in [("前段",0,CUT),*j.windows()]:
        ref,_ = replay(i,z,.45,0.)
        for pair in pools:
            row,_ = replay(i,z,.35,.10,g=pair)
            scans.append(dict(启动=pair[0], 回踩=pair[1], 区间=tag, 开始=row["开始"], 结束=row["结束"],
                              候选数=sum(j.DAYS[i]<=t.entry_date<=j.DAYS[z-1] for t in pools[pair]),
                              买入=row["买入"], 旧价持仓=row["旧价持仓"], 最大回撤=row["最大回撤"],
                              同跌25=row["同跌25"], 对ETF=row["资产"]-ref["资产"]))
        for e,h in BUDGETS:
            for cost in (1,2):
                control,_ = replay(i,z,round(e+h,2),0.,cost=cost)
                row,d = replay(i,z,e,h,g=RULE,cost=cost)
                sizes.append(dict(区间=tag, 对ETF=row["资产"]-control["资产"], 对照回撤=control["最大回撤"],
                                  对照同跌25=control["同跌25"], **{k:v for k,v in row.items() if k!="开关"}))
                if tag=="全程" and cost==1 and (e,h) in ((.35,.10), (.30,.05)):
                    label = "combined" if h==.10 else "smaller"
                    ledger = ledgers[label] = []
                    books[label] = d.rename_axis("日期").reset_index()
                    for t in hot(i,z,h,5,.20,RULE,cost)["fills"]:
                        ledger.append(dict(代码=t.symbol, 名称=t.name, 信号日=t.signal_date, 买入日=t.entry_date,
                                           卖出日=t.exit_date, 估值日=t.exit_date or t.mark_date, 股数=t.shares,
                                           买入成本=t.allocation, 退出原因=t.exit_reason, 平仓收益=t.net_return,
                                           净损益=trade_pnl(t,inp.arrays[t.symbol])))
    for label, ledger in ledgers.items():
        daily = books[label]
        h = .1 if label=="combined" else .05
        l = pd.DataFrame(ledger).merge(f[["代码","信号日","启动日","启动换手","回踩换手","量比","高于60"]],
                                       on=["代码","信号日"],validate="one_to_one",how="left")
        if abs(l.净损益.sum()-daily.热点账户.iloc[-1]+h*daily.累计本金.iloc[-1])>.001:
            raise ArithmeticError("组合交易与现金不符")
        save(out,l,label+"_fills")
        save(out,daily,label+"_daily")
    save(out,sizes,"budgets")
    cross = save(out,scans,"grid_windows")
    rows = []
    for (u,v),x in cross.groupby(["启动","回踩"]):
        r = x[x.区间=="滚动"]
        a = x[x.区间=="全程"].iloc[0]
        rows.append(dict(启动=u, 回踩=v, 候选=a.候选数, 买入=a.买入, 对ETF=a.对ETF,
                         最大回撤=a.最大回撤, 同跌25=a.同跌25,
                         前段=x.loc[x.区间=="前段","对ETF"].item(),
                         后段=x.loc[x.区间=="后段","对ETF"].item(),
                         领先=(r.对ETF>0).sum(), 旧价窗口=(r.旧价持仓>0).sum(),
                         最差差额=r.对ETF.min(), 中位差额=r.对ETF.median()))
    save(out,rows,"grid")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capital", type=float, default=1000000)
    p.add_argument("--monthly", type=float, default=0)
    args = p.parse_args()
    run(args.out, args.capital, args.monthly)
