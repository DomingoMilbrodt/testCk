"""在同一历史样本上复查换手门槛的敏感性，禁止据此声称样本外表现。"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from selection import BASE, CUT, END, features, j, save, trade_pnl


def thresholds(f):
    rules = {BASE: np.ones(len(f), dtype=bool)}
    for n in (8,9,10,11,12):
        rules[f"启动≤{n}%"] = f.启动换手 <= n
    for n in (2,2.5,3,3.5,4):
        rules[f"回踩≤{n}%"] = f.回踩换手 <= n
    rules["同时满足"] = (f.启动换手 <= 10) & (f.回踩换手 <= 3)
    return rules


def run(out, capital, monthly):
    out.mkdir(parents=True, exist_ok=True)
    inp = j.load_inputs()
    pools = {}
    for target in (25,20,26):
        pool = inp.candidates("连续二板", j.bt.signal_ma10_shrink_lowbuy, "fixed_tp30",
                              min_breadth=4, use_hs_ma20=True, sl=-.10,
                              take_profit=target/100, consecutive=True)
        f = features(inp,pool)
        for name, values in thresholds(f).items():
            pools[target,name] = [t for t, flag in zip(pool,values) if flag]
    replay, hot, _ = j.accounts(inp, pools, capital, monthly)
    series = []
    for tag,i,z in [("前段",0,CUT),*j.windows()]:
        ref, _ = replay(i,z,.45,0.)
        for pair in pools:
            row, _ = replay(i,z,.35,.1,g=pair)
            series.append(dict(止盈=pair[0], 门槛=pair[1], 区间=tag, 开始=row["开始"], 结束=row["结束"],
                               买入=row["买入"], 旧价持仓=row["旧价持仓"], 组合期末=row["资产"],
                               对ETF=row["资产"]-ref["资产"], 最大回撤=row["最大回撤"], 同跌25=row["同跌25"]))
    d = save(out, series, "checks")
    summary = []
    for pair in pools:
        a = d[(d.止盈==pair[0]) & (d.门槛==pair[1])]
        full = a[a.区间=="全程"].iloc[0]
        r = a[a.区间=="滚动"]
        clean = r[r.旧价持仓==0]
        summary.append(dict(止盈=pair[0], 门槛=pair[1], 买入=full.买入, 对ETF=full.对ETF,
                            最大回撤=full.最大回撤, 同跌25=full.同跌25,
                            前段=a.loc[a.区间=="前段","对ETF"].item(), 后段=a.loc[a.区间=="后段","对ETF"].item(),
                            领先=(r.对ETF>0).sum(), 中位差额=r.对ETF.median(), 最差差额=r.对ETF.min(),
                            无旧价窗口=len(clean), 无旧价领先=(clean.对ETF>0).sum()))
    save(out,summary,"bounds")

    names = [BASE, "启动≤10%", "回踩≤3%", "同时满足"]
    ref, _ = replay(0, END, .45, 0.)
    original, _ = replay(0, END, .35, .1, g=(25,BASE))
    def account(name):
        return hot(0,END,.1,5,.2,(25,name),1)

    fixed = original["资产"]-account(BASE)["account"].iloc[-1]-ref["资产"]
    def key(t):
        return t.symbol,t.entry_date

    removed = []
    for name in names:
        trades = account(name)["fills"]
        ordered = sorted(trades, key=lambda t: -trade_pnl(t,inp.arrays[t.symbol]))
        for n in (1,3,5):
            skip = set(map(key, ordered[:n]))
            new = [t for t in pools[25,name] if key(t) not in skip]
            _, acc = j.bt.simulate_portfolio_curve(
                new, inp.arrays, j.DAYS, initial_capital=capital*.1, monthly_in=monthly*.1,
                cash_annual_rate=0., max_positions=5, max_entry_weight=.20, min_commission=5.)
            removed.append(dict(门槛=name, 去掉=n, 重跑对ETF=acc["account"].iloc[-1]+fixed,
                                原盈利=sum(trade_pnl(t,inp.arrays[t.symbol]) for t in ordered[:n])))
    save(out, removed, "winners")

    random = []
    rng = np.random.default_rng(202612)
    keys = sorted({key(t) for t in pools[25,BASE]})
    for trial in range(1,101):
        scores = dict(zip(keys,rng.random(len(keys))))
        for name in names:
            new = [replace(t,rank_score=scores[key(t)]) for t in pools[25,name]]
            _, acc = j.bt.simulate_portfolio_curve(
                new, inp.arrays, j.DAYS, initial_capital=capital*.1, monthly_in=monthly*.1,
                cash_annual_rate=0., max_positions=5, max_entry_weight=.20, min_commission=5.)
            diff = acc["account"].iloc[-1]+fixed
            if name==BASE:
                baseline = diff
            random.append(dict(试验=trial, 门槛=name, 对ETF=diff, 对同轮原版=diff-baseline))
    save(out,random,"random")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capital", type=float, default=1000000)
    p.add_argument("--monthly", type=float, default=0)
    args = p.parse_args()
    run(args.out, args.capital, args.monthly)
