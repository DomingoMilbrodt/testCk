"""对照每个信号日保留相同数量、但随机选取的候选。"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from selection import END, features, j, save
from combined import RULE


def quota_pools(pool, f):
    groups = defaultdict(list)
    kept = defaultdict(list)
    for t,x in zip(pool, f.itertuples()):
        groups[t.signal_date].append(t)
        if x.启动换手 <= RULE[0] and x.回踩换手 <= RULE[1]:
            kept[t.signal_date].append(t)
    return [(sorted(groups[d],key=lambda t:t.symbol), kept[d]) for d in sorted(groups)]


def draw(groups, rng):
    # 不用未来日期的入围数。当日按收盘已知的入围数抽样。保留原排序打分。
    picked = []
    for candidates, retained in groups:
        if len(retained)==len(candidates):
            picked.extend(candidates)
        elif retained:
            picked.extend(candidates[i] for i in rng.choice(len(candidates), len(retained), replace=False))
    return picked


def run(out, capital, monthly, trials):
    out.mkdir(parents=True, exist_ok=True)
    inp = j.load_inputs()
    pool = inp.candidates("连续二板", j.bt.signal_ma10_shrink_lowbuy,"fixed_tp30",min_breadth=4,
                          use_hs_ma20=True, sl=-.1, take_profit=.25, consecutive=True)
    groups = quota_pools(pool, features(inp,pool))
    save(out, [dict(日期=a[0].signal_date, 候选=len(a), 保留=len(b)) for a,b in groups], "quotas")
    selected = [t for _,b in groups for t in b]
    replay,_,_ = j.accounts(inp, {"换手":selected}, capital,monthly)
    configs = []
    for e,h in ((.30,.05),(.35,.10)):
        ref,_ = replay(0,END,round(e+h,2),0.)
        row,d = replay(0,END,e,h,g="换手")
        configs.append((e,h,d.热点账户.iloc[-1],row["资产"]-ref["资产"]))
    rng = np.random.default_rng(20261227)
    rows = []
    for k in range(1,trials+1):
        shuffled = draw(groups,rng)
        for e,h,value,extra in configs:
            _, acc = j.bt.simulate_portfolio_curve(
                shuffled, inp.arrays, j.DAYS, initial_capital=capital*h, monthly_in=monthly*h,
                cash_annual_rate=0., max_positions=5, max_entry_weight=.2, min_commission=5.)
            diff = acc["account"].iloc[-1]-value
            rows.append(dict(轮次=k, ETF=e, 热点=h, 买入=acc["executed_trades"],
                             随机对ETF=diff+extra, 随机对换手=diff))
    save(out,rows,"placebo")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    p.add_argument("--trials",type=int,default=500)
    args = p.parse_args()
    run(args.out, args.capital, args.monthly, args.trials)
