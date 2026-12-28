"""按信号年份匹配暂停天数，事后重排日期，用于检验暂停时点。"""
import argparse
from functools import lru_cache
from pathlib import Path
import random

import numpy as np

from pause import baseline, conditions, studies, j, s


def permute(days, blocked, rng):
    picks = []
    for year in sorted({d[:4] for d in days}):
        choices = sorted(d for d in days if d.startswith(year))
        count = sum(d in blocked for d in choices)
        picks.extend(rng.sample(choices,count))
    return frozenset(picks)


def evaluate(inp, capital, monthly, trials, seed):
    base = baseline(inp)
    gate = conditions(inp)
    dates = {t.signal_date for t in base}

    @lru_cache(maxsize=None)
    def replay(block):
        chosen = [t for t in base if t.signal_date not in block]
        _, acc = j.bt.simulate_portfolio_curve(
            chosen,inp.arrays,inp.dates,initial_capital=capital*.05,monthly_in=monthly*.05,
            max_positions=5,max_entry_weight=.2,cash_annual_rate=0.,min_commission=5.)
        return acc["account"].iloc[-1],acc["max_drawdown"]

    start,_ = replay(frozenset())
    for name in ("指数","双弱","普跌"):
        rng = random.Random(seed)
        block = frozenset(d for d in dates if not gate.at[d,name])
        actual,dd = replay(block)
        control = [permute(dates,block,rng) for _ in range(trials)]
        asset,drawdown = np.array([replay(c) for c in control]).T
        yield dict(规则=name,信号日=len(dates),暂停日=len(block),增益=actual-start,
                   热点回撤=dd,抽取=trials,不同组合=len(set(control)),
                   随机中位增益=np.median(asset)-start,随机十分位=np.quantile(asset,.1)-start,
                   随机九十分位=np.quantile(asset,.9)-start,
                   领先=(asset<actual-.001).sum(),持平=(abs(asset-actual)<=.001).sum(),
                   收益和回撤均优=((asset<actual-.001)&(drawdown<dd-1e-8)).sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    p.add_argument("--trials",type=int,default=250)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows = []
    for era,inp in studies(args.history):
        print(era,flush=True)
        rows.extend(dict(样本=era,**line) for line in evaluate(inp,args.capital,args.monthly,args.trials,2021))
    s.save(args.out,rows,"shuffle")
