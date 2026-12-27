"""同代码范围内跨阶段检验二板量价。各段独立重启，避免跨数据源拼接。"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from boards import BASE, RULES, price_fields, s
from history_sample import filtered
from fetch import HOT, all_codes


def windows(idx):
    yield "全程",0,len(idx)
    periods = idx.to_period("M")
    for i,day in enumerate(periods):
        if (i==0 or periods[i-1]!=day) and day+11 <= periods[-1]:
            yield "滚动",i,int(periods.searchsorted(day+12))


def run(dest, out, capital, monthly):
    out.mkdir(parents=True,exist_ok=True)
    if set(pd.read_csv(dest/"coverage.csv").代码)!=set(all_codes()):
        raise ValueError("需要完整六段代码缓存")
    lines, marks = [], []
    for era, events, quotes, hs, start in [
        ("早期",dest/"events.csv",dest/"bars.csv.gz",dest/"index.csv","2022-04-01"),
        ("近期",dest/"recent.csv",HOT/"triggered_klines.csv.gz",HOT/"hs300_benchmark.csv","2024-01-02")
    ]:
        inp = s.j.bt.load_wave_inputs(events,quotes,hs,start_date=start)
        idx = pd.to_datetime(inp.dates)
        for breadth in (2,4):
            pool = inp.candidates("连续二板",s.j.bt.signal_ma10_shrink_lowbuy,"fixed_tp30",
                                  min_breadth=breadth,use_hs_ma20=True,sl=-.1,take_profit=.25,consecutive=True)
            chosen = filtered(pool,inp,"双换手")
            flags = [SimpleNamespace(**price_fields(t,inp.arrays[t.symbol])) for t in chosen]
            books = {name:[t for t,f in zip(chosen,flags) if check(f)] for name,check in RULES.items()}
            books["原版"] = pool
            replay,_,_ = s.j.accounts(inp,books,capital,monthly,calendar=idx)
            for tag,i,z in windows(idx):
                cash,_ = replay(i,z,.30,0.)
                ref,_ = replay(i,z,.35,0.)
                base,_ = replay(i,z,.30,.05,g=BASE)
                for name in books:
                    r,daily = replay(i,z,.30,.05,g=name)
                    lines.append(dict(样本=era,区间=tag,起点=idx[i],终点=idx[z-1],广度=breadth,
                                      方案=name,买入=r["买入"],旧价持仓=r["旧价持仓"],本金=r["投入"],
                                      资产=r["资产"],年化=r["资金年化"],最大回撤=r["最大回撤"],
                                      对双换手=r["资产"]-base["资产"],对ETF=r["资产"]-ref["资产"],
                                      对现金=r["资产"]-cash["资产"]))
                    if tag=="全程" and name==BASE and breadth==4:
                        marks.append(daily.rename_axis("日期").reset_index().assign(样本=era))
    w = s.save(out,lines,"matched_windows")
    s.save(out,pd.concat(marks),"matched_daily")
    table = []
    for (era,n,name),group in w.groupby(["样本","广度","方案"],sort=False):
        full = group[group.区间=="全程"].iloc[0]
        roll = group[group.区间=="滚动"]
        table.append(dict(样本=era,广度=n,方案=name,买入=full.买入,对ETF=full.对ETF,对双换手=full.对双换手,
                          对现金=full.对现金,组合年化=full.年化,组合回撤=full.最大回撤,窗口=len(roll),
                          胜ETF=(roll.对ETF>0).sum(),胜双换手=(roll.对双换手>0).sum(),
                          胜现金=(roll.对现金>0).sum(),无交易=(roll.买入==0).sum(),
                          旧价窗口=(roll.旧价持仓>0).sum()))
    print(s.save(out,table,"matched").query("广度==4").round(4).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    args = p.parse_args()
    run(args.dest,args.out,args.capital,args.monthly)
