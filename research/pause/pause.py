"""弱市和热点退潮时，只暂停下一交易日的新买单。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"boards"))
from boards import BASE, RULES, price_fields, s
from check_periods import windows
from fetch import HOT, all_codes
from history_sample import filtered

j = s.j
GAP = "二板高开至少2%"
GATES = (*j.GATES, "均线下行", "双弱三日", "普跌", "普跌三日", "指数且普跌")


def market_breadth(inp):
    """昨日已在热点池且今昨均有行情的成员，按复权收盘判断下跌。"""
    dates = inp.sessions
    pos = {d:i for i,d in enumerate(dates)}
    declines = [dict() for _ in dates]
    for event, a, _ in inp.valid_events:
        first = pos[event.trigger_date]+1
        for k in range(first, min(first+20,len(dates))):
            u = a["date_to_idx"].get(dates[k-1])
            v = a["date_to_idx"].get(dates[k])
            if u is not None and v is not None:
                declines[k][event.symbol] = a["ac"][v] < a["ac"][u]-1e-9
    return pd.Series([sum(d.values()) for d in declines],index=dates)


def allow_after_pause(stop, length=3):
    # 当日收盘发出暂停信号，接下来 length 个开盘不买；重复触发重新计时。
    return ~stop.rolling(length,min_periods=1).max().astype(bool)


def conditions(inp):
    # 先在完整日历上算指标，账户首日也可以接收前一交易日的信号。
    data = j.weather(replace(inp, dates=inp.sessions))
    data["下跌"] = market_breadth(inp)
    data["普跌日"] = (data.members>=20) & (data.下跌*3 >= data.members*2)
    slump = data.普跌日.rolling(3).sum() >= 2
    ma = inp.index_close.reindex(inp.sessions).rolling(20).mean()
    data["均线下行"] = ~(ma < ma.shift(5))
    data["双弱三日"] = allow_after_pause(~data.双弱)
    data["普跌"] = ~slump
    data["普跌三日"] = allow_after_pause(slump)
    data["指数且普跌"] = data.指数 | data.普跌
    return data


def attribution(original, current, gate, inp, name):
    """分开直接阻止、间接失去、替代买入和数量变化，包含期末未平仓估值。"""
    def pnl(fills):
        values = {(t.entry_date,t.symbol):(t.signal_date,s.trade_pnl(t,inp.arrays[t.symbol]))
                  for t in fills}
        if len(values)!=len(fills):
            raise ValueError("重复成交")
        return values
    a,b = pnl(original),pnl(current)
    rows = []
    for k in sorted(a.keys()|b.keys()):
        day = (a.get(k) or b[k])[0]
        if k not in b:
            kind = "直接暂停" if not gate.at[day,name] else "间接缺席"
        elif k not in a:
            kind = "新增"
        else:
            kind = "共同"
        x,y = a.get(k,(None,0))[1],b.get(k,(None,0))[1]
        rows.append(dict(信号日=day,买入日=k[0],代码=k[1],类别=kind,基准损益=x,暂停组损益=y,差额=y-x))
    return rows


def studies(dest):
    if dest:
        if set(pd.read_csv(dest/"coverage.csv").代码)!=set(all_codes()):
            raise ValueError("早期缓存应覆盖预定六段代码")
        yield "早期六段", j.bt.load_wave_inputs(dest/"events.csv",dest/"bars.csv.gz",
                                              dest/"index.csv",start_date="2022-04-01")
        yield "近期六段", j.bt.load_wave_inputs(dest/"recent.csv",HOT/"triggered_klines.csv.gz",
                                              HOT/"hs300_benchmark.csv")
    yield "近期原池",j.load_inputs()


def baseline(inp):
    raw = inp.candidates("连续二板",j.bt.signal_ma10_shrink_lowbuy,"fixed_tp30",
                         min_breadth=4,use_hs_ma20=True,sl=-.1,take_profit=.25,consecutive=True)
    base = filtered(raw,inp,BASE)
    return base


def run(dest,out,capital,monthly):
    out.mkdir(exist_ok=True,parents=True)
    rows, signals, trades, budgets = [], [], [], []
    for era,inp in studies(dest):
        print(era, flush=True)
        idx = pd.to_datetime(inp.dates)
        base = baseline(inp)
        gap = [t for t in base if RULES[GAP](SimpleNamespace(**price_fields(t,inp.arrays[t.symbol])))]
        gate = conditions(inp)
        sets = {BASE:base, GAP:gap}
        signals.append(gate.loc[sorted({t.signal_date for t in base})].rename_axis("日期")
                       .reset_index().assign(样本=era))
        books = {(k,g):[t for t in pool if gate.at[t.signal_date,g]]
                 for k,pool in sets.items() for g in GATES}
        replay,hot,_ = j.accounts(inp,books,capital,monthly,calendar=idx)
        for tag,i,z in windows(idx):
            for cost in (1,2) if tag=="全程" else (1,):
                ref,_ = replay(i,z,.35,0.,cost=cost)
                for key in sets:
                    plain,_ = replay(i,z,.30,.05,g=(key,"基准"),cost=cost)
                    original = hot(i,z,.05,5,.2,(key,"基准"),cost)
                    for name in GATES:
                        row,_ = replay(i,z,.30,.05,g=(key,name),cost=cost)
                        acc = hot(i,z,.05,5,.2,(key,name),cost)
                        diff = row["资产"]-plain["资产"]
                        rows.append(dict(样本=era,策略=key,规则=name,区间=tag,开始=idx[i],结束=idx[z-1],
                                         费用=cost,投入=row["投入"],资产=row["资产"],买入=row["买入"],
                                         年化=row["资金年化"],回撤=row["最大回撤"],热点回撤=acc["max_drawdown"],
                                         压力回撤=row["同跌25"],旧价持仓=row["旧价持仓"],对ETF=row["资产"]-ref["资产"],
                                         对基准=diff,回撤改善=row["最大回撤"]-plain["最大回撤"]))
                        if tag=="全程" and cost==1 and name!="基准":
                            parts = attribution(original["fills"],acc["fills"],gate,inp,name)
                            if abs(sum(t["差额"] for t in parts)-diff)>.001:
                                raise ArithmeticError("增益和逐笔归因不一致")
                            trades.extend(dict(样本=era,策略=key,规则=name,**t) for t in parts if abs(t["差额"])>1e-8 or t["类别"]!="共同")
            for pct in (15,20,25,30):
                for stock in (0,5):
                    ref,_ = replay(i,z,(pct+stock)/100,0.)
                    r,daily = replay(i,z,pct/100,stock/100,g=(BASE,"基准"))
                    crash = (1+daily.回撤)*(1-.35*daily.曝险)-1
                    budgets.append(dict(样本=era,区间=tag,开始=idx[i],结束=idx[z-1],基金预算=pct,
                                        热点预算=stock,资产=r["资产"],年化=r["资金年化"],回撤=r["最大回撤"],
                                        压力回撤=r["同跌25"],同跌35=crash.min(),最高仓位=r["最高仓位"],
                                        对等额ETF=r["资产"]-ref["资产"],对照压力回撤=ref["同跌25"],
                                        对照资产=ref["资产"]))
    w = s.save(out,rows,"windows")
    s.save(out,pd.concat(signals),"signals")
    s.save(out,budgets,"budgets")
    cols = ["样本","策略","规则","信号日","买入日","代码","类别","基准损益","暂停组损益","差额"]
    ledger = s.save(out,pd.DataFrame(trades,columns=cols),"changes")
    summary = []
    for (era,k,g),data in w.groupby(["样本","策略","规则"],sort=False):
        a = data[(data.区间=="全程") & (data.费用==1)].iloc[0]
        r = data[data.区间=="滚动"]
        t = ledger[(ledger.样本==era)&(ledger.策略==k)&(ledger.规则==g)]
        block = t[t.类别=="直接暂停"].基准损益
        summary.append(dict(样本=era,策略=k,规则=g,买入=a.买入,年化=a.年化,回撤=a.回撤,压力回撤=a.压力回撤,
                            热点回撤=a.热点回撤,对ETF=a.对ETF,对基准=a.对基准,
                            双倍对基准=data[data.费用==2].对基准.item(),窗口=len(r),
                            领先=(r.对基准>.001).sum(),持平=(r.对基准.abs()<=.001).sum(),
                            回撤减轻=(r.回撤改善>1e-8).sum(),直接暂停=len(block),
                            错过盈利笔数=(block>0).sum(),错过盈利=block.clip(lower=0).sum(),
                            避开亏损=-block.clip(upper=0).sum(),其余影响=a.对基准+block.sum()))
    s.save(out,summary,"summary")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history",type=Path,help="可选，传入六段历史行情缓存")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    args = p.parse_args()
    run(args.history,args.out,args.capital,args.monthly)
