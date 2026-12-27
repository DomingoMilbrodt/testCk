"""预先固定代码抽样，检验较早阶段的热点股子账户。"""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fetch import HOT, ROOT, sample, all_codes
sys.path[:0] = [str(ROOT/"hot_stock_model/src"),str(ROOT/"research/selection")]
from hot_stock.client import StockMeta, classify_board, parse_kline_rows_to_dataframe
from hot_stock.detector import detect_limit_ups, extract_double_limit_up_events
from hot_stock.features import build_event_feature_row
import selection as s


def prepare(dest, out, codes):
    """退市与代码变动可能导致无数据，记录覆盖范围，不把缺失当作零收益。"""
    dates = pd.read_csv(HOT/"hs300_benchmark.csv")
    dates = dates[dates.date < "2024-01-01"]
    dates.to_csv(dest/"index.csv",index=False)
    coverage, signals, quotes = [], [], []
    for symbol in codes:
        path = dest/(symbol+".gz")
        check = dict(代码=symbol, 交易日=0, 事件=0)
        coverage.append(check)
        if not path.exists():
            continue
        arr = json.loads(gzip.decompress(path.read_bytes()))
        d = parse_kline_rows_to_dataframe(arr)
        d = d[d.date < "2024-01-01"].copy()
        active = d[d.date >= "2022-01-01"]
        if active.empty:
            continue
        board, ratio = classify_board(symbol)
        meta = StockMeta(symbol,symbol[2:],symbol,board,ratio,False)
        check.update(交易日=len(active), 首日=active.date.iloc[0], 末日=active.date.iloc[-1],
                     有换手=active.turnover_pct.notna().sum())
        # 本次只需要 2021 年底后的事件，排除短历史证券的首五条记录。
        flags = detect_limit_ups(d,ratio,ipo_cutoff_date="2021-01-01")
        events = extract_double_limit_up_events(flags,meta,scan_start_date="2021-12-27",
                                                scan_end_date="2023-12-29")
        check["事件"] = len(events)
        if events:
            for ev in events:
                item = build_event_feature_row(flags,meta,ev)
                signals.append({k:item[k] for k in ("symbol","code","name","board","trigger_date",
                                "first_zt_date","gap_days","turnover_t","est_float_cap_yi_t","ret_pre_60d")})
            quotes.append(d.assign(symbol=symbol))
    s.save(out,coverage,"coverage")
    s.save(dest,coverage,"coverage")
    pd.DataFrame(signals).to_csv(dest/"events.csv",index=False)
    pd.concat(quotes).to_csv(dest/"bars.csv.gz",index=False,compression={"method":"gzip","compresslevel":1})


def filtered(pool, inp, mode):
    trades = []
    for t in pool:
        a = inp.arrays[t.symbol]
        u = a["date_to_idx"][t.trigger_date]
        k = a["date_to_idx"][t.signal_date]
        ok = a["turn"][u] <= 10 and a["turn"][k] <= 3
        if mode=="原版" or ok:
            trades.append(t)
    return trades


def run(dest, out, capital, monthly, pilot=False, reuse=False):
    out.mkdir(exist_ok=True,parents=True)
    codes = sample() if pilot else all_codes()
    if not reuse:
        prepare(dest,out,codes)
    else:
        if set(pd.read_csv(dest/"coverage.csv").代码)!=set(codes):
            raise ValueError("缓存代码不一致")
        (out/"coverage.csv").write_bytes((dest/"coverage.csv").read_bytes())
    old = s.j.bt.load_wave_inputs(dest/"events.csv", dest/"bars.csv.gz", dest/"index.csv",
                                   start_date="2022-01-01")
    codes = set(codes)
    # 近期样本也只在相同代码内计算市场广度，无法恢复原扫描遗漏的股票。
    ev = pd.read_csv(HOT/"double_zt_events.csv",dtype={"code":str})
    ev[ev.symbol.isin(codes)].to_csv(dest/"recent.csv",index=False)
    new = s.j.bt.load_wave_inputs(dest/"recent.csv",HOT/"triggered_klines.csv.gz",HOT/"hs300_benchmark.csv")
    data, fills, paired = [], [], []
    for era,inp in [("早期",old),("近期",new)]:
        joint_days = [d for d in inp.dates if d >= "2022-04-01"]
        for breadth in (1,2,4):
            pool = inp.candidates("连续二板",s.j.bt.signal_ma10_shrink_lowbuy,"fixed_tp30",
                                  min_breadth=breadth,use_hs_ma20=True,sl=-.10,take_profit=.25,consecutive=True)
            for mode in ("原版","双换手"):
                chosen = filtered(pool,inp,mode)
                joint_inp = replace(inp,dates=joint_days)
                replay,_,_ = s.j.accounts(joint_inp,{mode:chosen},capital,monthly,calendar=joint_days)
                for cost in (1,2):
                    index,_ = replay(0,len(joint_days),.35,0.,cost=cost)
                    row,_ = replay(0,len(joint_days),.30,.05,g=mode,cost=cost)
                    paired.append(dict(样本=era,广度=breadth,方案=mode,费用=cost,开始=joint_days[0],结束=joint_days[-1],
                                       本金=row["投入"],买入=row["买入"],组合资产=row["资产"],组合年化=row["资金年化"],
                                       组合回撤=row["最大回撤"],对照资产=index["资产"],对照年化=index["资金年化"],
                                       对照回撤=index["最大回撤"],对ETF=row["资产"]-index["资产"],
                                       旧价持仓=row["旧价持仓"]))
                for tag in ["全程", *sorted(set(d[:4] for d in inp.dates))]:
                    days = [d for d in inp.dates if tag=="全程" or d.startswith(tag)]
                    candidates = [t for t in chosen if days[0]<=t.entry_date<=days[-1]]
                    _,acc = s.j.bt.simulate_portfolio_curve(
                        candidates,inp.arrays,days,initial_capital=.05*capital,monthly_in=.05*monthly,
                        max_entry_weight=.20,cash_annual_rate=0.,max_positions=5,min_commission=5.)
                    live = acc["fills"]
                    principal = .05*(capital+monthly*(len(set(d[:7] for d in days))-1))
                    gain = acc["account"].iloc[-1]-principal
                    pnl = [s.trade_pnl(t,inp.arrays[t.symbol]) for t in live]
                    if not np.isclose(sum(pnl),gain,rtol=0,atol=.001):
                        raise ValueError("逐笔损益不符")
                    hs = inp.index_close.loc[days]
                    data.append(dict(样本=era,起点=days[0],终点=days[-1],区间=tag,广度=breadth,方案=mode,
                                     候选=len(candidates),买入=len(live),未平=sum(not t.exit_date for t in live),
                                     旧价持仓=sum(not t.exit_date and t.mark_date!=days[-1] for t in live),
                                     本金=principal,净损益=gain,净值收益=acc["total_return"],
                                     最大回撤=acc["max_drawdown"],指数涨跌=hs.iloc[-1]/hs.iloc[0]-1))
                    if tag=="全程":
                        for t,v in zip(live,pnl):
                            fills.append(dict(样本=era,广度=breadth,方案=mode,代码=t.symbol,信号日=t.signal_date,
                                              买入日=t.entry_date,卖出日=t.exit_date,末次估值=t.exit_date or t.mark_date,
                                              损益=v,退出=t.exit_reason))
    s.save(out,paired,"sample_joint")
    s.save(out, fills,"sample_fills")
    r = s.save(out, data,"sample")
    print(r[r.区间=="全程"].round(4).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reuse",action="store_true",help="复用本次准备的同组样本")
    p.add_argument("--pilot",action="store_true",help="只跑初始抽样")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    args = p.parse_args()
    run(args.dest,args.out,args.capital,args.monthly,args.pilot,args.reuse)
