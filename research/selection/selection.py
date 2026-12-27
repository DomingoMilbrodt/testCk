"""连续二板的排序、量能过滤与指数环境。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "hot_risk"), str(HERE.parent / "joint")]
import joint as j
from risk import trade_pnl

BASE = "原排序"
END = len(j.DAYS)
CUT = int(j.D.searchsorted("2025-07-01"))
RANK = {
    BASE: lambda x: x.原分,
    "去涨幅": lambda x: .002*x.估值 + .01*x.启动换手,
    "去市值": lambda x: x.涨幅 + .01*x.启动换手,
    "去换手": lambda x: x.涨幅 + .002*x.估值,
    "低涨幅": lambda x: x.涨幅,
    "小市值": lambda x: x.估值,
    "启动低换手": lambda x: x.启动换手,
    "回踩低换手": lambda x: x.回踩换手,
    "回踩高换手": lambda x: -x.回踩换手,
    "缩量多": lambda x: x.量比,
    "缩量少": lambda x: -x.量比,
    "原分倒序": lambda x: -x.原分,
}
FILTER = {
    "启动换手≤15%": lambda x: x.启动换手 <= 15,
    "启动换手≤10%": lambda x: x.启动换手 <= 10,
    "回踩换手≤5%": lambda x: x.回踩换手 <= 5,
    "回踩换手≤3%": lambda x: x.回踩换手 <= 3,
    "量比≤50%": lambda x: x.量比 <= .50,
    "量比≤40%": lambda x: x.量比 <= .40,
}
MARKET = {
    "不看均线": lambda x: True,
    "只看60日线": lambda x: x.高于60,
    "双线上方": lambda x: x.高于20 and x.高于60,
    "20日线上且60日线走高": lambda x: x.高于20 and x.长线走高,
}


def features(inp, pool):
    ev = inp.events.set_index(["symbol", "trigger_date"], verify_integrity=True)
    hs = inp.index_close
    ma20 = hs.rolling(20).mean()
    ma60 = hs.rolling(60).mean()
    rising = ma60 > ma60.shift(5)
    rows = []
    for t in pool:
        a = inp.arrays[t.symbol]
        d = t.signal_date
        k = a["date_to_idx"][d]
        u = a["date_to_idx"][t.trigger_date]
        e = ev.loc[(t.symbol,t.trigger_date)]
        volume = a["vol"][k] / a["vol"][max(0,u-4):u+1].mean()
        if not np.isclose(e.turnover_t, a["turn"][u]):
            raise ValueError("事件与日线的触发日换手不一致")
        pre = e.ret_pre_60d if pd.notna(e.ret_pre_60d) else .20
        cap = e.est_float_cap_yi_t if pd.notna(e.est_float_cap_yi_t) else 100.
        if not np.isclose(pre + .002*cap + .01*e.turnover_t, t.rank_score):
            raise ValueError("原排序无法还原")
        if not np.isfinite([a["turn"][k], volume, ma60[d], ma20[d]]).all():
            raise ValueError("需要完整换手、成交量与指数数据")
        rows.append(dict(代码=t.symbol, 启动日=t.trigger_date, 信号日=d, 入场日=t.entry_date,
                         涨幅=pre, 涨幅填补=pd.isna(e.ret_pre_60d), 估值=cap, 启动换手=e.turnover_t,
                         回踩换手=a["turn"][k], 量比=volume, 原分=t.rank_score, 高于20=hs[d]>ma20[d],
                         高于60=hs[d]>ma60[d], 长线走高=rising[d]))
    return pd.DataFrame(rows)


def variants(pool, f):
    if f.duplicated(["代码","入场日"]).any() or len(pool) != len(f):
        raise ValueError("信号重复或缺失")
    aligned = list(zip(pool, f.itertuples(index=False)))
    if any((t.symbol,t.entry_date)!=(x.代码,x.入场日) for t,x in aligned):
        raise ValueError("信号错位")
    standard = [(t,x) for t,x in aligned if x.高于20]
    by_name = {name:[replace(t,rank_score=score(x)) for t,x in standard]
               for name,score in RANK.items()}
    by_name.update({name:[t for t,x in standard if keep(x)] for name,keep in FILTER.items()})
    by_name.update({name:[t for t,x in aligned if keep(x)] for name,keep in MARKET.items()})
    return by_name


def fixed_horizon(t, a, days, order):
    # 只用于事后诊断。下单被拒的名额收益为零，不用次日成交信息重排。
    end = order[t.entry_date] + 19
    k = a["date_to_idx"].get(t.entry_date)
    rejected = (k is None or bool(t.rejected) or a["unbuyable_open"][k]
                or a["raw_open"][k] > t.order_limit+1e-8)
    if end >= len(days):
        return rejected, np.nan
    if rejected:
        return True, 0.
    last = a["date_to_idx"].get(days[end])
    return False, np.nan if last is None else a["ac"][last]/a["ao"][k]-1


def diagnostics(inp, pool, f, out):
    order = {d:i for i,d in enumerate(j.DAYS)}
    d = f.copy()
    d[["拒单","二十日"]] = pd.DataFrame(
        [fixed_horizon(t, inp.arrays[t.symbol], j.DAYS, order) for t in pool])
    d["环境"] = np.where(d.高于20,"上","下") + pd.Series(np.where(d.高于60,"上","下"))
    save(out,d,"candidates")
    rows = []
    for name,x in d.groupby("环境"):
        # 每天先等权，再跨日期平均，避免信号密集日获得更高权重。
        complete = x.groupby("信号日").filter(lambda y:y.二十日.notna().all())
        means = complete.groupby("信号日").二十日.mean()
        rows.append(dict(环境=name, 候选=len(x), 日期=x.信号日.nunique(), 拒单=x.拒单.sum(),
                         有效日=len(means), 有效候选=len(complete), 日组平均=means.mean(),
                         正收益日=(means>0).sum(), 正收益候选=(complete.二十日>0).sum()))
    save(out, rows, "market")
    picks = []
    for day,x in d[d.高于20].groupby("信号日"):
        if len(x)<2 or x.二十日.isna().any():
            continue
        for name,fn in RANK.items():
            first = min(x.itertuples(), key=lambda v:(fn(v),v.代码))
            picks.append(dict(信号日=day, 方案=name, 候选=len(x), 首选=first.代码, 首选收益=first.二十日,
                              等权收益=x.二十日.mean(), 首选超额=first.二十日-x.二十日.mean()))
    chosen = save(out, picks, "picks")
    return chosen.groupby("方案").首选超额.mean()


def save(out, rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig", float_format="%.12g")
    return df


def run(out, capital, monthly):
    out.mkdir(parents=True, exist_ok=True)
    inp = j.load_inputs()
    pool = inp.candidates("连续二板", j.bt.signal_ma10_shrink_lowbuy, "fixed_tp30",
                          min_breadth=4, sl=-.10, take_profit=.25, consecutive=True)
    f = features(inp, pool)
    by_name = variants(pool, f)
    alpha = diagnostics(inp, pool, f, out)
    replay, hot, _ = j.accounts(inp, by_name, capital, monthly)
    windows, ledger = [], []
    for tag,i,z in [("前段",0,CUT),*j.windows()]:
        for cost in (1,2):
            control, _ = replay(i,z,.45,0.,cost=cost)
            base, _ = replay(i,z,.35,.10,g=BASE,cost=cost)
            for name in by_name:
                row,daily = replay(i,z,.35,.10,g=name,cost=cost)
                account = hot(i,z,.10,5,.20,name,cost)
                trades = account["fills"]
                pnl = [trade_pnl(t, inp.arrays[t.symbol]) for t in trades]
                gain = daily.热点账户.iloc[-1] - row["投入"]*.10
                if abs(sum(pnl)-gain) > .001:
                    raise ArithmeticError("热点损益与账户不符")
                if tag=="全程" and cost==1:
                    for t,v in zip(trades,pnl):
                        ledger.append(dict(方案=name, 代码=t.symbol, 名称=t.name, 信号日=t.signal_date,
                                           买入日=t.entry_date, 卖出日=t.exit_date, 原因=t.exit_reason,
                                           股数=t.shares, 成本=t.allocation, 净损益=v, 收益率=t.net_return))
                windows.append(dict(方案=name, 区间=tag, 起点=row["开始"], 终点=row["结束"], 费用倍数=cost,
                                    买入=len(trades), 旧价持仓=row["旧价持仓"], 热点净赚=gain,
                                    扣前五=gain-sum(sorted([v for v in pnl if v>0],reverse=True)[:5]),
                                    组合期末=row["资产"], 组合年化=row["资金年化"], 最大回撤=row["最大回撤"],
                                    同跌25=row["同跌25"], 对ETF=row["资产"]-control["资产"],
                                    对原版=row["资产"]-base["资产"]))
    save(out, ledger, "fills")
    w = save(out, windows, "windows")
    # 每轮删去一个自然月的入场机会，整段重新竞价，不撤销既有持仓与卖单。
    sensitivity = []
    for month in sorted({d[:7] for d in j.DAYS}):
        for name, candidates in by_name.items():
            pool_m = [t for t in candidates if t.entry_date[:7]!=month]
            _, acc = j.bt.simulate_portfolio_curve(
                pool_m, inp.arrays, j.DAYS, initial_capital=capital*.10, monthly_in=monthly*.10,
                cash_annual_rate=0., max_positions=5, max_entry_weight=.20, min_commission=5.)
            delta = acc["account"].iloc[-1] - hot(0,END,.10,5,.20,name,1)["account"].iloc[-1]
            orig = w[(w.区间=="全程") & (w.费用倍数==1) & (w.方案==name)].iloc[0]
            if name==BASE:
                base_delta = delta
            sensitivity.append(dict(方案=name, 跳过月份=month, 对ETF=orig.对ETF+delta,
                                    对原版=orig.对原版+delta-base_delta, 期末变化=delta))
    months = save(out, sensitivity, "skip")
    summary = []
    for name,candidates in by_name.items():
        x = w[w.方案==name]
        normal = x[x.费用倍数==1]
        full = normal[normal.区间=="全程"].iloc[0]
        roll = normal[normal.区间=="滚动"]
        double = x[x.费用倍数==2]
        m = months[months.方案==name]
        summary.append(dict(方案=name, 候选=len(candidates), 买入=full.买入, 组合期末=full.组合期末,
                            年化=full.组合年化, 最大回撤=full.最大回撤, 同跌25=full.同跌25,
                            对ETF=full.对ETF, 对原版=full.对原版,
                            双倍对ETF=double.loc[double.区间=="全程","对ETF"].item(),
                            前段对ETF=normal.loc[normal.区间=="前段","对ETF"].item(),
                            后段对ETF=normal.loc[normal.区间=="后段","对ETF"].item(),
                            胜ETF=(roll.对ETF>0).sum(), 胜原版=(roll.对原版>0).sum(),
                            双倍胜ETF=(double.loc[double.区间=="滚动","对ETF"]>0).sum(),
                            中位差额=roll.对ETF.median(), 最差差额=roll.对ETF.min(),
                            跳月胜ETF=(m.对ETF>0).sum(), 跳月最差=m.对ETF.min(),
                            首选超额=alpha.get(name,np.nan)))
    s = save(out, summary, "summary")
    print(s[["方案","买入","对ETF","前段对ETF","后段对ETF","胜ETF","胜原版","跳月胜ETF","首选超额"]].round(4).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capital", type=float, default=1000000)
    p.add_argument("--monthly", type=float, default=0)
    args = p.parse_args()
    run(args.out, args.capital, args.monthly)
