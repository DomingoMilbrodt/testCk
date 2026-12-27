"""连续二板的持股上限、退潮信号及与四 ETF 的组合回放。"""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HOT = HERE.parents[1] / "hot_stock_model"
sys.path[:0] = [str(HOT / "src"), str(HERE.parent / "validation")]
import walk as w
from hot_stock import strategy_backtest as bt

SEATS = (2, 3, 5, 8, 10)
GATES = ("基准", "涨跌停", "连板率", "双弱", "指数")
D = w.D[w.D >= "2024-01-02"]
M = D.to_period("M").asi8
DAYS = D.strftime("%Y-%m-%d").tolist()


def weather(inputs):
    """每日先冻结股票池，再读当日收盘。成员为前 20 个市场交易日已触发的股票。"""
    calendar = inputs.sessions
    order = {day:i for i,day in enumerate(calendar)}
    records = []
    for ev, a, _ in inputs.valid_events:
        start = order[ev.trigger_date]+1
        for i in range(max(1, start), min(len(calendar), start + 20)):
            day = calendar[i]
            k = a["date_to_idx"].get(day)
            prior = a["date_to_idx"].get(calendar[i-1])
            if k is None or prior is None:
                continue
            up = bool(a["is_zt_close"][k])
            prev = bool(a["is_zt_close"][prior])
            down = a["raw_close"][k] <= a["limit_down"][k] + 1e-8
            records.append((day, ev.symbol, up, down, prev, up and prev))
    x = pd.DataFrame(records, columns=["date","symbol","up","down","prev","repeat"])
    counts = (x.drop_duplicates(["date","symbol"]).groupby("date")
              .agg({"symbol":"size","up":"sum","down":"sum","prev":"sum","repeat":"sum"})
              .reindex(calendar,fill_value=0).rename(columns={"symbol":"members"}))
    three = counts.rolling(3, min_periods=3).sum()
    counts["rate3"] = three.repeat / three.prev.replace(0, np.nan)
    # 样本过少时不触发，三个市场日合计至少十次前日涨停。
    weak = (three.down >= three.up) & (three.down > 0)
    low = (three.prev >= 10) & (counts.rate3 < .20)
    hs = inputs.index_close.reindex(calendar)
    counts["基准"] = True
    counts["涨跌停"] = ~weak
    counts["连板率"] = ~low
    counts["双弱"] = ~(weak & low)
    counts["指数"] = ~((hs < hs.rolling(60).mean()).to_numpy())
    return counts.loc[inputs.dates]


def nav_and_dd(value, flow):
    # 月供在开盘前到账，计入当日收益分母。
    nav = (value / (value.shift(fill_value=0) + flow)).cumprod()
    return nav, nav/nav.cummax().clip(lower=1)-1


def windows():
    yield "全程", 0, len(D)
    yield "后段", int(D.searchsorted("2025-07-01")), len(D)
    for i in np.flatnonzero(~D.to_period("M").duplicated()):
        if M[i] + 11 <= M[-1]:
            yield "滚动", i, int(M.searchsorted(M[i]+12))


class Ramp(w.Trading):
    def __init__(self, start, scale):
        super().__init__({start:w.CORE})
        self.scale = scale

    def masks(self, k, first, month, quarter, delta, goal):
        sell, buy = super().masks(k, first, month, quarter, delta, goal)
        if month and (goal-delta).sum() > self.scale[k]+1e-12:
            sell |= delta < 0
        return sell, buy

    def daily(self, k, unit, goal):
        return goal, np.full(5, np.inf), 1-self.scale[k]


def load_inputs():
    data = HOT / "data"
    inp = bt.load_wave_inputs(data/"double_zt_events.csv", data/"triggered_klines.csv.gz",
                              data/"hs300_benchmark.csv")
    if inp.dates != DAYS:
        raise ValueError("交易日不一致，请先核对两组缓存")
    return inp


def accounts(inp, filtered, capital, monthly, *, calendar=None):
    """为同一组入金配置共享 ETF 回放，股票按候选集分别独立成交。"""
    if capital <= 0 or monthly < 0:
        raise ValueError("本金须为正，月供不能为负")
    sessions = D if calendar is None else pd.DatetimeIndex(calendar)
    labels = sessions.strftime("%Y-%m-%d").tolist()
    months = sessions.to_period("M").asi8
    if calendar is not None and (not labels or labels!=inp.dates or sessions[0]<w.D[w.FIRST]):
        raise ValueError("两组交易日不匹配或 ETF 历史不足")

    @lru_cache(128)
    def etf(i, z, share, cost):
        start = w.D.get_loc(sessions[i])
        age = w.D.to_period("M").asi8 - months[i]
        scale = np.array([.5,.75,1.])[age.clip(0,2)]
        rule = Ramp(start, scale)
        _, t, orders = w.b.simulate(
            "超额", .35, 0., "现金", start=start, stop=start+z-i, initial=capital*share,
            monthly_in=monthly*share, rate=0., cost=cost, policy=rule, daily_target=rule.daily,
            target_path=w.targets(w.CORE)*scale[:,None], detail=True)
        if not t.index.equals(sessions[i:z]):
            raise ValueError("ETF 日期偏移")
        return t.资产, t.资产-t.现金元, orders

    @lru_cache(256)
    def hot(i,z,share,n,cap,g,cost):
        candidates = [t for t in filtered[g] if labels[i] <= t.entry_date <= labels[z-1]]
        _, account = bt.simulate_portfolio_curve(
            candidates, inp.arrays, labels[i:z], initial_capital=capital*share,
            monthly_in=monthly*share, cash_annual_rate=0., max_positions=n,
            max_entry_weight=cap, cost_multiplier=cost, min_commission=5.)
        return account

    def replay(i,z,e,h,n=5,cap=.20,g="基准",cost=1):
        if e+h > 1+1e-10:
            raise ValueError("资金重复使用")
        days = sessions[i:z]
        flow = pd.Series(np.where(~days.to_period("M").duplicated(),monthly,0.),index=days)
        flow.iloc[0] = capital
        t = pd.DataFrame({"入金":flow,"累计本金":flow.cumsum()})
        t["预留现金"] = t.累计本金 * (1-e-h)
        if e:
            t["ETF账户"],t["ETF市值"],_ = etf(i,z,e,cost)
        else:
            t["ETF账户"] = t["ETF市值"] = 0.
        count = stale = 0
        if h:
            a = hot(i,z,h,n,cap,g,cost)
            t["热点账户"] = a["account"]
            t["个股市值"] = t.热点账户-a["cash"]
            t["最大单股"] = a["largest"]
            count = a["executed_trades"]
            stale = sum(not x.exit_date and x.mark_date != labels[z-1] for x in a["fills"])
        else:
            t["热点账户"] = t["个股市值"] = t["最大单股"] = 0.
        t["资产"] = t.预留现金+t.ETF账户+t.热点账户
        t["现金"] = t.资产-t.ETF市值-t.个股市值
        if t.isna().any().any() or t.现金.min() < -1e-5:
            raise ArithmeticError("账户异常")
        t["净值"],t["回撤"] = nav_and_dd(t.资产,flow)
        t["曝险"] = (t.ETF市值+t.个股市值)/t.资产
        t["同跌20"] = (1+t.回撤)*(1-.20*t.曝险)-1
        t["股跌30基金跌20"] = t.同跌20-(1+t.回撤)*.10*t.个股市值/t.资产
        t["极端"] = (1+t.回撤)*(1-.25*t.曝险)-1
        row = dict(开始=days[0],结束=days[-1],ETF=e,热点=h,只数=n,单股上限=cap,开关=g,费用倍数=cost,
                   买入=count,旧价持仓=stale,投入=flow.sum(),资产=t.资产.iloc[-1],
                   资金年化=w.b.dyn.study.xirr(days,flow.to_numpy(),t.资产.iloc[-1]),
                   累计净值收益=t.净值.iloc[-1]-1,最大回撤=t.回撤.min(),谷底=t.回撤.idxmin(),
                   平均仓位=t.曝险.mean(),最高仓位=t.曝险.max(),单股峰值=(t.最大单股/t.资产).max(),
                   个股峰值=(t.个股市值/t.资产).max(),同跌20=t.同跌20.min(),
                   股跌30基金跌20=t.股跌30基金跌20.min(),同跌25=t.极端.min())
        return row, t

    return replay, hot, etf


def run(out, capital, monthly):
    if capital <= 0 or monthly < 0:
        raise ValueError("本金须为正，月供不能为负")
    out.mkdir(parents=True, exist_ok=True)
    inp = load_inputs()
    gate = weather(inp)
    pool = inp.candidates("连续二板", bt.signal_ma10_shrink_lowbuy, "fixed_tp30",
                          use_hs_ma20=True, min_breadth=4, sl=-.10, take_profit=.25, consecutive=True)
    filtered = {g:[t for t in pool if gate.at[t.signal_date,g]] for g in GATES}

    def save(x, name):
        df = pd.DataFrame(x)
        df.to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig", float_format="%.10g")
        return df

    save(gate.rename_axis("日期").reset_index(), "weather")

    replay, hot, etf = accounts(inp, filtered, capital, monthly)
    grid, controls, mix, daily = [], [], [], []
    # 仓位上限在下单时生效。不同持股数另做总预算同为 50% 的对照。
    for n in SEATS:
        for cap in (.05,.10,.15,.20,.50/n):
            row,_ = replay(0,len(D),0.,1.,n,cap)
            grid.append(row)
    save(pd.DataFrame(grid).drop_duplicates(), "positions")
    variants = []
    plans = [(e,0.) for e in (.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,1.)]
    plans += [(e,h) for e in (.25,.35,.50) for h in (.05,.10,.15)]
    for tag,i,z in windows():
        for g in GATES:
            for cap in (.10,.20):
                row,_ = replay(i,z,0.,1.,cap=cap,g=g)
                controls.append(dict(区间=tag,候选=len([x for x in filtered[g] if DAYS[i]<=x.entry_date<=DAYS[z-1]]),**row))
        # 只在一组预先固定的预算上比较退潮规则，另存以免混入基准配比对照。
        for cost in (1,2):
            base,_ = replay(i,z,.45,0.,cost=cost)
            for g in GATES:
                row,_ = replay(i,z,.35,.10,g=g,cost=cost)
                variants.append(dict(区间=tag,对照差额=row["资产"]-base["资产"],
                                     回撤改善=row["最大回撤"]-base["最大回撤"],**row))
        for e,h in plans:
            for cost in (1,2):
                row,t = replay(i,z,e,h,cost=cost)
                mix.append(dict(区间=tag,**row))
                if tag=="全程" and cost==1:
                    daily.append(t.rename_axis("日期").reset_index().assign(ETF=e,热点=h))
    save(variants,"joint_filters")
    filters = save(controls,"filters")
    result = save(mix,"portfolios")
    save(pd.concat(daily),"daily")
    save(pd.concat([pd.DataFrame([vars(t) for t in hot(0,len(D),h,5,.20,"基准",1)["fills"]])
                    .assign(热点=h) for h in (.05,.10,.15)]),"stocks")
    save(pd.concat([etf(0,len(D),e,1)[2].assign(ETF=e) for e in (.25,.35,.50)]),"etfs")
    for df,group in [(filters,["开关","单股上限"]),(result,["ETF","热点"])]:
        x=df[(df.区间=="全程") & (df.费用倍数==1)]
        print(x[group+["买入","资产","资金年化","最大回撤","个股峰值","同跌20","股跌30基金跌20","同跌25"]].round(4).to_string(index=False))
    print("旧价持仓数",filters.旧价持仓.sum(),result.旧价持仓.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capital",type=float,default=1000000)
    ap.add_argument("--monthly",type=float,default=0)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    run(args.out,args.capital,args.monthly)
