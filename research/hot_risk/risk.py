"""热点股卖出、低价过滤、成交尾部风险和收益集中度复核。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joint"))
import joint as j

BASE = "止盈25"
END = len(j.DAYS)


def key(t):
    return t.symbol, t.entry_date


def signal_price(t, arrays):
    a = arrays[t.symbol]
    return a["raw_close"][a["date_to_idx"][t.signal_date]]


def strategies(inp):
    def candidates(target=25, stop=10, mode="fixed_tp30"):
        return inp.candidates("连续二板", j.bt.signal_ma10_shrink_lowbuy, mode,
                              use_hs_ma20=True, min_breadth=4, sl=-stop/100,
                              take_profit=target/100, consecutive=True)

    pools = {f"止盈{n}": candidates(n) for n in (25, 15, 18, 19, 20, 21, 22, 24, 26, 30, 40, 50)}
    pools["分批30"] = candidates(30, mode="partial_tp30_runner")
    pools["两阶段"] = candidates(30, mode="two_stage")
    for n in (8, 9, 11, 12, 13):
        pools[f"止损{n}"] = candidates(stop=n)
    gate = j.weather(inp)
    pools["双弱"] = [t for t in pools[BASE] if gate.at[t.signal_date, "双弱"]]
    for floor in (1.5, 2, 3, 5):
        pools[f"至少{floor}元"] = [t for t in pools[BASE] if signal_price(t, inp.arrays) >= floor]
    return pools


def trade_pnl(t, a):
    if t.exit_date:
        return t.net_return * t.allocation
    basis = t.shares * a["raw_open"][a["date_to_idx"][t.entry_date]]
    mark = a["ac"][a["date_to_idx"][t.mark_date]]
    return (t.partial_realized_ratio-1)*t.allocation + basis*(1-t.partial_exit_frac)*mark/t.entry_price


def sell_signal(a, entry):
    """仅复核基准的首个触发日。与真实持仓对应，不利用后续高点。"""
    for k in range(entry, min(entry+91, a["n"])):
        change = a["ac"][k]/a["ao"][entry]-1
        if k == entry+90 or change <= -.10+1e-12 or change >= .25-1e-12:
            return k
    return None


def order_audit(t, arrays, days, *, executed=True):
    a = arrays[t.symbol]
    idx = a["date_to_idx"]
    entry = idx[t.entry_date]
    sig = sell_signal(a, entry)
    filled = j.bt._find_sell_open_idx(a, sig) if sig is not None else None
    if (a["dates"][filled] if filled is not None else None) != t.exit_date:
        raise AssertionError("独立卖出日复核失败")
    row = dict(代码=t.symbol, 名称=t.name, 买入信号=t.signal_date,
               信号原价=signal_price(t, arrays), 买入日=t.entry_date, 买入原价=a["raw_open"][entry],
               股数=t.shares, 买入成本=t.allocation, 卖出原因=t.exit_reason, 卖出日=t.exit_date,
               估值日=t.exit_date or t.mark_date, 净损益=trade_pnl(t, a) if executed else None, 平仓收益=t.net_return,
               跌停阻卖=0, 缺报价=0, 其他阻卖=0)
    if sig is None:
        return row
    day = a["dates"][sig]
    row.update(卖出信号=day, 信号收益=a["ac"][sig]/t.entry_price-1)
    stop = days.index(t.exit_date) if t.exit_date else len(days)
    for d in days[days.index(day)+1:stop]:
        k = idx.get(d)
        if k is None:
            row["缺报价"] += 1
        elif 0 < a["raw_open"][k] <= a["limit_down"][k]+1e-8:
            row["跌停阻卖"] += 1
        else:
            row["其他阻卖"] += 1
    if filled is not None:
        row.update(卖出原价=a["raw_open"][filled], 信号至成交=a["ao"][filled]/a["ac"][sig]-1)
        # 卖出日开盘到其后第 N 个市场交易日收盘，缺报价不替换。
        for n in (5, 10, 20):
            if stop+n < len(days) and days[stop+n] in idx:
                row[f"卖后{n}日"] = a["ac"][idx[days[stop+n]]]/a["ao"][filled]-1
    return row


def stress(audit, value, benchmark):
    """只改回款，冻结后续订单。额外连续跌停为假设折价，不修改历史成交。"""
    closed = audit.dropna(subset=["卖出日"])
    stops = closed[closed.卖出原因.str.startswith("硬止损")]
    rows = []
    for label, x in [("全部止损", stops), ("低于3元止损", stops[stops.信号原价 < 3]),
                     ("低于3元最差一笔", closed[closed.信号原价 < 3].nsmallest(1, "平仓收益"))]:
        for factor in ((0.,) if label.endswith("一笔") else (.9, .81, .729)):
            loss = ((x.买入成本+x.净损益)*(1-factor)).sum()
            rows.append(dict(范围=label, 笔数=len(x), 净回款折价=1-factor, 少收=loss,
                             压力期末=value-loss, 相对ETF=value-loss-benchmark))
    return rows


def run(out, capital, monthly, trials):
    out.mkdir(exist_ok=True, parents=True)
    inp = j.load_inputs()
    pools = strategies(inp)
    replay, hot, _ = j.accounts(inp, pools, capital, monthly)

    def save(rows, name):
        df = pd.DataFrame(rows)
        df.to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig", float_format="%.12g")
        return df

    def account(g, i=0, z=END, cost=1):
        return hot(i, z, .10, 5, .20, g, cost)

    names = tuple(pools)
    variants, ledger = [], []
    for tag, i, z in j.windows():
        for cost in (1, 2):
            ref, _ = replay(i, z, .45, 0., cost=cost)
            for name in pools:
                row, daily = replay(i, z, .35, .10, g=name, cost=cost)
                acc = account(name, i, z, cost)
                pnl = daily.热点账户.iloc[-1] - .10*row["投入"]
                fills = acc["fills"]
                trades = [trade_pnl(t, inp.arrays[t.symbol]) for t in fills]
                if not np.isclose(sum(trades), pnl, atol=.001, rtol=0):
                    raise AssertionError("交易和资金不平")
                if tag == "全程" and cost == 1:
                    for t, gain in zip(fills, trades):
                        ledger.append(dict(方案=name, 代码=t.symbol, 名称=t.name, 信号日=t.signal_date,
                                           信号原价=signal_price(t, inp.arrays), 买入日=t.entry_date,
                                           买入成本=t.allocation, 首卖=t.partial_exit_date, 卖出日=t.exit_date,
                                           原因=t.exit_reason, 净损益=gain, 平仓收益=t.net_return))
                variants.append(dict(区间=tag, 方案=name, 费用倍数=cost, 开始=row["开始"], 结束=row["结束"],
                                     买入=len(fills), 旧价持仓=row["旧价持仓"], 热点净赚=pnl,
                                     资产=row["资产"], 对照差额=row["资产"]-ref["资产"],
                                     资金年化=row["资金年化"], 最大回撤=row["最大回撤"],
                                     同跌25=row["同跌25"], 前五盈利=sum(sorted([v for v in trades if v>0], reverse=True)[:5])))
    result = save(variants, "windows")
    ledger = save(ledger, "fills")
    keys = ["代码", "买入日"]
    by_entry = (ledger[ledger.方案.isin([BASE, "止盈20"])]
                .pivot(index=keys, columns="方案", values="净损益").reset_index())
    by_entry["归属"] = np.select([by_entry.止盈25.isna(), by_entry.止盈20.isna()],
                              ["只在20", "只在25"], default="共同买入")
    by_entry["差额"] = by_entry.止盈20.fillna(0)-by_entry.止盈25.fillna(0)
    save(by_entry, "switch")

    summary = []
    for name, group in result.groupby("方案", sort=False):
        x = group[group.费用倍数 == 1]
        y = group[group.费用倍数 == 2]
        a = x[x.区间 == "全程"].iloc[0]
        r = x[x.区间 == "滚动"]
        summary.append(dict(方案=name, 买入=a.买入, 热点净赚=a.热点净赚, 组合期末=a.资产,
                            年化=a.资金年化, 最大回撤=a.最大回撤, 同跌25=a.同跌25,
                            对照差额=a.对照差额, 双倍差额=y.loc[y.区间=="全程","对照差额"].item(),
                            后段差额=x.loc[x.区间=="后段","对照差额"].item(),
                            领先=(r.对照差额>0).sum(), 双倍领先=(y.loc[y.区间=="滚动","对照差额"]>0).sum(),
                            中位差额=r.对照差额.median(), 最差差额=r.对照差额.min(),
                            扣前五净赚=a.热点净赚-a.前五盈利))
    print(save(summary, "summary").round(3).to_string(index=False), flush=True)
    a = summary[0]
    ref = a["组合期末"]-a["对照差额"]
    principal = account(BASE)["account"].iloc[-1] - a["热点净赚"]
    fills = account(BASE)["fills"]
    # 候选层仅统计符合开盘价约束且可模拟的信号，未加仓位、整手和可用资金限制。
    possible = []
    for t in pools[BASE]:
        arr = inp.arrays[t.symbol]
        k = arr["date_to_idx"].get(t.entry_date)
        if k is not None and not t.rejected and not arr["unbuyable_open"][k] and arr["raw_open"][k] <= t.order_limit+1e-8:
            x = order_audit(t, inp.arrays, j.DAYS, executed=False)
            possible.append({k:v for k,v in x.items() if k not in ("股数","买入成本","净损益","估值日","平仓收益")})
    save(possible, "eligible")

    audit = save([order_audit(t, inp.arrays, j.DAYS) for t in fills], "execution")
    save(stress(audit, a["组合期末"], ref), "stress")
    top = audit[audit.净损益>0].sort_values("净损益", ascending=False)
    removal = []
    for n in (1, 3, 5, 10):
        cut = top.head(n)
        skip = set(zip(cut.代码, cut.买入日))
        name = f"剔除前{n}"
        pools[name] = [t for t in pools[BASE] if key(t) not in skip]
        row, daily = replay(0, END, .35, .10, g=name)
        removal.append(dict(剔除笔数=n, 剔除盈利=cut.净损益.sum(), 占热点净利=cut.净损益.sum()/a["热点净赚"]
                            if a["热点净赚"] else np.nan, 静态余利=a["热点净赚"]-cut.净损益.sum(),
                            重跑买入=row["买入"], 重跑热点净赚=daily.热点账户.iloc[-1]-.10*row["投入"],
                            重跑对照差额=row["资产"]-ref, 重跑回撤=row["最大回撤"]))
    save(removal, "concentration")
    # 每次试验对所有方案使用同一批随机优先数，只改变同日顺序。
    rng = np.random.default_rng(202612)
    keys = sorted({key(t) for t in pools[BASE]})
    ranks = []
    for trial in range(trials):
        score = dict(zip(keys, rng.random(len(keys))))
        for name in names:
            pool = [replace(t, rank_score=score[key(t)]) for t in pools[name]]
            _, acc = j.bt.simulate_portfolio_curve(pool, inp.arrays, j.DAYS, initial_capital=capital*.1,
                                                    monthly_in=monthly*.1, cash_annual_rate=0.,
                                                    max_positions=5, max_entry_weight=.20, min_commission=5.)
            pnl = acc["account"].iloc[-1] - principal
            ranks.append(dict(试验=trial+1, 方案=name, 热点净赚=pnl,
                              对照差额=a["对照差额"]+pnl-a["热点净赚"]))
    save(ranks, "rank")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capital", type=float, default=1000000)
    parser.add_argument("--monthly", type=float, default=0)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    run(args.out, args.capital, args.monthly, args.trials)
