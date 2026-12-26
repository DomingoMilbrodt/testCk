"""从仓库根目录运行 python research/gold/gold.py，离线复现黄金卖出检验。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exits"))
import study

G = "518880"
PRICE = pd.read_csv(ROOT / "518880.csv", index_col=0, parse_dates=[0]).close
assert PRICE.index.is_unique and PRICE.index.is_monotonic_increasing and (PRICE > 0).all()
assert PRICE.loc[study.dates].equals(study.data[G])
BASE = "季度再平衡"
RULES = {
    BASE: ("hold", 120, 0),
    "高于120日线15%": ("stretch", 120, .15),
    "跌破120日线3%": ("trend", 120, .03),
    "跌破200日线3%": ("trend", 200, .03),
    "距120日高点回撤10%": ("drawdown", 120, .10),
    "每日查120日高点回撤10%": ("drawdown", 120, .10, "日"),
    "每日查120日高点回撤10%降至20%": ("drawdown", 120, .10, "日", 2/3),
}
PLANS = {
    "B": ("B", {}),
    "B2": ("B2", {}),
    "B2+估值溢价": ("B2", study.rules["AI_PE与溢价减半"]),
}


def factor(prices, kind, length, threshold, frequency="月", remain=.5):
    """交易日 t 的倍数仅由 t-1 之前（含 t-1）的收盘及交易日历决定。"""
    if kind == "hold":
        return pd.Series(1., index=prices.index)
    prior = prices.shift(1)
    if kind == "drawdown":
        x = 1 - prior / prior.rolling(length).max()
        restore = .03
    elif kind in ("stretch", "trend"):
        x = prior / prior.rolling(length).mean() - 1
        if kind == "trend":
            x = -x
            restore = -threshold
        else:
            restore = .05
    else:
        raise ValueError(kind)
    if frequency == "月":
        x = x.where(~prices.index.to_period("M").duplicated())
    elif frequency != "日":
        raise ValueError(frequency)
    reduced = study.latch(x, threshold, restore)
    return 1 - reduced.astype(float) * (1 - remain)


def account(plan, name, scale, start=61, stop=None, rate=.02):
    portfolio, params = PLANS[plan]
    row, logs, nav = study.run(portfolio, name, params, start, stop, rate,
                               details=True, gold_factor=scale)
    row["方案"] = plan
    gold = [t for t in logs if t[3] == G]
    row["黄金卖出笔数"] = sum(t[4] < 0 for t in gold)
    row["黄金期末份额"] = sum(t[4] for t in gold)
    row["黄金期末占比"] = row["黄金期末份额"] * PRICE.at[row["结束"]] / row["期末资产"]
    row["黄金目标"] = .30 * scale.at[row["结束"]]
    return row, gold, nav


def standalone(p, scale, rate=.02):
    # 独立黄金仓位。首日配置，信号切换时调整，期间让份额自然浮动。
    gold = 0.
    cash = 1.
    prev = None
    path = []
    for day, price, target in zip(p.index, p, scale.loc[p.index]):
        if prev is not None:
            cash *= (1 + rate) ** ((day - prev).days / 365.2425)
        if prev is None or target != last:
            delta = target * (gold * price + cash) - gold * price
            # 买入时保留费用，卖出时从回款扣除。
            delta = min(delta, cash / 1.0005)
            cash -= delta + abs(delta) * .0005
            gold += delta / price
            assert cash >= -1e-10
        path.append(cash + gold * price)
        last, prev = target, day
    path = np.r_[1., path]
    return dict(年化=path[-1] ** (365.2425 / (p.index[-1] - p.index[0]).days) - 1,
                最大回撤=(path / np.maximum.accumulate(path) - 1).min())


def episodes(name, scale):
    state = scale < 1
    start = state[state & ~state.shift(fill_value=False)].index
    end = state[~state & state.shift(fill_value=False)].index
    for i, day in enumerate(start):
        close = end[i] if i < len(end) else PRICE.index[-1]
        r = PRICE.loc[day:close] / PRICE[day] - 1
        yield dict(规则=name, 减仓日=day, 结束日=close, 已恢复=i < len(end),
                   减仓价=PRICE[day], 结束价=PRICE[close], 黄金涨跌=r.iloc[-1],
                   最高涨幅=r.max(), 最低涨幅=r.min(),
                   现金涨幅=1.02 ** ((close-day).days / 365.2425) - 1)


def save(rows, file):
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / (file + ".csv"), index=False, encoding="utf-8-sig")
    return frame


def main():
    scales = {k: factor(PRICE, *v) for k, v in RULES.items()}
    # 截断历史后，已产生的信号须一致。更改执行日收盘也不应影响当日信号。
    for k, v in RULES.items():
        for d in ["2022-06-01", "2025-10-09", "2026-07-01"]:
            sample = PRICE.loc[:d].copy()
            sample.iloc[-1] *= 2
            assert factor(sample, *v).equals(scales[k].loc[:d])
    save([e for k, s in scales.items() for e in episodes(k, s)], "episodes")
    save(pd.DataFrame(scales).assign(收盘=PRICE, 均线120=PRICE.rolling(120).mean(),
                                   均线200=PRICE.rolling(200).mean()).reset_index(), "signals")
    results, orders, windows, history = [], [], [], []
    dates = study.dates[61:]
    spans = [("前段", 61, study.dates.searchsorted("2025-01-01")),
             ("后段", study.dates.searchsorted("2025-01-01"), None),
             ("2026年", study.dates.searchsorted("2026-01-01"), None),
             ("截至2025年底", 61, study.dates.searchsorted("2026-01-01"))]
    for d in dates[~dates.to_period("M").duplicated()]:
        end = d.to_period("M") + 24
        if end > dates[-1].to_period("M"):
            break
        spans.append(("滚动", study.dates.get_loc(d), study.dates.searchsorted(end.start_time)))
    assert len(spans) == 37
    for k, scale in scales.items():
        for period, p in [("早期", PRICE.loc["2015":"2022-03"]),
                          ("近期", PRICE.loc["2022-04":]), ("全段", PRICE.loc["2015":])]:
            history.append(dict(区间=period, 规则=k, 开始=p.index[0], 结束=p.index[-1],
                                **standalone(p, scale)))
        for plan in PLANS:
            row, logs, _ = account(plan, k, scale)
            if k == BASE:
                ref = study.run(PLANS[plan][0], k, PLANS[plan][1])
                assert abs(ref["期末资产"] - row["期末资产"]) < .01
            results.append(row)
            orders.extend([(plan, *t[1:]) for t in logs])
            for period, start, stop in spans:
                windows.append(dict(区间=period, **account(plan, k, scale, start, stop)[0]))
    save(history, "history")
    save(pd.DataFrame(orders, columns=["方案","规则","交易日","代码","份额","收盘价","成本"]), "orders")
    df = save(results, "results")
    print(df[["方案","规则","期末资产","XIRR","最大回撤","黄金卖出笔数","黄金目标"]].round(5).to_string(index=False))
    x = save(windows, "windows")
    rows = []
    for plan in PLANS:
        w = x[(x.区间 == "滚动") & (x.方案 == plan)]
        for col in ["XIRR", "最大回撤"]:
            m = w.pivot(index="开始", columns="规则", values=col)
            for k in RULES:
                delta = m[k] - m[BASE]
                rows.append(dict(方案=plan, 指标=col, 规则=k, 改善=(delta>1e-8).sum(),
                                 持平=(delta.abs()<=1e-8).sum(), 变差=(delta< -1e-8).sum(),
                                 差值中位数=delta.median()))
    save(rows, "rolling")
    # 全部黄金目标变更顺延，季度和月度例行调仓仍按原日历进行。
    save([dict(额外延迟=lag, **account(plan,k,s.shift(lag,fill_value=1.))[0])
          for lag in [0, 1, 3, 5] for k,s in scales.items() for plan in PLANS], "delays")
    sensitivity()


def sensitivity():
    rows = []
    for kind, thresholds in [("stretch", [.10,.15,.20]), ("trend", [.01,.03,.05]),
                             ("drawdown", [.08,.10,.15])]:
        for length in [60,120,200]:
            for high in thresholds:
                for freq in ["月","日"]:
                    for remain in [.5, 2/3]:
                        scale = factor(PRICE, kind, length, high, freq, remain)
                        early = standalone(PRICE.loc["2015":"2022-03"], scale)
                        for plan in PLANS:
                            row = account(plan, kind, scale)[0]
                            rows.append(dict(天数=length, 阈值=high, 频率=freq,
                                             保留比例=remain, 早期黄金年化=early["年化"],
                                             早期黄金回撤=early["最大回撤"], **row))
    save(rows, "sensitivity")
    save([dict(利率=rate, **account(plan, k, factor(PRICE,*v), rate=rate)[0])
          for rate in [0., .02, .04] for k,v in RULES.items() for plan in PLANS], "cash_rates")


if __name__ == "__main__":
    main()
