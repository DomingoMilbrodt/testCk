"""整手、现金及逐笔成本的场内模拟。输入必须是可交易价格，不能传净值指数。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from etf_analyzer.analysis import compute_return_metrics
from etf_analyzer.backtest import _compute_xirr, _rebalance_dates, flow_nav


@dataclass(frozen=True)
class Costs:
    commission: float = .0003
    minimum: float = 5.
    slippage: float = .0002
    lot: int = 100

    def charge(self, value):
        if not value:
            return 0.
        return max(self.minimum, self.commission * value) + self.slippage * value


def execute(prices: pd.DataFrame, weights: dict[str, float], *, mode="hybrid",
            initial=100_000., monthly=3_000., costs=Costs(), band=.05,
            premium=None, premium_limit=None, cash_rate=.02):
    """按期末市值计价。premium 必须为按信息可得日期索引的小数溢价表。"""
    if mode not in {"full", "hybrid", "12m", "inverse"}:
        raise ValueError("未知模式")
    if initial <= 0 or monthly < 0 or costs.lot < 1 or min(costs.commission, costs.minimum, costs.slippage, band) < 0:
        raise ValueError("本金、费率或手数无效")
    if premium_limit is not None and premium is None:
        raise ValueError("溢价过滤需要历史溢价，不能假定为零")
    p = prices[list(weights)]
    if p.empty or p.isna().any().any() or (p <= 0).any().any() or not p.index.is_monotonic_increasing:
        raise ValueError("需要对齐后的正价格")
    w = np.array(list(weights.values()), dtype=float)
    if (w < 0).any() or not np.isclose(w.sum(), 1.):
        raise ValueError("权重应非负且合计为 1")
    ret = p.pct_change(fill_method=None)
    vol = ret.rolling(60).std().shift(1)
    ref = (1. + ret.fillna(0.) @ w).cumprod()
    dd = (ref / ref.rolling(252, min_periods=20).max() - 1).shift(1)
    # 各组统一留 61 日用于波动率和回撤预热
    dates = p.index[61:]
    if len(dates) < 2:
        raise ValueError("样本不足")
    schedule = _rebalance_dates(dates, "monthly")
    quarter = _rebalance_dates(dates, "quarterly")
    if premium_limit is not None:
        known = premium.reindex(index=p.index, columns=p.columns).shift()
    reserve, cash = initial, 0.
    qty = np.zeros(len(w), dtype=int)
    values, flows, orders = [], [], []
    levels = [(-.08, 126), (-.15, 252)]
    installments = 12
    for i, dt in enumerate(dates):
        px = p.loc[dt].to_numpy()
        if i:
            growth = (1+cash_rate)**((dt-dates[i-1]).days/365.2425)
            cash *= growth
            reserve *= growth
        deposit = monthly if i and dt in schedule else 0.
        flows.append(deposit if i else initial)
        cash += deposit
        release = 0.
        if mode in ("full","inverse") and not i:
            release = reserve
        elif mode == "hybrid":
            if not i:
                release = reserve/2
            else:
                while levels and (i >= levels[0][1] or dd.at[dt] <= levels[0][0]):
                    release += (reserve-release)/len(levels)
                    levels.pop(0)
        elif mode == "12m" and dt in schedule and installments:
            release = reserve / installments
            installments -= 1
        reserve -= release
        cash += release
        if mode == "inverse" and dt in quarter:
            inv = 1 / vol.loc[dt].clip(lower=1e-8).to_numpy()
            w = inv / inv.sum()
        if release or dt in schedule:
            prior = p.iloc[60+i].to_numpy()
            budget = qty @ prior + cash
            target = w * budget
            gap = target - qty * prior
            # 季度偏离超过阈值才卖出，其余时间只用新增资金补低配。
            sell = dt in quarter and (mode == "inverse" or np.max(np.abs(gap)) >= band * budget)
            for j in np.argsort(gap) if sell else []:
                units = int(max(-gap[j], 0.) / prior[j] // costs.lot) * costs.lot
                if units:
                    value = units * px[j]
                    fee = costs.charge(value)
                    if fee >= value:
                        continue
                    qty[j] -= units
                    cash += value-fee
                    orders.append((dt,p.columns[j],-units,px[j],fee))
            for j in np.argsort(-gap):
                code = p.columns[j]
                if premium_limit is not None and code in {"513100.SH","513500.SH","159941.SZ"}:
                    prem = known.at[dt,code]
                    if pd.isna(prem) or prem > premium_limit:
                        continue
                units = int(max(0., min(cash, gap[j])) / prior[j] // costs.lot) * costs.lot
                while units and units*px[j]+costs.charge(units*px[j]) > cash:
                    units -= costs.lot
                if units:
                    value = units * px[j]
                    fee = costs.charge(value)
                    cash -= value+fee
                    qty[j] += units
                    orders.append((dt,code,units,px[j],fee))
        if cash < -1e-6 or reserve < -1e-6 or (qty < 0).any():
            raise ArithmeticError("账户透支")
        values.append(reserve+cash+qty@px)
    wealth = pd.Series(values, index=dates)
    nav = flow_nav(wealth, pd.Series(flows,index=dates))
    metrics = compute_return_metrics(nav, initial=1.)
    cfs = [(d.date(), -v) for d,v in zip(dates,flows) if v] + [(dates[-1].date(),values[-1])]
    trades = pd.DataFrame(orders, columns=["date","code","units","price","cost"])
    return dict(start=metrics["start_date"], end=metrics["end_date"], invested=sum(flows),
                value=values[-1], xirr=_compute_xirr(cfs), mdd=metrics["max_drawdown"],
                fees=trades.cost.sum(), trades=len(trades), cash=reserve+cash), trades
