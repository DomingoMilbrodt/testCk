"""收盘成交策略、定投和分批配置回测。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from etf_analyzer.analysis import (
    compute_drawdown_series,
    compute_return_metrics,
)
from etf_analyzer.data import MarketDataset


@dataclass
class BacktestResult:
    """单策略回测结果。"""

    name: str
    strategy_type: str
    description: str
    nav: pd.Series
    daily_returns: pd.Series
    drawdown: pd.Series
    metrics: dict[str, Any]
    total_turnover: float = 0.0
    total_fees: float = 0.0
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    extra: dict[str, Any] = field(default_factory=dict)


def _compute_xirr(cashflows: list[tuple[date, float]]) -> float | None:
    """对定投现金流（多笔流出，最后一次清算）用二分法求年化收益。"""
    if len(cashflows) < 2:
        return None
    amounts = [cf[1] for cf in cashflows]
    if not (any(a < 0 for a in amounts) and any(a > 0 for a in amounts)):
        return None

    t0 = cashflows[0][0]
    years = [(cf[0] - t0).days / 365.0 for cf in cashflows]

    def npv(rate: float) -> float:
        return sum(a / ((1.0 + rate) ** t) for a, t in zip(amounts, years))

    if years[-1] <= 0 or sum(a for a,t in zip(amounts, years) if t == years[-1]) <= 0:
        return None
    low, high = -.999999, 1.
    while npv(high) > 0 and high < 1e12:
        high *= 2
    if npv(low) < 0 or npv(high) > 0:
        return None
    for _ in range(100):
        mid = (low + high) / 2
        if npv(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _rebalance_dates(
    index: pd.DatetimeIndex,
    freq: Literal["none", "weekly", "monthly", "quarterly"],
) -> set[pd.Timestamp]:
    if len(index) == 0 or freq == "none":
        return set()
    dates: set[pd.Timestamp] = set()
    prev_key: tuple[int, int] | None = None
    for dt in index:
        if freq == "weekly":
            iso = dt.isocalendar()
            key = (int(iso.year), int(iso.week))
        elif freq == "monthly":
            key = (dt.year, dt.month)
        elif freq == "quarterly":
            key = (dt.year, (dt.month - 1) // 3 + 1)
        else:
            raise ValueError(f"不支持的再平衡频率: {freq!r}")
        if key != prev_key:
            dates.add(dt)
            prev_key = key
    return dates


def simulate_targets(
    prices: pd.DataFrame, targets: pd.DataFrame, *, name: str, strategy_type: str,
    fee_rate: float, risk_free_rate: float, cash_annual_rate: float = 0.,
    extra: dict | None = None,
) -> BacktestResult:
    """目标行只在成交日出现，行内权重由前一日或更早的数据确定。"""
    if not len(targets) or len(prices) < 2 or prices.index[0] != targets.index[0]:
        raise ValueError(f"{name} 有效交易日不足，或首日缺少目标")
    if not prices.columns.equals(targets.columns) or not targets.index.isin(prices.index).all():
        raise ValueError("行情和指令未对齐")
    if targets.isna().any().any() or (targets < 0).any().any() or (targets.sum(axis=1) > 1.000001).any():
        raise ValueError("目标须非负且不能加杠杆")
    if prices.isna().any().any() or (prices <= 0).any().any() or not 0 <= fee_rate < .5:
        raise ValueError("行情或费率无效")
    gross = prices.pct_change(fill_method=None).fillna(0).to_numpy() + 1
    orders = {dt: row for dt, row in zip(targets.index, targets.to_numpy())}
    assets = np.zeros(prices.shape[1])
    cash = 1.
    values, logs = [], []
    turnover_sum = fees = 0.
    for i, dt in enumerate(prices.index):
        # 先结算原持仓的完整收盘到收盘收益，再执行预先确定的目标。
        if i:
            assets *= gross[i]
            cash *= (1 + cash_annual_rate) ** ((dt - prices.index[i-1]).days / 365.2425)
        if dt in orders:
            w = orders[dt]
            wealth = cash + assets.sum()
            turnover = float(np.abs(w - assets / wealth).sum())
            if turnover > 1e-10:
                fee = turnover * fee_rate
                fees += fee
                turnover_sum += turnover
                assets = wealth * (1 - fee) * w
                cash = wealth * (1 - fee) * max(0., 1.-w.sum())
                logs.append(dict(date=str(dt.date()), turnover=turnover, fee=fee,
                                 selected=",".join(map(str, prices.columns[w > 0])) or "CASH",
                                 weights=dict(zip(prices.columns, w))))
        values.append(assets.sum() + cash)
    nav = pd.Series(values, index=prices.index, name=name)
    return BacktestResult(
        name, strategy_type, "收盘调仓，次日起新持仓承担收益", nav,
        nav / nav.shift(fill_value=1.) - 1, compute_drawdown_series(nav, initial=1.),
        compute_return_metrics(nav, initial=1., risk_free_rate=risk_free_rate),
        turnover_sum, fees, pd.DataFrame(logs), extra or {},
    )


def backtest_buy_and_hold(price: pd.Series, *, name: str, fee_rate: float = .0005,
                          risk_free_rate: float = .02) -> BacktestResult:
    p = price.dropna().to_frame()
    return simulate_targets(p, pd.DataFrame(1., index=p.index[:1], columns=p.columns),
                            name=name, strategy_type="buy_and_hold",
                            fee_rate=fee_rate, risk_free_rate=risk_free_rate)


def backtest_rebalanced_portfolio(close_df: pd.DataFrame, weights: dict[str, float], *,
                                  name: str, rebalance: str = "quarterly",
                                  fee_rate: float = .0005, risk_free_rate: float = .02) -> BacktestResult:
    w = pd.Series(weights, dtype=float)
    if not w.index.isin(close_df.columns).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("组合权重无效或标的缺失")
    w /= w.sum()
    p = close_df[w.index].dropna()
    dates = sorted(_rebalance_dates(p.index, rebalance).union(p.index[:1]))
    return simulate_targets(p, pd.DataFrame([w] * len(dates), index=dates), name=name,
                            strategy_type="rebalanced_portfolio", fee_rate=fee_rate,
                            risk_free_rate=risk_free_rate, extra={"weights": w.to_dict()})


def flow_nav(wealth: pd.Series, deposits: pd.Series) -> pd.Series:
    """收盘入金，按 (期末市值 - 当日净入金) / 前日市值 链接，首日以初始本金为基准。"""
    previous = wealth.shift(fill_value=0.)
    before_fees = previous + deposits
    # 市场变动先于入金。以旧份额计量当日总盈亏，首日以初始本金为分母。
    base = previous.where(previous > 0, before_fees)
    if (base <= 0).any():
        raise ValueError("账户本金须为正")
    return (1 + (wealth - before_fees) / base).cumprod()


def backtest_dca(
    price: pd.Series,
    *,
    name: str,
    amount_per_period: float = 1000.0,
    freq: Literal["monthly", "weekly"] = "monthly",
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """定期定额定投回测（每期首个交易日按收盘价定额买入，计算累计收益与精确 XIRR）。"""
    clean = price.dropna()
    if len(clean) < 2:
        raise ValueError(f"{name}: 有效交易日不足 2 天，无法定投回测")

    invest_dates = _rebalance_dates(clean.index, freq)
    shares = 0.0
    total_invested = 0.0
    total_fees = 0.0
    cashflows: list[tuple[date, float]] = []
    trade_logs: list[dict[str, Any]] = []

    values = np.zeros(len(clean), dtype=float)
    invested_arr = np.zeros(len(clean), dtype=float)

    for i, (dt, px) in enumerate(clean.items()):
        px_val = float(px)
        if dt in invest_dates and px_val > 0:
            fee = amount_per_period * fee_rate
            net_cash = amount_per_period - fee
            bought = net_cash / px_val
            shares += bought
            total_invested += amount_per_period
            total_fees += fee
            cashflows.append((dt.date(), -amount_per_period))
            trade_logs.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "price": round(px_val, 4),
                    "amount": amount_per_period,
                    "shares": round(bought, 4),
                    "fee": round(fee, 4),
                }
            )
        values[i] = shares * px_val
        invested_arr[i] = total_invested

    final_value = float(values[-1])
    cashflows.append((clean.index[-1].date(), final_value))
    xirr = _compute_xirr(cashflows)

    deposits = pd.Series(invested_arr, index=clean.index).diff().fillna(amount_per_period)
    multiple = flow_nav(pd.Series(values, index=clean.index, name=name), deposits)
    dd = compute_drawdown_series(multiple, initial=1.)
    base_metrics = compute_return_metrics(multiple, initial=1., risk_free_rate=risk_free_rate)
    base_metrics["twr_total_return"] = base_metrics["total_return"]
    base_metrics["total_return"] = (
        (final_value - total_invested) / total_invested if total_invested > 0 else np.nan
    )
    base_metrics["xirr"] = xirr

    return BacktestResult(
        name=name,
        strategy_type="dca",
        description=f"每{('月' if freq == 'monthly' else '周')}定投 ¥{amount_per_period:,.0f}",
        nav=multiple,
        daily_returns=multiple / multiple.shift(fill_value=1.) - 1.,
        drawdown=dd,
        metrics=base_metrics,
        total_turnover=float(len(trade_logs)),
        total_fees=total_fees,
        trades=pd.DataFrame(trade_logs),
        extra={
            "total_invested": total_invested,
            "final_value": final_value,
            "total_profit": final_value - total_invested,
            "dca_return": (final_value - total_invested) / total_invested if total_invested > 0 else 0.0,
            "xirr": xirr,
            "periods": len(trade_logs),
        },
    )


def backtest_momentum_rotation(
    close_df: pd.DataFrame, *, name: str = "宽基-红利动量轮动", lookback: int = 20,
    top_k: int = 2, rebalance: str = "monthly", trend_ma: int | None = 60,
    cash_annual_rate: float = .015, fee_rate: float = .0005, risk_free_rate: float = .02,
    start_idx: int = 0,
) -> BacktestResult:
    p = close_df.sort_index().dropna()
    start = max(start_idx, lookback + 1, trend_ma or 0)
    if top_k < 1 or lookback < 1 or len(p) <= start + 1:
        raise ValueError("动量窗口、候选数或样本长度不合要求")
    score = p.pct_change(lookback, fill_method=None).shift(1)
    if trend_ma:
        score = score.where(p.shift() > p.rolling(trend_ma).mean().shift())
    p = p.iloc[start:]
    dates = sorted(_rebalance_dates(p.index, rebalance).union(p.index[:1]))
    picks = score.loc[dates].rank(axis=1, method="first", ascending=False) <= top_k
    targets = picks.div(picks.sum(axis=1).clip(lower=1), axis=0)
    return simulate_targets(p, targets, name=name, strategy_type="momentum_rotation",
                            fee_rate=fee_rate, risk_free_rate=risk_free_rate,
                            cash_annual_rate=cash_annual_rate,
                            extra=dict(lookback=lookback, top_k=top_k, rebalance=rebalance, trend_ma=trend_ma))


def backtest_ma_trend(price: pd.Series, *, name: str, fast_window: int = 20,
                      slow_window: int = 60, cash_annual_rate: float = .015,
                      fee_rate: float = .0005, risk_free_rate: float = .02,
                      start_idx: int = 0) -> BacktestResult:
    p = price.dropna()
    if not 0 < fast_window < slow_window:
        raise ValueError("均线窗口无效")
    signal = p.rolling(fast_window).mean() > p.rolling(slow_window).mean()
    w = signal.shift(1).iloc[max(start_idx, slow_window):].astype(float)
    return simulate_targets(p.loc[w.index].to_frame(), w.to_frame(), name=name, strategy_type="ma_trend",
                            fee_rate=fee_rate, risk_free_rate=risk_free_rate,
                            cash_annual_rate=cash_annual_rate,
                            extra=dict(in_market_ratio=w.mean(), fast_window=fast_window, slow_window=slow_window))


def backtest_risk_parity(close_df: pd.DataFrame, codes: list[str], *, name: str,
                         vol_window: int = 60, rebalance: str = "quarterly", fee_rate: float = .0005,
                         risk_free_rate: float = .02, start_idx: int = 0) -> BacktestResult:
    """保留原函数名。按波动率倒数配置，不求解协方差矩阵的等风险贡献。"""
    if len(codes) < 2 or vol_window < 2:
        raise ValueError("倒波动率策略至少需要两只标的和两期收益")
    p = close_df[codes].dropna()
    vol = p.pct_change(fill_method=None).rolling(vol_window).std().shift()
    p = p.iloc[max(start_idx, vol_window + 1):]
    inv = 1. / vol.loc[sorted(_rebalance_dates(p.index, rebalance).union(p.index[:1]))].clip(lower=1e-8)
    return simulate_targets(p, inv.div(inv.sum(axis=1), axis=0), name=name,
                            strategy_type="risk_parity", fee_rate=fee_rate, risk_free_rate=risk_free_rate,
                            extra=dict(codes=codes, vol_window=vol_window, rebalance=rebalance))


def backtest_hybrid_plan(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    name: str = "折中建仓+季度再平衡",
    initial_capital: float = 100_000.0,
    base_ratio: float = 0.50,
    dip_levels: tuple[float, float] = (-0.08, -0.15),
    timeout_days: tuple[int, int] = (126, 252),
    monthly_dca: float = 0.0,
    cash_annual_rate: float = 0.02,
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """折中建仓策略回测：首日建 base_ratio 底仓，剩余资金按回调两档或时间兜底补齐，叠加季度再平衡与可选月定投。"""
    if initial_capital <= 0 or monthly_dca < 0 or not 0 <= base_ratio <= 1 or not set(weights) <= set(close_df):
        raise ValueError("本金、定投金额、底仓比例或标的无效")
    codes = [c for c in weights if c in close_df.columns and weights[c] > 0]
    if not codes:
        raise ValueError(f"{name}: 无有效标的列")
    sub = close_df[codes].dropna(how="any")
    if len(sub) < 2:
        raise ValueError(f"{name}: 共同交易日不足 2 天")

    target_w = np.array([weights[c] for c in codes], dtype=float)
    target_w /= target_w.sum()

    rets = sub.pct_change().fillna(0.0).to_numpy(dtype=float)
    ref_nav = pd.Series(np.cumprod(1.0 + rets @ target_w), index=sub.index)
    ref_dd_52w = (
        ref_nav / ref_nav.rolling(252, min_periods=20).max() - 1.0
    ).shift(1).to_numpy(dtype=float)

    rebal_q = _rebalance_dates(sub.index, "quarterly")
    rebal_m = _rebalance_dates(sub.index, "monthly")

    cash = initial_capital
    holdings = np.zeros(len(codes), dtype=float)
    total_invested = initial_capital
    cashflows: list[tuple[date, float]] = [(sub.index[0].date(), -initial_capital)]
    dip1_done = False
    dip2_done = False
    total_turnover = 0.0
    total_fees = 0.0

    deposits = np.zeros(len(sub))
    deposits[0] = initial_capital
    wealth_vals = np.zeros(len(sub), dtype=float)

    def _buy(amount: float) -> None:
        nonlocal cash, holdings, total_turnover, total_fees
        amt = min(amount, cash)
        if amt <= 1e-6:
            return
        cash -= amt
        fee = amt * fee_rate
        total_fees += fee
        total_turnover += amt / initial_capital
        holdings += (amt - fee) * target_w

    for i, dt in enumerate(sub.index):
        if i > 0:
            cash *= (1.0 + cash_annual_rate) ** ((dt - sub.index[i-1]).days/365.2425)
            holdings *= 1.0 + rets[i]

        if i == 0:
            _buy(cash * base_ratio)
        else:
            prev_dd = ref_dd_52w[i] if np.isfinite(ref_dd_52w[i]) else 0.0
            if not dip1_done and (prev_dd <= dip_levels[0] or i == timeout_days[0]):
                _buy(cash * 0.5)
                dip1_done = True
            if not dip2_done and (prev_dd <= dip_levels[1] or i == timeout_days[1]):
                _buy(cash)
                dip2_done = True

        if monthly_dca > 0 and i > 0 and dt in rebal_m:
            deposits[i] = monthly_dca
            total_turnover += monthly_dca / initial_capital
            total_invested += monthly_dca
            cashflows.append((dt.date(), -monthly_dca))
            fee = monthly_dca * fee_rate
            total_fees += fee
            net = monthly_dca - fee
            eq_tot = float(holdings.sum()) + net
            deficit = np.maximum(eq_tot * target_w - holdings, 0.0)
            if deficit.sum() > 0:
                holdings += net * (deficit / deficit.sum())
            else:
                holdings += net * target_w

        if i > 0 and dt in rebal_q:
            eq_tot = float(holdings.sum())
            if eq_tot > 1e-6:
                desired = eq_tot * target_w
                to_amt = float(np.abs(desired - holdings).sum())
                if to_amt / eq_tot > 0.005:
                    fee = to_amt * fee_rate
                    total_fees += fee
                    total_turnover += to_amt / initial_capital
                    holdings = (eq_tot - fee) * target_w

        wealth_vals[i] = cash + float(holdings.sum())

    final_wealth = float(wealth_vals[-1])
    cashflows.append((sub.index[-1].date(), final_wealth))
    xirr = _compute_xirr(cashflows)

    nav_s = flow_nav(pd.Series(wealth_vals, index=sub.index, name=name), pd.Series(deposits, index=sub.index))
    daily_returns = nav_s / nav_s.shift(fill_value=1.) - 1
    dd = compute_drawdown_series(nav_s, initial=1.)
    metrics = compute_return_metrics(nav_s, initial=1., risk_free_rate=risk_free_rate)
    metrics["xirr"] = xirr

    return BacktestResult(
        name=name,
        strategy_type="hybrid_plan",
        description=f"{int(base_ratio*100)}%底仓+回调/时间兜底分批补仓+季度再平衡",
        nav=nav_s,
        daily_returns=daily_returns,
        drawdown=dd,
        metrics=metrics,
        total_turnover=total_turnover,
        total_fees=total_fees,
        extra={
            "total_invested": total_invested,
            "final_wealth": final_wealth,
            "total_profit": final_wealth - total_invested,
            "xirr": xirr,
        },
    )


PLANS = {
    "A 50纳指+50红利低波": {"513100.SH": .50, "512890.SH": .50},
    "B 35纳指+35红利低波+30黄金": {"513100.SH": .35, "512890.SH": .35, "518880.SH": .30},
    "C 35标普+35红利低波+30黄金": {"513500.SH": .35, "512890.SH": .35, "518880.SH": .30},
}


def run_default_backtests(
    dataset: MarketDataset,
    *,
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
    dca_amount: float = 1000.0,
) -> tuple[dict[str, BacktestResult], pd.DataFrame, pd.DataFrame]:
    """运行全套宽基/红利/跨市场对比回测，返回 (结果字典, 策略汇总表, 定投汇总表)。"""
    from etf_analyzer.universe import CATEGORY_LABELS

    history = dataset.close.dropna()
    if len(history) < 2:
        raise ValueError("共同交易日不足")
    domestic = [e.thscode for e in dataset.etfs if e.category in ("broad","dividend")]
    broad = [e.thscode for e in dataset.etfs if e.category == "broad"]
    dividend = [c for c in domestic if c not in broad]
    start = 61 if len(history) >= 63 else 0
    close = history.iloc[start:]
    results = {}
    kwargs = dict(fee_rate=fee_rate, risk_free_rate=risk_free_rate)

    def add(result):
        results[result.name] = result

    def fixed(label, weights):
        add(backtest_rebalanced_portfolio(close, weights, name=label, **kwargs))

    for c, label in [("510300.SH","沪深300ETF"), ("512890.SH","红利低波ETF")]:
        if c in close:
            add(backtest_buy_and_hold(close[c], name=label+"买入持有", **kwargs))
            if start:
                add(backtest_ma_trend(history[c], name=label+"双均线择时(20/60)", start_idx=start, **kwargs))
    for group, label in [(broad,"宽基"), (dividend,"红利")]:
        if group:
            fixed(label+"ETF等权(季度再平衡)", dict.fromkeys(group, 1.))
    if broad and dividend:
        fixed("宽基50%+红利50%(季度再平衡)",
              dict.fromkeys(broad,.5/len(broad)) | dict.fromkeys(dividend,.5/len(dividend)))
    if {"510300.SH","512890.SH"} <= set(close):
        fixed("沪深300+红利低波(50/50季调)", {"510300.SH": .5, "512890.SH": .5})
    if start and {"588000.SH","512890.SH"} <= set(close):
        add(backtest_risk_parity(history, ["512890.SH","588000.SH"],
                                 name="红利低波+科创50倒波动率(60d季调)", **kwargs))
    for label, weights in PLANS.items():
        if weights.keys() <= set(close.columns):
            fixed(label, weights)
            if start and label.startswith("B"):
                add(backtest_risk_parity(history, list(weights), name="纳指+红利低波+黄金倒波动率(60d季调)", **kwargs))
    if start and len(domestic) >= 2:
        for ma, label in [(None,"宽基-红利月度动量轮动(Top2)"), (60,"宽基-红利动量轮动+MA60风控")]:
            add(backtest_momentum_rotation(history[domestic], name=label, trend_ma=ma, start_idx=start, **kwargs))
    if not results:
        fixed("所选标的等权(季度再平衡)", dict.fromkeys(close.columns, 1.))

    # 汇总非 DCA 净值策略表
    summary_rows: list[dict[str, Any]] = []
    for res in results.values():
        summary_rows.append(
            {
                "strategy": res.name,
                "type": res.strategy_type,
                "start_date": res.metrics.get("start_date"),
                "end_date": res.metrics.get("end_date"),
                "total_return": res.metrics.get("total_return"),
                "cagr": res.metrics.get("cagr"),
                "ann_volatility": res.metrics.get("ann_volatility"),
                "sharpe": res.metrics.get("sharpe"),
                "sortino": res.metrics.get("sortino"),
                "max_drawdown": res.metrics.get("max_drawdown"),
                "calmar": res.metrics.get("calmar"),
                "total_turnover": res.total_turnover,
                "total_fees": res.total_fees,
            }
        )
    strategy_summary = pd.DataFrame(summary_rows)

    # 5. 全标的月度定投对比
    dca_rows: list[dict[str, Any]] = []
    for etf in dataset.etfs:
        if etf.thscode not in close.columns:
            continue
        series = dataset.close[etf.thscode].dropna()
        if len(series) < 2:
            continue
        dca_res = backtest_dca(
            series,
            name=f"{etf.short_name}({etf.thscode})月定投",
            amount_per_period=dca_amount,
            freq="monthly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
        dca_rows.append(
            {
                "thscode": etf.thscode,
                "short_name": etf.short_name,
                "category": CATEGORY_LABELS[etf.category],
                "periods": dca_res.extra["periods"],
                "total_invested": dca_res.extra["total_invested"],
                "final_value": dca_res.extra["final_value"],
                "total_profit": dca_res.extra["total_profit"],
                "dca_return": dca_res.extra["dca_return"],
                "xirr": dca_res.extra["xirr"],
                "max_drawdown": dca_res.metrics.get("max_drawdown"),
            }
        )
    dca_summary = pd.DataFrame(dca_rows)

    return results, strategy_summary, dca_summary
