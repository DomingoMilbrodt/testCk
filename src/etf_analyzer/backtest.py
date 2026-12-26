"""A股宽基 ETF 与红利 ETF 历史行情回测引擎（严格零未来函数）。

支持五类代表性策略：
1. 买入持有 (Buy & Hold)
2. 宽基+红利固定比例再平衡组合 (Core-Satellite / Barbell Rebalancing)
3. 定期定额定投 (DCA — 含精确 XIRR 计算)
4. 宽基-红利动量轮动策略 (Momentum Rotation + 可选均线风控滤波)
5. 双均线趋势择时策略 (MA Trend Following)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from etf_analyzer.analysis import (
    TRADING_DAYS_PER_YEAR,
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
    """使用牛顿-拉夫逊法计算不规则现金流年化收益率 (XIRR)。"""
    if len(cashflows) < 2:
        return None
    amounts = [cf[1] for cf in cashflows]
    if not (any(a < 0 for a in amounts) and any(a > 0 for a in amounts)):
        return None

    t0 = cashflows[0][0]
    years = [(cf[0] - t0).days / 365.0 for cf in cashflows]

    def npv(rate: float) -> float:
        return sum(a / ((1.0 + rate) ** t) for a, t in zip(amounts, years))

    def d_npv(rate: float) -> float:
        return sum(
            -t * a / ((1.0 + rate) ** (t + 1.0))
            for a, t in zip(amounts, years)
            if t > 0
        )

    rate = 0.08
    for _ in range(100):
        if rate <= -0.9999:
            rate = -0.99
        val = npv(rate)
        deriv = d_npv(rate)
        if abs(val) < 1e-9:
            return float(rate)
        if abs(deriv) < 1e-12:
            break
        step = val / deriv
        rate -= step
        if abs(step) < 1e-9:
            return float(rate)
    return float(rate) if -0.99 < rate < 10.0 else None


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


def backtest_buy_and_hold(
    price: pd.Series,
    *,
    name: str,
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """单只 ETF 买入持有回测（首日建仓扣除一次单边交易成本）。"""
    clean = price.dropna()
    if len(clean) < 2:
        raise ValueError(f"{name}: 有效交易日不足 2 天，无法回测")
    nav = (clean / clean.iloc[0]) * (1.0 - fee_rate)
    nav.iloc[0] = 1.0 - fee_rate
    rets = nav.pct_change().fillna(0.0)
    dd = compute_drawdown_series(nav)
    metrics = compute_return_metrics(nav, risk_free_rate=risk_free_rate)
    return BacktestResult(
        name=name,
        strategy_type="buy_and_hold",
        description=f"全仓买入并持有 {name}（单边费率 {fee_rate * 1e4:.1f} bps）",
        nav=nav,
        daily_returns=rets,
        drawdown=dd,
        metrics=metrics,
        total_turnover=1.0,
        total_fees=fee_rate,
    )


def backtest_rebalanced_portfolio(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    name: str,
    rebalance: Literal["none", "weekly", "monthly", "quarterly"] = "quarterly",
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """固定目标权重组合再平衡回测（仅使用共同有效交易日，精确扣减换手成本）。"""
    codes = [c for c in weights if c in close_df.columns and weights[c] > 0]
    if not codes:
        raise ValueError(f"{name}: 无有效标的列可用于构建组合")

    sub = close_df[codes].dropna(how="any")
    if len(sub) < 2:
        raise ValueError(f"{name}: 共同交易日不足 2 天")

    raw_w = np.array([weights[c] for c in codes], dtype=float)
    target_w = raw_w / raw_w.sum()

    rets_df = sub.pct_change().fillna(0.0)
    rebal_set = _rebalance_dates(sub.index, rebalance)

    nav_values = np.zeros(len(sub), dtype=float)
    current_w = target_w.copy()
    nav = 1.0 - fee_rate  # 初始建仓成本
    total_turnover = 1.0
    total_fees = fee_rate
    nav_values[0] = nav
    trade_logs: list[dict[str, Any]] = [
        {
            "date": sub.index[0].strftime("%Y-%m-%d"),
            "action": "INIT",
            "turnover": 1.0,
            "fee": fee_rate,
        }
    ]

    for i in range(1, len(sub)):
        dt = sub.index[i]
        day_r = rets_df.iloc[i].to_numpy(dtype=float)

        # 按当日涨跌幅计算组合净值与漂移后权重
        port_ret = float(np.dot(current_w, day_r))
        nav *= 1.0 + port_ret
        drifted = current_w * (1.0 + day_r)
        drifted_sum = float(drifted.sum())
        if drifted_sum > 0:
            current_w = drifted / drifted_sum

        # 到再平衡日时于收盘调回目标权重（不影响当日收益，只影响次日起权重）
        if dt in rebal_set:
            turnover = float(np.abs(target_w - current_w).sum())
            if turnover > 1e-6:
                fee = turnover * fee_rate
                nav *= 1.0 - fee
                total_turnover += turnover
                total_fees += fee
                current_w = target_w.copy()
                trade_logs.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "action": "REBALANCE",
                        "turnover": round(turnover, 6),
                        "fee": round(fee, 6),
                    }
                )
        nav_values[i] = nav

    nav_series = pd.Series(nav_values, index=sub.index, name=name)
    daily_returns = nav_series.pct_change().fillna(0.0)
    dd = compute_drawdown_series(nav_series)
    metrics = compute_return_metrics(nav_series, risk_free_rate=risk_free_rate)

    return BacktestResult(
        name=name,
        strategy_type="rebalanced_portfolio",
        description=f"目标权重再平衡组合（频率: {rebalance}，单边费率 {fee_rate * 1e4:.1f} bps）",
        nav=nav_series,
        daily_returns=daily_returns,
        drawdown=dd,
        metrics=metrics,
        total_turnover=total_turnover,
        total_fees=total_fees,
        trades=pd.DataFrame(trade_logs),
        extra={"weights": {c: float(w) for c, w in zip(codes, target_w)}},
    )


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

    # 净值比曲线 = 市值 / 累计投入本金（用于观察定投盈利倍数与最大回撤）
    multiple = pd.Series(
        np.where(invested_arr > 0, values / invested_arr, 1.0),
        index=clean.index,
        name=name,
    )
    dd = compute_drawdown_series(multiple)
    base_metrics = compute_return_metrics(multiple, risk_free_rate=risk_free_rate)
    base_metrics["total_return"] = (
        (final_value - total_invested) / total_invested if total_invested > 0 else np.nan
    )
    base_metrics["xirr"] = xirr

    return BacktestResult(
        name=name,
        strategy_type="dca",
        description=f"每{('月' if freq == 'monthly' else '周')}定投 ¥{amount_per_period:,.0f}",
        nav=multiple,
        daily_returns=multiple.pct_change().fillna(0.0),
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
    close_df: pd.DataFrame,
    *,
    name: str = "宽基-红利动量轮动",
    lookback: int = 20,
    top_k: int = 2,
    rebalance: Literal["weekly", "monthly"] = "monthly",
    trend_ma: int | None = 60,
    cash_annual_rate: float = 0.015,
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """动量轮动策略回测（严格使用 t-1 日收盘数据生成 t 日权重，杜绝未来函数）。

    规则：
    - 在每个调仓日 t，基于截至 t-1 日收盘的近 lookback 日累计涨幅对候选 ETF 排序；
    - 若开启 trend_ma，则仅保留 t-1 日收盘价高于其 trend_ma 日均线的标的；
    - 选出得分最高的前 top_k 只标的等权持有；若无标的满足条件则空仓持有现金（享货币基金参考年化收益）。
    """
    if close_df.empty or len(close_df) <= max(lookback, trend_ma or 0) + 2:
        raise ValueError(f"{name}: 历史数据长度不足以运行动量轮动回测")

    sub = close_df.sort_index()
    codes = list(sub.columns)
    daily_rets = sub.pct_change(fill_method=None)
    # 严格 shift(1) 确保 t 日决策只看到 t-1 日及之前的收盘价
    mom_signal = (sub / sub.shift(lookback) - 1.0).shift(1)
    if trend_ma is not None and trend_ma > 0:
        ma_signal = sub.rolling(trend_ma, min_periods=trend_ma).mean().shift(1)
        prev_close = sub.shift(1)
        trend_ok = prev_close > ma_signal
    else:
        trend_ok = pd.DataFrame(True, index=sub.index, columns=codes)

    rebal_set = _rebalance_dates(sub.index, rebalance)
    warmup = max(lookback, trend_ma or 0) + 1
    daily_cash_ret = (1.0 + cash_annual_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0

    weights = np.zeros(len(codes), dtype=float)
    cash_weight = 1.0
    nav = 1.0
    nav_list: list[float] = []
    dates_used: list[pd.Timestamp] = []
    total_turnover = 0.0
    total_fees = 0.0
    trade_logs: list[dict[str, Any]] = []

    for i in range(warmup, len(sub)):
        dt = sub.index[i]
        # 1. 若当日为调仓日，依据 t-1 收盘信号调整当日开盘/期初持仓权重
        if dt in rebal_set or i == warmup:
            scores = mom_signal.iloc[i]
            ok_row = trend_ok.iloc[i]
            candidates = [
                (code, float(scores[code]))
                for code in codes
                if pd.notna(scores[code]) and bool(ok_row[code]) and pd.notna(daily_rets.iloc[i][code])
            ]
            candidates.sort(key=lambda x: x[1], reverse=True)
            selected = [c for c, _ in candidates[:top_k]]

            new_weights = np.zeros(len(codes), dtype=float)
            if selected:
                w = 1.0 / len(selected)
                for code in selected:
                    new_weights[codes.index(code)] = w
                new_cash = 0.0
            else:
                new_cash = 1.0

            turnover = float(np.abs(new_weights - weights).sum())
            if turnover > 1e-6:
                fee = turnover * fee_rate
                nav *= 1.0 - fee
                total_turnover += turnover
                total_fees += fee
                trade_logs.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "selected": ",".join(selected) if selected else "CASH",
                        "turnover": round(turnover, 4),
                        "fee": round(fee, 6),
                    }
                )
            weights = new_weights
            cash_weight = new_cash

        # 2. 按当日真实涨跌幅结算收益并更新漂移权重
        day_r = daily_rets.iloc[i].fillna(0.0).to_numpy(dtype=float)
        port_ret = float(np.dot(weights, day_r)) + cash_weight * daily_cash_ret
        nav *= 1.0 + port_ret

        drifted = weights * (1.0 + day_r)
        drifted_cash = cash_weight * (1.0 + daily_cash_ret)
        total_w = float(drifted.sum()) + drifted_cash
        if total_w > 0:
            weights = drifted / total_w
            cash_weight = drifted_cash / total_w

        nav_list.append(nav)
        dates_used.append(dt)

    nav_series = pd.Series(nav_list, index=pd.DatetimeIndex(dates_used), name=name)
    nav_series = nav_series / nav_series.iloc[0]
    strat_rets = nav_series.pct_change().fillna(0.0)
    dd = compute_drawdown_series(nav_series)
    metrics = compute_return_metrics(nav_series, risk_free_rate=risk_free_rate)

    return BacktestResult(
        name=name,
        strategy_type="momentum_rotation",
        description=(
            f"近 {lookback} 日动量选 Top {top_k}（{rebalance} 调仓"
            + (f"，含 MA{trend_ma} 趋势风控" if trend_ma else "")
            + "）"
        ),
        nav=nav_series,
        daily_returns=strat_rets,
        drawdown=dd,
        metrics=metrics,
        total_turnover=total_turnover,
        total_fees=total_fees,
        trades=pd.DataFrame(trade_logs),
        extra={
            "lookback": lookback,
            "top_k": top_k,
            "rebalance": rebalance,
            "trend_ma": trend_ma,
        },
    )


def backtest_ma_trend(
    price: pd.Series,
    *,
    name: str,
    fast_window: int = 20,
    slow_window: int = 60,
    cash_annual_rate: float = 0.015,
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """双均线趋势择时回测（MA_fast > MA_slow 持有，否则空仓；严格 shift(1) 避免未来函数）。"""
    clean = price.dropna()
    if len(clean) <= slow_window + 2:
        raise ValueError(f"{name}: 数据不足以计算 {slow_window} 日均线")

    ma_fast = clean.rolling(fast_window, min_periods=fast_window).mean()
    ma_slow = clean.rolling(slow_window, min_periods=slow_window).mean()
    # 信号在 t-1 收盘产生，决定 t 日持仓状态
    position = (ma_fast > ma_slow).astype(float).shift(1).fillna(0.0)
    asset_ret = clean.pct_change().fillna(0.0)
    daily_cash_ret = (1.0 + cash_annual_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0

    start_idx = slow_window + 1
    pos = position.iloc[start_idx:]
    r_asset = asset_ret.iloc[start_idx:]
    turnover_series = pos.diff().abs().fillna(pos.iloc[0])
    fee_series = turnover_series * fee_rate

    strat_ret = pos * r_asset + (1.0 - pos) * daily_cash_ret - fee_series
    nav = (1.0 + strat_ret).cumprod()
    nav = nav / nav.iloc[0]
    dd = compute_drawdown_series(nav)
    metrics = compute_return_metrics(nav, risk_free_rate=risk_free_rate)

    return BacktestResult(
        name=name,
        strategy_type="ma_trend",
        description=f"MA{fast_window}/MA{slow_window} 双均线趋势择时（单边费率 {fee_rate * 1e4:.1f} bps）",
        nav=nav,
        daily_returns=strat_ret,
        drawdown=dd,
        metrics=metrics,
        total_turnover=float(turnover_series.sum()),
        total_fees=float(fee_series.sum()),
        extra={
            "in_market_ratio": float(pos.mean()),
            "fast_window": fast_window,
            "slow_window": slow_window,
        },
    )


def backtest_risk_parity(
    close_df: pd.DataFrame,
    codes: list[str],
    *,
    name: str,
    vol_window: int = 60,
    rebalance: Literal["monthly", "quarterly"] = "quarterly",
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
) -> BacktestResult:
    """倒波动率风险平价回测（严格使用 t-1 日滚动波动率决定 t 日权重，杜绝未来函数）。"""
    valid = [c for c in codes if c in close_df.columns]
    if len(valid) < 2:
        raise ValueError(f"{name}: 至少需要 2 只有效标的")
    sub = close_df[valid].dropna(how="any")
    if len(sub) <= vol_window + 2:
        raise ValueError(f"{name}: 共同交易日不足以计算 {vol_window} 日波动率")

    rets = sub.pct_change().fillna(0.0)
    rolling_vol = rets.rolling(vol_window, min_periods=vol_window).std().shift(1)
    rebal_set = _rebalance_dates(sub.index, rebalance)

    start = vol_window + 1
    w = np.zeros(len(valid), dtype=float)
    nav = 1.0
    nav_list: list[float] = []
    dates_used: list[pd.Timestamp] = []
    total_turnover = 0.0
    total_fees = 0.0
    trade_logs: list[dict[str, Any]] = []

    for i in range(start, len(sub)):
        dt = sub.index[i]
        if dt in rebal_set or i == start:
            vols = rolling_vol.iloc[i].to_numpy(dtype=float)
            inv_v = np.where(vols > 1e-8, 1.0 / vols, 0.0)
            target_w = (
                inv_v / inv_v.sum()
                if inv_v.sum() > 0
                else np.ones(len(valid), dtype=float) / len(valid)
            )
            turnover = float(np.abs(target_w - w).sum())
            if turnover > 1e-6:
                fee = turnover * fee_rate
                nav *= 1.0 - fee
                total_turnover += turnover
                total_fees += fee
                w = target_w
                trade_logs.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "weights": {c: round(float(wt), 4) for c, wt in zip(valid, w)},
                        "turnover": round(turnover, 4),
                        "fee": round(fee, 6),
                    }
                )

        day_r = rets.iloc[i].to_numpy(dtype=float)
        nav *= 1.0 + float(np.dot(w, day_r))
        drifted = w * (1.0 + day_r)
        if drifted.sum() > 0:
            w = drifted / drifted.sum()
        nav_list.append(nav)
        dates_used.append(dt)

    nav_series = pd.Series(nav_list, index=pd.DatetimeIndex(dates_used), name=name)
    nav_series = nav_series / nav_series.iloc[0]
    daily_returns = nav_series.pct_change().fillna(0.0)
    dd = compute_drawdown_series(nav_series)
    metrics = compute_return_metrics(nav_series, risk_free_rate=risk_free_rate)

    return BacktestResult(
        name=name,
        strategy_type="risk_parity",
        description=f"{vol_window} 日倒波动率风险平价（{rebalance} 再平衡，单边费率 {fee_rate * 1e4:.1f} bps）",
        nav=nav_series,
        daily_returns=daily_returns,
        drawdown=dd,
        metrics=metrics,
        total_turnover=total_turnover,
        total_fees=total_fees,
        trades=pd.DataFrame(trade_logs),
        extra={"codes": valid, "vol_window": vol_window, "rebalance": rebalance},
    )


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
    daily_cash = (1.0 + cash_annual_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0

    cash = initial_capital
    holdings = np.zeros(len(codes), dtype=float)
    total_invested = initial_capital
    cashflows: list[tuple[date, float]] = [(sub.index[0].date(), -initial_capital)]
    dip1_done = False
    dip2_done = False
    total_turnover = 0.0
    total_fees = 0.0

    twr = 1.0
    twr_vals = np.zeros(len(sub), dtype=float)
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
        prev_total = cash + float(holdings.sum())
        if i > 0:
            cash *= 1.0 + daily_cash
            holdings *= 1.0 + rets[i]
            after_mkt = cash + float(holdings.sum())
            if prev_total > 0:
                twr *= after_mkt / prev_total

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
                    total_turnover += to_amt / eq_tot
                    holdings = (eq_tot - fee) * target_w
                    twr *= (cash + eq_tot - fee) / (cash + eq_tot)

        twr_vals[i] = twr
        wealth_vals[i] = cash + float(holdings.sum())

    final_wealth = float(wealth_vals[-1])
    cashflows.append((sub.index[-1].date(), final_wealth))
    xirr = _compute_xirr(cashflows)

    nav_s = pd.Series(twr_vals, index=sub.index, name=name)
    daily_returns = nav_s.pct_change().fillna(0.0)
    dd = compute_drawdown_series(nav_s)
    metrics = compute_return_metrics(nav_s, risk_free_rate=risk_free_rate)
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


def run_default_backtests(
    dataset: MarketDataset,
    *,
    fee_rate: float = 0.0005,
    risk_free_rate: float = 0.02,
    dca_amount: float = 1000.0,
) -> tuple[dict[str, BacktestResult], pd.DataFrame, pd.DataFrame]:
    """运行全套宽基/红利/跨市场对比回测，返回 (结果字典, 策略汇总表, 定投汇总表)。"""
    from etf_analyzer.universe import CATEGORY_LABELS

    close = dataset.close
    if close.empty:
        raise ValueError("行情数据为空，无法执行回测")

    broad_codes = [
        etf.thscode
        for etf in dataset.etfs
        if etf.category == "broad" and etf.thscode in close.columns
    ]
    dividend_codes = [
        etf.thscode
        for etf in dataset.etfs
        if etf.category == "dividend" and etf.thscode in close.columns
    ]

    results: dict[str, BacktestResult] = {}

    # 1. 代表性单品买入持有
    if "510300.SH" in close.columns:
        results["沪深300ETF买入持有"] = backtest_buy_and_hold(
            close["510300.SH"],
            name="沪深300ETF买入持有",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
    if "512890.SH" in close.columns:
        results["红利低波ETF买入持有"] = backtest_buy_and_hold(
            close["512890.SH"],
            name="红利低波ETF买入持有",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

    # 2. 宽基等权 / 红利等权 / 杠铃再平衡 / 风险平价
    if broad_codes:
        results["宽基ETF等权(季度再平衡)"] = backtest_rebalanced_portfolio(
            close,
            {c: 1.0 for c in broad_codes},
            name="宽基ETF等权(季度再平衡)",
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
    if dividend_codes:
        results["红利ETF等权(季度再平衡)"] = backtest_rebalanced_portfolio(
            close,
            {c: 1.0 for c in dividend_codes},
            name="红利ETF等权(季度再平衡)",
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
    if broad_codes and dividend_codes:
        barbell_weights: dict[str, float] = {}
        for c in broad_codes:
            barbell_weights[c] = 0.5 / len(broad_codes)
        for c in dividend_codes:
            barbell_weights[c] = 0.5 / len(dividend_codes)
        results["宽基50%+红利50%(季度再平衡)"] = backtest_rebalanced_portfolio(
            close,
            barbell_weights,
            name="宽基50%+红利50%(季度再平衡)",
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

    if "510300.SH" in close.columns and "512890.SH" in close.columns:
        results["沪深300+红利低波(50/50季调)"] = backtest_rebalanced_portfolio(
            close,
            {"510300.SH": 0.5, "512890.SH": 0.5},
            name="沪深300+红利低波(50/50季调)",
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

    if "588000.SH" in close.columns and "512890.SH" in close.columns and len(close) > 70:
        results["红利低波+科创50风险平价(60d季调)"] = backtest_risk_parity(
            close,
            ["512890.SH", "588000.SH"],
            name="红利低波+科创50风险平价(60d季调)",
            vol_window=60,
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

    # 跨市场低相关组合（当数据集包含美股 QDII 与黄金时自动运行）
    if {"513100.SH", "512890.SH", "518880.SH"}.issubset(close.columns) and len(close) > 70:
        results["跨市场35纳指+35红利+30黄金(季调)"] = backtest_rebalanced_portfolio(
            close,
            {"513100.SH": 0.35, "512890.SH": 0.35, "518880.SH": 0.30},
            name="跨市场35纳指+35红利+30黄金(季调)",
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
        results["跨市场风险平价:纳指+红利+黄金(60d季调)"] = backtest_risk_parity(
            close,
            ["513100.SH", "512890.SH", "518880.SH"],
            name="跨市场风险平价:纳指+红利+黄金(60d季调)",
            vol_window=60,
            rebalance="quarterly",
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

    # 3. 动量轮动（纯动量 & 动量+MA60风控）
    if len(close.columns) >= 2 and len(close) > 70:
        results["宽基-红利月度动量轮动(Top2)"] = backtest_momentum_rotation(
            close,
            name="宽基-红利月度动量轮动(Top2)",
            lookback=20,
            top_k=min(2, len(close.columns)),
            rebalance="monthly",
            trend_ma=None,
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
        results["宽基-红利动量轮动+MA60风控"] = backtest_momentum_rotation(
            close,
            name="宽基-红利动量轮动+MA60风控",
            lookback=20,
            top_k=min(2, len(close.columns)),
            rebalance="monthly",
            trend_ma=60,
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

    # 4. 双均线趋势择时对比（宽基代表 vs 红利代表）
    if "510300.SH" in close.columns and len(close["510300.SH"].dropna()) > 70:
        results["沪深300ETF双均线择时(20/60)"] = backtest_ma_trend(
            close["510300.SH"],
            name="沪深300ETF双均线择时(20/60)",
            fast_window=20,
            slow_window=60,
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )
    if "512890.SH" in close.columns and len(close["512890.SH"].dropna()) > 70:
        results["红利低波ETF双均线择时(20/60)"] = backtest_ma_trend(
            close["512890.SH"],
            name="红利低波ETF双均线择时(20/60)",
            fast_window=20,
            slow_window=60,
            fee_rate=fee_rate,
            risk_free_rate=risk_free_rate,
        )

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
        series = close[etf.thscode].dropna()
        if len(series) < 20:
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
