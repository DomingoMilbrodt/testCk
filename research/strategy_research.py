"""深度诊断现有策略并系统测试低参数、收盘执行候选策略的稳健性与分年度表现。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etf_analyzer.analysis import (
    TRADING_DAYS_PER_YEAR,
    compute_annual_returns,
    compute_return_metrics,
)
from etf_analyzer.backtest import (
    _rebalance_dates,
    backtest_buy_and_hold,
    backtest_risk_parity,
    simulate_targets,
    backtest_rebalanced_portfolio,
    run_default_backtests,
)
from etf_analyzer.data import DataRepository
from etf_analyzer.returns import prepare_returns
from etf_analyzer.universe import get_universe

FEE = 0.0005  # 单边 5 bps
RF = 0.02


def backtest_inv_vol_risk_parity(
    close_df: pd.DataFrame,
    codes: list[str],
    *,
    vol_window: int = 60,
    rebalance: str = "monthly",
    fee_rate: float = FEE,
    start_idx: int = 0,
) -> tuple[pd.Series, float]:
    """倒波动率（严格 t-1 日滚动波动率决定 t 日权重）。"""
    res = backtest_risk_parity(close_df, codes, name="倒波动率", vol_window=vol_window,
                                rebalance=rebalance, fee_rate=fee_rate, start_idx=start_idx)
    return res.nav, res.total_turnover


def backtest_sharpe_momentum(
    close_df: pd.DataFrame,
    codes: list[str],
    *,
    lookback: int = 60,
    top_k: int = 2,
    rebalance: str = "monthly",
    safe_asset: str | None = "512890.SH",
    trend_ma: int | None = None,
    fee_rate: float = FEE,
    start_idx: int = 0,
) -> tuple[pd.Series, float]:
    """波动率调整动量（夏普动量）轮动：按 t-1 日近 N 日收益/波动排序，可选弱势切换红利避险。"""
    sub = close_df[codes].dropna(how="any")
    rets = sub.pct_change().fillna(0.0)
    mom = (sub / sub.shift(lookback) - 1.0).shift(1)
    vol = rets.rolling(lookback, min_periods=lookback).std().shift(1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    score_df = mom / vol.replace(0, np.nan)
    if trend_ma:
        ma_df = sub.rolling(trend_ma, min_periods=trend_ma).mean().shift(1)
        ok_df = sub.shift(1) > ma_df
    else:
        ok_df = pd.DataFrame(True, index=sub.index, columns=codes)

    start = max(start_idx, lookback+1, trend_ma or 0)
    p = sub.iloc[start:]
    dates = sorted(_rebalance_dates(p.index, rebalance))
    rank = score_df.where(ok_df).loc[dates].rank(axis=1, method="first", ascending=False)
    w = (rank <= top_k).astype(float)
    if safe_asset in codes:
        w.loc[w.sum(axis=1) == 0, safe_asset] = 1.
    res = simulate_targets(p, w.div(w.sum(axis=1).clip(lower=1),axis=0),
                           name="夏普动量", strategy_type="sharpe", fee_rate=fee_rate, risk_free_rate=RF)
    return res.nav, res.total_turnover


def backtest_broad_trend_to_dividend(
    close_df: pd.DataFrame,
    risk_code: str,
    safe_code: str = "512890.SH",
    *,
    ma_window: int = 60,
    fee_rate: float = FEE,
    start_idx: int = 0,
) -> tuple[pd.Series, float]:
    """宽基趋势+红利避险切换：宽基站上均线持有宽基，跌破均线切换红利低波（严格 shift(1)）。"""
    sub = close_df[[risk_code, safe_code]].dropna(how="any")
    ma = sub[risk_code].rolling(ma_window, min_periods=ma_window).mean()
    in_risk = (sub[risk_code] > ma).astype(float).shift(1)

    p = sub.iloc[max(start_idx, ma_window):]
    pos = in_risk.loc[p.index]
    w = pd.DataFrame({risk_code: pos, safe_code: 1-pos})
    res = simulate_targets(p, w, name="趋势", strategy_type="trend", fee_rate=fee_rate, risk_free_rate=RF)
    return res.nav, res.total_turnover


def backtest_threshold_rebalance(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    threshold: float = 0.05,
    fee_rate: float = FEE,
    start_idx: int = 0,
) -> tuple[pd.Series, float]:
    """阈值偏离再平衡：仅当任一资产权重偏离目标超过 threshold 时触发调仓。"""
    codes = list(weights.keys())
    sub = close_df[codes].dropna(how="any").iloc[start_idx:]
    rets = sub.pct_change().fillna(0.0)
    target_w = np.array([weights[c] for c in codes], dtype=float)
    target_w /= target_w.sum()

    w = target_w.copy()
    nav = 1.0 - fee_rate
    total_to = 1.0
    navs = [nav]
    for i in range(1, len(sub)):
        trigger = np.max(np.abs(w - target_w)) >= threshold
        day_r = rets.iloc[i].to_numpy(dtype=float)
        nav *= 1.0 + float(np.dot(w, day_r))
        drifted = w * (1.0 + day_r)
        if drifted.sum() > 0:
            w = drifted / drifted.sum()
        if trigger:
            to = float(np.abs(target_w - w).sum())
            nav *= 1.0 - to * fee_rate
            total_to += to
            w = target_w.copy()
        navs.append(nav)
    s = pd.Series(navs, index=sub.index)
    return s, total_to


def main() -> None:
    etfs = get_universe("all")
    ds = prepare_returns(DataRepository("data").load_cached(etfs))
    history = ds.close.dropna()
    close = history.iloc[121:]

    # 1. 现有默认策略分年度表现
    default_res, _, _ = run_default_backtests(ds, fee_rate=FEE, risk_free_rate=RF)
    default_navs = pd.DataFrame({k: v.nav for k, v in default_res.items()})
    print("=== 现有策略分年度收益率 ===")
    ann_def = compute_annual_returns(default_navs)
    print((ann_def * 100).round(2).to_string())

    # 2. 候选改进策略
    all_codes = list(close.columns)
    core_pool = ["510300.SH", "510500.SH", "159915.SZ", "588000.SH", "510880.SH", "512890.SH", "515080.SH"]

    candidates: dict[str, tuple[pd.Series, float]] = {}

    # A. 倒波动率
    candidates["全池倒波动率(60d月调)"] = backtest_inv_vol_risk_parity(history, all_codes, vol_window=60, rebalance="monthly", start_idx=121)
    candidates["核心7基倒波动率(60d月调)"] = backtest_inv_vol_risk_parity(history, core_pool, vol_window=60, rebalance="monthly", start_idx=121)
    candidates["红利低波+科创50倒波动率(60d月调)"] = backtest_inv_vol_risk_parity(history, ["512890.SH", "588000.SH"], vol_window=60, rebalance="monthly", start_idx=121)
    candidates["红利低波+沪深300倒波动率(60d月调)"] = backtest_inv_vol_risk_parity(history, ["512890.SH", "510300.SH"], vol_window=60, rebalance="monthly", start_idx=121)

    # B. 低相关杠铃组合 (相关性仅 0.06!)
    for w_div, w_tech in [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5)]:
        res = backtest_rebalanced_portfolio(
            close, {"512890.SH": w_div, "588000.SH": w_tech},
            name=f"杠铃{int(w_div*100)}红利低波+{int(w_tech*100)}科创50(季调)",
            rebalance="quarterly", fee_rate=FEE, risk_free_rate=RF,
        )
        candidates[res.name] = (res.nav, res.total_turnover)

    # 阈值偏离再平衡
    candidates["杠铃70红利低波+30科创50(±5%阈值)"] = backtest_threshold_rebalance(close, {"512890.SH": 0.7, "588000.SH": 0.3}, threshold=0.05)
    candidates["杠铃70红利低波+30科创50(±8%阈值)"] = backtest_threshold_rebalance(close, {"512890.SH": 0.7, "588000.SH": 0.3}, threshold=0.08)
    candidates["三核心(60红利低波+20沪深300+20科创50季调)"] = (
        backtest_rebalanced_portfolio(
            close, {"512890.SH": 0.6, "510300.SH": 0.2, "588000.SH": 0.2},
            name="三核心季调", rebalance="quarterly", fee_rate=FEE, risk_free_rate=RF,
        ).nav,
        backtest_rebalanced_portfolio(
            close, {"512890.SH": 0.6, "510300.SH": 0.2, "588000.SH": 0.2},
            name="三核心季调", rebalance="quarterly", fee_rate=FEE, risk_free_rate=RF,
        ).total_turnover,
    )

    # C. 夏普动量（参数敏感性：40/60/90/120天）
    for lb in (40, 60, 90, 120):
        candidates[f"夏普动量Top2(全池,{lb}d月调)"] = backtest_sharpe_momentum(
            history, all_codes, start_idx=121, lookback=lb, top_k=2, rebalance="monthly", safe_asset="512890.SH"
        )
        candidates[f"夏普动量Top2+MA60切红利({lb}d月调)"] = backtest_sharpe_momentum(
            history, all_codes, start_idx=121, lookback=lb, top_k=2, rebalance="monthly", safe_asset="512890.SH", trend_ma=60
        )

    # D. 宽基趋势+红利避险切换（参数敏感性：20/60/120均线）
    for ma_w in (20, 60, 120):
        candidates[f"沪深300趋势(MA{ma_w})+破位切红利低波"] = backtest_broad_trend_to_dividend(history, "510300.SH", "512890.SH", ma_window=ma_w, start_idx=121)
        candidates[f"科创50趋势(MA{ma_w})+破位切红利低波"] = backtest_broad_trend_to_dividend(history, "588000.SH", "512890.SH", ma_window=ma_w, start_idx=121)

    # 基准参考
    bh_div = backtest_buy_and_hold(close["512890.SH"], name="基准:红利低波BH", fee_rate=FEE, risk_free_rate=RF)
    bh_300 = backtest_buy_and_hold(close["510300.SH"], name="基准:沪深300BH", fee_rate=FEE, risk_free_rate=RF)
    candidates["[基准] 沪深300ETF买入持有"] = (bh_300.nav, bh_300.total_turnover)
    candidates["[基准] 红利低波ETF买入持有"] = (bh_div.nav, bh_div.total_turnover)

    rows = []
    nav_dict = {}
    for name, (nav, to) in candidates.items():
        m = compute_return_metrics(nav, initial=1., risk_free_rate=RF)
        nav_dict[name] = nav
        rows.append(
            {
                "策略": name,
                "累计%": round(m["total_return"] * 100, 2),
                "年化%": round(m["cagr"] * 100, 2),
                "波动%": round(m["ann_volatility"] * 100, 2),
                "夏普": round(m["sharpe"], 2),
                "最大回撤%": round(m["max_drawdown"] * 100, 2),
                "卡玛": round(m["calmar"], 2),
                "换手": round(to, 1),
            }
        )
    summary = pd.DataFrame(rows).sort_values("夏普", ascending=False)
    print("\n=== 候选策略综合指标对比（按夏普降序） ===")
    print(summary.to_string(index=False))

    # 重点策略分年度收益稳定性对比
    key_names = [
        "[基准] 沪深300ETF买入持有",
        "[基准] 红利低波ETF买入持有",
        "杠铃70红利低波+30科创50(季调)",
        "杠铃70红利低波+30科创50(±5%阈值)",
        "杠铃60红利低波+40科创50(季调)",
        "红利低波+科创50倒波动率(60d月调)",
        "三核心(60红利低波+20沪深300+20科创50季调)",
        "夏普动量Top2(全池,60d月调)",
        "夏普动量Top2(全池,120d月调)",
        "科创50趋势(MA60)+破位切红利低波",
        "沪深300趋势(MA60)+破位切红利低波",
    ]
    key_navs = pd.DataFrame({k: nav_dict[k] for k in key_names if k in nav_dict})
    ann_key = compute_annual_returns(key_navs)
    print("\n=== 重点候选策略分自然年度收益率 (%) ===")
    print((ann_key.loc[ann_key.index >= 2022] * 100).round(2).T.to_string())


if __name__ == "__main__":
    main()
