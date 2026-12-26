"""深度诊断现有策略并系统测试低参数、零未来函数候选策略的稳健性与分年度表现。"""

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
    backtest_momentum_rotation,
    backtest_rebalanced_portfolio,
    run_default_backtests,
)
from etf_analyzer.data import DataRepository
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
) -> tuple[pd.Series, float]:
    """倒波动率风险平价（严格 t-1 日滚动波动率决定 t 日权重）。"""
    sub = close_df[codes].dropna(how="any")
    rets = sub.pct_change().fillna(0.0)
    rolling_vol = rets.rolling(vol_window, min_periods=vol_window).std().shift(1)
    rebal_set = _rebalance_dates(sub.index, rebalance)  # type: ignore[arg-type]

    start = vol_window + 1
    w = np.zeros(len(codes), dtype=float)
    nav = 1.0
    navs = []
    dates = []
    total_to = 0.0

    for i in range(start, len(sub)):
        dt = sub.index[i]
        if dt in rebal_set or i == start:
            vols = rolling_vol.iloc[i].to_numpy(dtype=float)
            inv_v = np.where(vols > 1e-8, 1.0 / vols, 0.0)
            target_w = inv_v / inv_v.sum() if inv_v.sum() > 0 else np.ones(len(codes)) / len(codes)
            to = float(np.abs(target_w - w).sum())
            if to > 1e-6:
                nav *= 1.0 - to * fee_rate
                total_to += to
                w = target_w
        day_r = rets.iloc[i].to_numpy(dtype=float)
        nav *= 1.0 + float(np.dot(w, day_r))
        drifted = w * (1.0 + day_r)
        if drifted.sum() > 0:
            w = drifted / drifted.sum()
        navs.append(nav)
        dates.append(dt)

    s = pd.Series(navs, index=pd.DatetimeIndex(dates))
    return s / s.iloc[0], total_to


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

    rebal_set = _rebalance_dates(sub.index, rebalance)  # type: ignore[arg-type]
    start = max(lookback, trend_ma or 0) + 1
    w = np.zeros(len(codes), dtype=float)
    nav = 1.0
    navs = []
    dates = []
    total_to = 0.0

    for i in range(start, len(sub)):
        dt = sub.index[i]
        if dt in rebal_set or i == start:
            scores = score_df.iloc[i]
            oks = ok_df.iloc[i]
            cands = [
                (c, float(scores[c]))
                for c in codes
                if pd.notna(scores[c]) and bool(oks[c])
            ]
            cands.sort(key=lambda x: x[1], reverse=True)
            picked = [c for c, _ in cands[:top_k]]
            target_w = np.zeros(len(codes), dtype=float)
            if picked:
                for c in picked:
                    target_w[codes.index(c)] = 1.0 / len(picked)
            elif safe_asset and safe_asset in codes:
                target_w[codes.index(safe_asset)] = 1.0

            to = float(np.abs(target_w - w).sum())
            if to > 1e-6:
                nav *= 1.0 - to * fee_rate
                total_to += to
                w = target_w

        day_r = rets.iloc[i].to_numpy(dtype=float)
        nav *= 1.0 + float(np.dot(w, day_r))
        drifted = w * (1.0 + day_r)
        if drifted.sum() > 0:
            w = drifted / drifted.sum()
        navs.append(nav)
        dates.append(dt)

    s = pd.Series(navs, index=pd.DatetimeIndex(dates))
    return s / s.iloc[0], total_to


def backtest_broad_trend_to_dividend(
    close_df: pd.DataFrame,
    risk_code: str,
    safe_code: str = "512890.SH",
    *,
    ma_window: int = 60,
    fee_rate: float = FEE,
) -> tuple[pd.Series, float]:
    """宽基趋势+红利避险切换：宽基站上均线持有宽基，跌破均线切换红利低波（严格 shift(1)）。"""
    sub = close_df[[risk_code, safe_code]].dropna(how="any")
    ma = sub[risk_code].rolling(ma_window, min_periods=ma_window).mean()
    in_risk = (sub[risk_code] > ma).astype(float).shift(1)

    start = ma_window + 1
    pos = in_risk.iloc[start:]
    r_risk = sub[risk_code].pct_change().iloc[start:]
    r_safe = sub[safe_code].pct_change().iloc[start:]
    # 切换时卖出一边买入另一边 -> 双边换手 2.0 * |diff|
    turnover = pos.diff().abs().fillna(1.0) * 2.0
    turnover.iloc[0] = 1.0
    strat_r = pos * r_risk + (1.0 - pos) * r_safe - turnover * fee_rate
    nav = (1.0 + strat_r).cumprod()
    return nav / nav.iloc[0], float(turnover.sum())


def backtest_threshold_rebalance(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    threshold: float = 0.05,
    fee_rate: float = FEE,
) -> tuple[pd.Series, float]:
    """阈值偏离再平衡：仅当任一资产权重偏离目标超过 threshold 时触发调仓。"""
    codes = list(weights.keys())
    sub = close_df[codes].dropna(how="any")
    rets = sub.pct_change().fillna(0.0)
    target_w = np.array([weights[c] for c in codes], dtype=float)
    target_w /= target_w.sum()

    w = target_w.copy()
    nav = 1.0 - fee_rate
    total_to = 1.0
    navs = [nav]
    for i in range(1, len(sub)):
        day_r = rets.iloc[i].to_numpy(dtype=float)
        nav *= 1.0 + float(np.dot(w, day_r))
        drifted = w * (1.0 + day_r)
        if drifted.sum() > 0:
            w = drifted / drifted.sum()
        if np.max(np.abs(w - target_w)) >= threshold:
            to = float(np.abs(target_w - w).sum())
            nav *= 1.0 - to * fee_rate
            total_to += to
            w = target_w.copy()
        navs.append(nav)
    s = pd.Series(navs, index=sub.index)
    return s / s.iloc[0], total_to


def main() -> None:
    etfs = get_universe("all")
    ds = DataRepository("data").load_cached(etfs)
    close = ds.close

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

    # A. 风险平价
    candidates["全池倒波动率风险平价(60d月调)"] = backtest_inv_vol_risk_parity(close, all_codes, vol_window=60, rebalance="monthly")
    candidates["核心7基风险平价(60d月调)"] = backtest_inv_vol_risk_parity(close, core_pool, vol_window=60, rebalance="monthly")
    candidates["红利低波+科创50风险平价(60d月调)"] = backtest_inv_vol_risk_parity(close, ["512890.SH", "588000.SH"], vol_window=60, rebalance="monthly")
    candidates["红利低波+沪深300风险平价(60d月调)"] = backtest_inv_vol_risk_parity(close, ["512890.SH", "510300.SH"], vol_window=60, rebalance="monthly")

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
            close, all_codes, lookback=lb, top_k=2, rebalance="monthly", safe_asset="512890.SH"
        )
        candidates[f"夏普动量Top2+MA60切红利({lb}d月调)"] = backtest_sharpe_momentum(
            close, all_codes, lookback=lb, top_k=2, rebalance="monthly", safe_asset="512890.SH", trend_ma=60
        )

    # D. 宽基趋势+红利避险切换（参数敏感性：20/60/120均线）
    for ma_w in (20, 60, 120):
        candidates[f"沪深300趋势(MA{ma_w})+破位切红利低波"] = backtest_broad_trend_to_dividend(close, "510300.SH", "512890.SH", ma_window=ma_w)
        candidates[f"科创50趋势(MA{ma_w})+破位切红利低波"] = backtest_broad_trend_to_dividend(close, "588000.SH", "512890.SH", ma_window=ma_w)

    # 基准参考
    bh_div = backtest_buy_and_hold(close["512890.SH"], name="基准:红利低波BH", fee_rate=FEE, risk_free_rate=RF)
    bh_300 = backtest_buy_and_hold(close["510300.SH"], name="基准:沪深300BH", fee_rate=FEE, risk_free_rate=RF)
    candidates["[基准] 沪深300ETF买入持有"] = (bh_300.nav, bh_300.total_turnover)
    candidates["[基准] 红利低波ETF买入持有"] = (bh_div.nav, bh_div.total_turnover)

    rows = []
    nav_dict = {}
    for name, (nav, to) in candidates.items():
        m = compute_return_metrics(nav, risk_free_rate=RF)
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
        "红利低波+科创50风险平价(60d月调)",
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
