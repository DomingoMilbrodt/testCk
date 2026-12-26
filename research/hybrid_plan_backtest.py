"""折中方案具体收益实测：
存量资金（50%底仓先买跨市场组合 + 50%回调分两档补仓并设1年时间兜底）
+ 可选叠加每月工资现金流定投 + 季度再平衡。
严格零未来函数，空仓等待按年化 2% 货币基金计息，单边交易成本 5 bps。
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from etf_analyzer.analysis import (
    TRADING_DAYS_PER_YEAR,
    compute_annual_returns,
    compute_drawdown_series,
    compute_return_metrics,
)
from etf_analyzer.backtest import _compute_xirr, _rebalance_dates
from etf_analyzer.client import FreeMarketClient

FEE = 0.0005
RF = 0.02
DAILY_CASH = (1.0 + RF) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0


def simulate_portfolio_plan(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    start_idx: int,
    end_idx: int,
    initial_capital: float = 100_000.0,
    monthly_dca: float = 0.0,
    mode: str = "hybrid",  # "lump_sum" | "dca_12m" | "hybrid"
    dip_levels: tuple[float, float] = (-0.08, -0.15),
    smart_monthly: bool = False,
) -> dict[str, object]:
    """对多资产组合执行完整资金流与再平衡回测（零未来函数）。"""
    codes = list(weights.keys())
    target_w = np.array([weights[c] for c in codes], dtype=float)
    target_w /= target_w.sum()

    # 用历史数据预先合成组合参考净值（用于判断 t-1 日组合相对 52 周高点回撤及年线偏离，无未来函数）
    full_rets = close_df[codes].pct_change().fillna(0.0)
    ref_ret = full_rets.to_numpy(dtype=float) @ target_w
    ref_nav = pd.Series(np.cumprod(1.0 + ref_ret), index=close_df.index)
    ref_dd_52w = (ref_nav / ref_nav.rolling(252, min_periods=60).max() - 1.0).shift(1)
    ref_ma250_gap = (ref_nav / ref_nav.rolling(250, min_periods=60).mean() - 1.0).shift(1)

    sub = close_df[codes].iloc[start_idx : end_idx + 1]
    rets = sub.pct_change().fillna(0.0).to_numpy(dtype=float)
    dd_arr = ref_dd_52w.iloc[start_idx : end_idx + 1].to_numpy(dtype=float)
    gap_arr = ref_ma250_gap.iloc[start_idx : end_idx + 1].to_numpy(dtype=float)

    rebal_q = _rebalance_dates(sub.index, "quarterly")
    rebal_m = _rebalance_dates(sub.index, "monthly")
    dca_12_steps = {k * 21 for k in range(12)}

    cash = initial_capital
    holdings = np.zeros(len(codes), dtype=float)  # 各资产市值（元）
    total_invested = initial_capital
    cashflows: list[tuple[date, float]] = [(sub.index[0].date(), -initial_capital)]
    dip1_done = False
    dip2_done = False
    dip1_reason = ""
    dip2_reason = ""
    total_fees = 0.0

    # 跟踪真实资金加权净值（用于计算波动率/夏普，剔除新增本金对单日收益率的失真）
    twr_nav = np.zeros(len(sub), dtype=float)
    wealth = np.zeros(len(sub), dtype=float)
    invested_series = np.zeros(len(sub), dtype=float)
    twr = 1.0

    def _invest_cash(amount: float) -> None:
        nonlocal cash, holdings, total_fees
        amt = min(amount, cash)
        if amt <= 1e-6:
            return
        cash -= amt
        fee = amt * FEE
        total_fees += fee
        holdings += (amt - fee) * target_w

    for i in range(len(sub)):
        dt = sub.index[i]
        prev_total = cash + float(holdings.sum())

        # 1. 当日市场涨跌 + 现金货基计息（发生在任何当日新增现金流之前）
        if i > 0:
            cash *= 1.0 + DAILY_CASH
            holdings *= 1.0 + rets[i]
            after_mkt = cash + float(holdings.sum())
            if prev_total > 0:
                twr *= after_mkt / prev_total

        # 2. 存量资金建仓逻辑
        if mode == "lump_sum":
            if i == 0:
                _invest_cash(cash)
        elif mode == "dca_12m":
            if i in dca_12_steps and cash > 1e-6:
                rem = sum(1 for s in dca_12_steps if s >= i)
                _invest_cash(cash / rem)
        elif mode == "hybrid":
            if i == 0:
                _invest_cash(cash * 0.50)
            else:
                prev_dd = dd_arr[i] if np.isfinite(dd_arr[i]) else 0.0
                if not dip1_done and (prev_dd <= dip_levels[0] or i == 126):
                    dip1_reason = "dip" if prev_dd <= dip_levels[0] else "timeout_6m"
                    _invest_cash(cash * 0.50)
                    dip1_done = True
                if not dip2_done and (prev_dd <= dip_levels[1] or i == 252):
                    dip2_reason = "dip" if prev_dd <= dip_levels[1] else "timeout_12m"
                    _invest_cash(cash)
                    dip2_done = True

        # 3. 增量每月工资定投（从第 2 个月开始，避免与首日存量重复计入）
        if monthly_dca > 0 and i > 0 and dt in rebal_m:
            mult = 1.0
            if smart_monthly and np.isfinite(gap_arr[i]):
                if gap_arr[i] <= -0.05:
                    mult = 1.5
                elif gap_arr[i] <= 0.0:
                    mult = 1.25
                elif gap_arr[i] >= 0.15:
                    mult = 0.75
            add_amt = monthly_dca * mult
            total_invested += add_amt
            cashflows.append((dt.date(), -add_amt))
            fee = add_amt * FEE
            total_fees += fee
            # 新资金优先补向低配资产，天然减少再平衡换手
            eq_total = float(holdings.sum()) + (add_amt - fee)
            desired = eq_total * target_w
            deficit = np.maximum(desired - holdings, 0.0)
            if deficit.sum() > 0:
                holdings += (add_amt - fee) * (deficit / deficit.sum())
            else:
                holdings += (add_amt - fee) * target_w

        # 4. 季度再平衡（仅针对权益持仓内部）
        if i > 0 and dt in rebal_q:
            eq_total = float(holdings.sum())
            if eq_total > 1e-6:
                desired = eq_total * target_w
                turnover_amt = float(np.abs(desired - holdings).sum())
                if turnover_amt / eq_total > 0.005:
                    fee = turnover_amt * FEE
                    total_fees += fee
                    holdings = (eq_total - fee) * target_w
                    twr *= (cash + eq_total - fee) / (cash + eq_total)

        twr_nav[i] = twr
        wealth[i] = cash + float(holdings.sum())
        invested_series[i] = total_invested

    final_wealth = float(wealth[-1])
    cashflows.append((sub.index[-1].date(), final_wealth))
    xirr = _compute_xirr(cashflows) or 0.0

    twr_s = pd.Series(twr_nav, index=sub.index)
    wealth_mult = pd.Series(wealth / invested_series, index=sub.index)
    m_twr = compute_return_metrics(twr_s, risk_free_rate=RF)
    mdd_wealth = float(compute_drawdown_series(wealth_mult).min())

    return {
        "final_wealth": final_wealth,
        "total_invested": total_invested,
        "profit": final_wealth - total_invested,
        "total_roi": (final_wealth - total_invested) / total_invested,
        "xirr": xirr,
        "twr_cagr": float(m_twr["cagr"]),
        "ann_vol": float(m_twr["ann_volatility"]),
        "sharpe": float(m_twr["sharpe"]),
        "twr_mdd": float(m_twr["max_drawdown"]),
        "wealth_mdd": mdd_wealth,
        "twr_nav": twr_s,
        "wealth_series": pd.Series(wealth, index=sub.index),
        "dip1_reason": dip1_reason,
        "dip2_reason": dip2_reason,
    }


def main() -> None:
    client = FreeMarketClient(min_interval_seconds=0.1)
    codes = ["513100.SH", "513500.SH", "512890.SH", "518880.SH", "510300.SH"]
    close_map = {}
    for code in codes:
        df, _ = client.get_etf_history(code, date(2019, 1, 18), date(2026, 12, 26))
        close_map[code] = df["close"]
    close = pd.DataFrame(close_map).dropna(how="any").sort_index()
    print(f"对齐完整数据区间: {close.index[0].date()} ~ {close.index[-1].date()} (共 {len(close)} 交易日)")

    portfolios = {
        "方案A: 50%纳指 + 50%红利低波": {"513100.SH": 0.50, "512890.SH": 0.50},
        "方案B: 35%纳指 + 35%红利低波 + 30%黄金": {"513100.SH": 0.35, "512890.SH": 0.35, "518880.SH": 0.30},
        "方案C: 35%标普 + 35%红利低波 + 30%黄金": {"513500.SH": 0.35, "512890.SH": 0.35, "518880.SH": 0.30},
    }

    # --- 实验 1：近 5 年最严苛起点（2021-12-27，刚好买在 2022 全球大熊市山顶！）---
    idx_5y = int(close.index.searchsorted(pd.Timestamp("2021-12-27")))
    idx_end = len(close) - 1

    print("\n================ 实验1：存量10万元（从2021年底山顶入场，持有5年至2026年底） ================")
    rows_5y = []
    for pname, w in portfolios.items():
        for m_label, mode in [
            ("立刻满仓10万", "lump_sum"),
            ("12个月均分定投", "dca_12m"),
            ("折中方案(50%底仓+回调补/1年兜底)", "hybrid"),
        ]:
            r = simulate_portfolio_plan(
                close, w, start_idx=idx_5y, end_idx=idx_end,
                initial_capital=100_000.0, monthly_dca=0.0, mode=mode,
            )
            rows_5y.append({
                "组合": pname,
                "建仓方式": m_label,
                "期末资产(元)": f"{r['final_wealth']:,.0f}",
                "累计收益%": round(r["total_roi"] * 100, 2),
                "年化XIRR%": round(r["xirr"] * 100, 2),
                "波动%": round(r["ann_vol"] * 100, 2),
                "夏普": round(r["sharpe"], 2),
                "最大回撤%": round(r["twr_mdd"] * 100, 2),
                "补仓触发": f"{r['dip1_reason']}/{r['dip2_reason']}" if mode == "hybrid" else "-",
            })
    print(pd.DataFrame(rows_5y).to_string(index=False))

    # --- 实验 2：存量10万元 + 每月工资定投 3,000 元（近 5 年 & 近 8 年真实落地场景）---
    for w_label, s_idx in [
        ("近5年最差起点(2021-12-27~2026-12-25)", idx_5y),
        ("近8年完整周期(2019-01-18~2026-12-25)", 0),
    ]:
        print(f"\n================ 实验2：存量10万 + 每月定投3,000元 — {w_label} ================")
        rows_full = []
        for pname, w in portfolios.items():
            for m_label, mode, smart in [
                ("折中方案 + 普通月定投3000", "hybrid", False),
                ("折中方案 + 年线智能月定投", "hybrid", True),
                ("立刻满仓10万 + 普通月定投3000", "lump_sum", False),
            ]:
                r = simulate_portfolio_plan(
                    close, w, start_idx=s_idx, end_idx=idx_end,
                    initial_capital=100_000.0, monthly_dca=3_000.0, mode=mode, smart_monthly=smart,
                )
                rows_full.append({
                    "组合": pname,
                    "执行方式": m_label,
                    "总投入(元)": f"{r['total_invested']:,.0f}",
                    "期末资产(元)": f"{r['final_wealth']:,.0f}",
                    "净赚(元)": f"{r['profit']:+,.0f}",
                    "总收益率%": round(r["total_roi"] * 100, 2),
                    "年化XIRR%": round(r["xirr"] * 100, 2),
                    "夏普": round(r["sharpe"], 2),
                    "账户最大回撤%": round(r["wealth_mdd"] * 100, 2),
                })
        print(pd.DataFrame(rows_full).to_string(index=False))

    # --- 实验 3：滚动任意月份入场（持有 3 年，共 56 个起点），验证折中方案的普适稳定性 ---
    hold_3y = 252 * 3
    entry_list = list(range(60, len(close) - hold_3y, 21))
    print(f"\n================ 实验3：任意月份入场滚动3年持有（共 {len(entry_list)} 个起点，存量10万） ================")
    rows_roll = []
    for pname, w in portfolios.items():
        base_xirrs = None
        for m_label, mode in [
            ("立刻满仓10万", "lump_sum"),
            ("12个月均分定投", "dca_12m"),
            ("折中方案(50%底仓+回调补/1年兜底)", "hybrid"),
        ]:
            res_l = [
                simulate_portfolio_plan(
                    close, w, start_idx=idx, end_idx=idx + hold_3y,
                    initial_capital=100_000.0, monthly_dca=0.0, mode=mode,
                )
                for idx in entry_list
            ]
            xirrs = np.array([r["xirr"] for r in res_l])
            sharpes = np.array([r["sharpe"] for r in res_l])
            mdds = np.array([r["twr_mdd"] for r in res_l])
            if base_xirrs is None:
                base_xirrs = xirrs
            rows_roll.append({
                "组合": pname,
                "建仓方式": m_label,
                "平均年化%": round(float(xirrs.mean()) * 100, 2),
                "最差10%年化%": round(float(np.percentile(xirrs, 10)) * 100, 2),
                "正收益胜率%": round(float((xirrs > 0).mean()) * 100, 1),
                "平均夏普": round(float(sharpes.mean()), 2),
                "平均最大回撤%": round(float(mdds.mean()) * 100, 2),
                "最差回撤%": round(float(mdds.min()) * 100, 2),
            })
    print(pd.DataFrame(rows_roll).to_string(index=False))

    # --- 补充：方案 B 折中方案分年度收益率（近 8 年）---
    r_b8 = simulate_portfolio_plan(
        close, portfolios["方案B: 35%纳指 + 35%红利低波 + 30%黄金"],
        start_idx=0, end_idx=idx_end, initial_capital=100_000.0, monthly_dca=0.0, mode="hybrid",
    )
    r_a8 = simulate_portfolio_plan(
        close, portfolios["方案A: 50%纳指 + 50%红利低波"],
        start_idx=0, end_idx=idx_end, initial_capital=100_000.0, monthly_dca=0.0, mode="hybrid",
    )
    r_c8 = simulate_portfolio_plan(
        close, portfolios["方案C: 35%标普 + 35%红利低波 + 30%黄金"],
        start_idx=0, end_idx=idx_end, initial_capital=100_000.0, monthly_dca=0.0, mode="hybrid",
    )
    ann_df = compute_annual_returns(
        pd.DataFrame({
            "方案A折中(50纳指+50红利)": r_a8["twr_nav"],
            "方案B折中(35纳指+35红利+30黄金)": r_b8["twr_nav"],
            "方案C折中(35标普+35红利+30黄金)": r_c8["twr_nav"],
        })
    )
    print("\n================ 折中方案 2019~2026 分自然年度收益率 (%) ================")
    print((ann_df * 100).round(2).T.to_string())


if __name__ == "__main__":
    main()
