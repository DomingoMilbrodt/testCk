"""滚动起点实证对比：一次性买入 vs 分批月定投 vs 等回调抄底买入长期持有 vs 智能定投。

前日信号，空仓等待期间按年化 2% 货币基金计息，真实反映“等跌到位”的踏空机会成本。
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from etf_analyzer.analysis import TRADING_DAYS_PER_YEAR, compute_drawdown_series
from etf_analyzer.backtest import backtest_dca, flow_nav
from etf_analyzer.client import FreeMarketClient
from etf_analyzer.returns import fetch_index

FEE = 0.0005
CASH_ANNUAL = 0.02
DAILY_CASH = (1.0 + CASH_ANNUAL) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0


def simulate_wait_for_dd_from_t0(
    full_price: pd.Series,
    t0_idx: int,
    hold_days: int,
    *,
    dd_trigger: float | None = None,  # 相对过去 252 日高点回撤，如 -0.10, -0.15, -0.20
    ma_trigger: int | None = None,    # 跌破 N 日均线（如 MA250）触发买入
    tranche_mode: str = "all_in",     # "all_in" | "dca_12m" | "base50_dip50"
) -> dict[str, float]:
    """从 t0_idx 出发持有 hold_days 交易日，对比不同建仓方式（初始资金 1.0）。"""
    end_idx = min(t0_idx + hold_days, len(full_price) - 1)
    prices = full_price.iloc[t0_idx : end_idx + 1]
    rets = prices.pct_change().fillna(0.0).to_numpy(dtype=float)

    # 预先用全序列计算滚动 252 日高点回撤与 MA（严格 shift(1) 用于 t 日决策）
    roll_high = full_price.rolling(252, min_periods=60).max()
    dd_52w = (full_price / roll_high - 1.0).shift(1).iloc[t0_idx : end_idx + 1].to_numpy(dtype=float)
    ma_below = np.zeros(len(prices), dtype=bool)
    if ma_trigger:
        ma_s = full_price.rolling(ma_trigger, min_periods=ma_trigger).mean()
        ma_below = (full_price < ma_s).shift(1, fill_value=False).iloc[t0_idx : end_idx + 1].to_numpy(dtype=bool)

    cash = 1.0
    equity = 0.0
    nav = np.zeros(len(prices), dtype=float)
    triggered = False
    dip1_done = False
    dip2_done = False
    entry_price = float(prices.iloc[0])
    peak_since_t0 = entry_price

    # 12 个月分批定投日期索引（每 21 个交易日投 1/12）
    dca_steps = {k * 21 for k in range(12)}

    for i in range(len(prices)):
        px = float(prices.iloc[i])
        if i > 0:
            cash *= 1.0 + DAILY_CASH
            equity *= 1.0 + rets[i]
            peak_since_t0 = max(peak_since_t0, px)

        if tranche_mode == "dca_12m":
            if i in dca_steps and cash > 1e-9:
                step_amt = min(cash, 1.0 / 12.0 * (1.0 + DAILY_CASH) ** i)
                # 剩余期数等分剩余现金，保证 12 期正好打完
                rem = sum(1 for s in dca_steps if s >= i)
                buy = cash / rem
                cash -= buy
                equity += buy * (1.0 - FEE)
                triggered = True
        elif tranche_mode == "base50_dip50":
            if i == 0:
                buy = cash * 0.50
                cash -= buy
                equity += buy * (1.0 - FEE)
                triggered = True
            else:
                # 基于 t-1 收盘相对 t0 以来高点或 52 周高点回撤分两档补仓；若 1 年未触发则第 252 日自动补齐防长期踏空
                prev_dd = dd_52w[i] if np.isfinite(dd_52w[i]) else 0.0
                if not dip1_done and (prev_dd <= -0.10 or i == 126):
                    buy = cash * 0.50
                    cash -= buy
                    equity += buy * (1.0 - FEE)
                    dip1_done = True
                if not dip2_done and (prev_dd <= -0.18 or i == 252):
                    buy = cash
                    cash -= buy
                    equity += buy * (1.0 - FEE)
                    dip2_done = True
        else:
            # all_in 或 等待特定信号买入长期持有
            if not triggered:
                should_buy = False
                if dd_trigger is None and ma_trigger is None:
                    should_buy = True
                elif dd_trigger is not None and np.isfinite(dd_52w[i]) and dd_52w[i] <= dd_trigger:
                    should_buy = True
                elif ma_trigger is not None and ma_below[i]:
                    should_buy = True

                if should_buy:
                    buy = cash
                    cash = 0.0
                    equity += buy * (1.0 - FEE)
                    triggered = True

        nav[i] = cash + equity

    nav_s = pd.Series(nav, index=prices.index)
    years = (nav_s.index[-1]-nav_s.index[0]).days / 365.2425
    tot = float(nav_s.iloc[-1] - 1.0)
    cagr = (1.0 + tot) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    mdd = float(compute_drawdown_series(nav_s, initial=1.).min())
    return {
        "cagr": cagr,
        "total_return": tot,
        "mdd": mdd,
        "triggered": 1.0 if triggered else 0.0,
    }


def compare_smart_dca(price: pd.Series, name: str) -> dict[str, dict[str, float]]:
    """对比持续现金流定投：普通月定投 vs 周定投 vs 年线偏离智能定投（MA250下方2倍、上方正常、超20%减半）。"""
    clean = price.dropna()
    m_dca = backtest_dca(clean, name=f"{name}-月定投", amount_per_period=1000.0, freq="monthly", fee_rate=FEE)
    w_dca = backtest_dca(clean, name=f"{name}-周定投", amount_per_period=250.0, freq="weekly", fee_rate=FEE)

    # 智能月定投（严格用 t-1 日收盘相对 MA250 的偏离决定当月定投倍数）
    ma250 = clean.rolling(250, min_periods=60).mean()
    ratio = (clean / ma250 - 1.0).shift(1)

    shares = 0.0
    invested = 0.0
    cashflows = []
    prev_ym = None
    vals = []
    invs = []
    for dt, px in clean.items():
        ym = (dt.year, dt.month)
        if ym != prev_ym:
            prev_ym = ym
            r_val = ratio.loc[dt]
            if pd.isna(r_val):
                mult = 1.0
            elif r_val <= -0.05:
                mult = 2.0
            elif r_val <= 0.0:
                mult = 1.5
            elif r_val >= 0.20:
                mult = 0.5
            else:
                mult = 1.0
            amt = 1000.0 * mult
            shares += (amt * (1.0 - FEE)) / float(px)
            invested += amt
            cashflows.append((dt.date(), -amt))
        vals.append(shares * float(px))
        invs.append(invested)

    from etf_analyzer.backtest import _compute_xirr

    final_v = vals[-1]
    cashflows.append((clean.index[-1].date(), final_v))
    smart_xirr = _compute_xirr(cashflows) or 0.0
    mult_s = flow_nav(pd.Series(vals, index=clean.index), pd.Series(invs,index=clean.index).diff().fillna(invs[0]))
    smart_mdd = float(compute_drawdown_series(mult_s, initial=1.).min())

    return {
        "月定投": {
            "xirr": (m_dca.extra["xirr"] or 0.0) * 100,
            "ret": m_dca.extra["dca_return"] * 100,
            "mdd": m_dca.metrics["max_drawdown"] * 100,
            "invested": m_dca.extra["total_invested"],
        },
        "周定投": {
            "xirr": (w_dca.extra["xirr"] or 0.0) * 100,
            "ret": w_dca.extra["dca_return"] * 100,
            "mdd": w_dca.metrics["max_drawdown"] * 100,
            "invested": w_dca.extra["total_invested"],
        },
        "年线智能定投": {
            "xirr": smart_xirr * 100,
            "ret": (final_v - invested) / invested * 100,
            "mdd": smart_mdd * 100,
            "invested": invested,
        },
    }


def main() -> None:
    client = FreeMarketClient(min_interval_seconds=0.1)
    # 拉取 10 年数据（红利低波自 2019-01 上市，其余自 2016-12 起）
    targets = [
        ("513100.SH", "纳指ETF(513100)"),
        ("513500.SH", "标普500ETF(513500)"),
        ("512890.SH", "红利低波ETF(512890)"),
        ("510300.SH", "沪深300ETF(510300)"),
    ]
    start_d, end_d = date(2016, 12, 26), date(2026, 12, 26)
    hold_days = 252 * 3  # 滚动 3 年持有期

    strategies = [
        ("立刻满仓持有", dict(dd_trigger=None, ma_trigger=None, tranche_mode="all_in")),
        ("12个月分批定投建仓", dict(dd_trigger=None, ma_trigger=None, tranche_mode="dca_12m")),
        ("50%底仓+回调分批补(1年内补齐)", dict(dd_trigger=None, ma_trigger=None, tranche_mode="base50_dip50")),
        ("等52周回撤-10%再买", dict(dd_trigger=-0.10, ma_trigger=None, tranche_mode="all_in")),
        ("等52周回撤-15%再买", dict(dd_trigger=-0.15, ma_trigger=None, tranche_mode="all_in")),
        ("等52周回撤-20%再买", dict(dd_trigger=-0.20, ma_trigger=None, tranche_mode="all_in")),
        ("等跌破年线(MA250)再买", dict(dd_trigger=None, ma_trigger=250, tranche_mode="all_in")),
    ]

    for code, label in targets:
        df, _ = fetch_index(client, code, start_d, end_d)
        price = df["close"].dropna()
        print(f"\n==================== {label} ({price.index[0].date()} ~ {price.index[-1].date()}, 共 {len(price)} 日) ====================")

        # 滚动每月入场（预留 252 天计算 MA250，留 3 年持有期）
        entry_indices = list(range(252, len(price) - hold_days, 21))
        rows = []
        base_cagrs = []
        for s_name, kwargs in strategies:
            res_list = [simulate_wait_for_dd_from_t0(price, idx, hold_days, **kwargs) for idx in entry_indices]
            cagrs = np.array([r["cagr"] for r in res_list])
            mdds = np.array([r["mdd"] for r in res_list])
            trigs = np.array([r["triggered"] for r in res_list])
            if not base_cagrs:
                base_cagrs = cagrs.tolist()
            beat_base = float((cagrs > np.array(base_cagrs)).mean()) * 100
            rows.append(
                {
                    "建仓策略(滚动3年持有)": s_name,
                    "样本期数": len(entry_indices),
                    "平均年化%": round(float(cagrs.mean()) * 100, 2),
                    "中位年化%": round(float(np.median(cagrs)) * 100, 2),
                    "最差10%年化%": round(float(np.percentile(cagrs, 10)) * 100, 2),
                    "平均最大回撤%": round(float(mdds.mean()) * 100, 2),
                    "跑赢立刻满仓%": round(beat_base, 1),
                    "3年内买到概率%": round(float(trigs.mean()) * 100, 1),
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

        # 持续现金流定投对比（统一近 5 年窗口便于横向比较）
        sub5 = price.loc["2021-12-27":]
        dca_cmp = compare_smart_dca(sub5, label)
        print(f"--- 持续现金流定投对比 (近5年 {sub5.index[0].date()}~{sub5.index[-1].date()}) ---")
        for k, v in dca_cmp.items():
            print(f"  {k:8s}: XIRR={v['xirr']:6.2f}% | 累计收益率={v['ret']:6.2f}% | 最大回撤={v['mdd']:6.2f}% | 累计投入=¥{v['invested']:,.0f}")


if __name__ == "__main__":
    main()
