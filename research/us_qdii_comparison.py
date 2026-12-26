"""跨市场资产配置回测：纳指/标普 QDII ETF 单独表现 vs 跨市场组合（美股宽基 + A股红利低波 + 黄金）及 10 年周期检验。"""

from __future__ import annotations

from pathlib import Path
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etf_analyzer.analysis import compute_annual_returns, compute_return_metrics
from etf_analyzer.backtest import backtest_rebalanced_portfolio
from etf_analyzer.client import FreeMarketClient
from etf_analyzer.returns import fetch_index
from strategy_research import backtest_inv_vol_risk_parity

FEE = 0.0005
RF = 0.02


def run_window(label: str, start_d: date, end_d: date) -> None:
    client = FreeMarketClient(min_interval_seconds=0.1)
    codes = {
        "513100.SH": "纳指ETF(513100)",
        "513500.SH": "标普500ETF(513500)",
        "512890.SH": "红利低波ETF(512890)",
        "510880.SH": "上证红利ETF(510880)",
        "510300.SH": "沪深300ETF(510300)",
        "518880.SH": "黄金ETF(518880)",
    }
    close_map = {}
    for code in codes:
        df, _ = fetch_index(client, code, start_d, end_d)
        close_map[code] = df["close"]
    history = pd.DataFrame(close_map).sort_index().dropna()
    close = history.iloc[61:]

    print(f"\n==================== {label} ({start_d} ~ {end_d}) ====================")
    # 1. 单品指标
    print("--- 单品对比 ---")
    single_rows = []
    for code, name in codes.items():
        s = close[code].dropna()
        if len(s) < 20:
            continue
        m = compute_return_metrics(s, risk_free_rate=RF)
        single_rows.append(
            {
                "标的": name,
                "起始日": m["start_date"],
                "累计%": round(m["total_return"] * 100, 2),
                "年化%": round(m["cagr"] * 100, 2),
                "波动%": round(m["ann_volatility"] * 100, 2),
                "夏普": round(m["sharpe"], 2),
                "最大回撤%": round(m["max_drawdown"] * 100, 2),
                "卡玛": round(m["calmar"], 2),
            }
        )
    print(pd.DataFrame(single_rows).to_string(index=False))

    # 2. 跨市场组合（仅在共同区间）
    combos: dict[str, tuple[pd.Series, float]] = {}
    # 固定权重季度再平衡
    for cname, w in [
        ("50%标普500 + 50%红利低波 (季调)", {"513500.SH": 0.5, "512890.SH": 0.5}),
        ("50%纳指100 + 50%红利低波 (季调)", {"513100.SH": 0.5, "512890.SH": 0.5}),
        ("40%纳指100 + 60%红利低波 (季调)", {"513100.SH": 0.4, "512890.SH": 0.6}),
        ("35%标普500 + 35%红利低波 + 30%黄金 (季调)", {"513500.SH": 0.35, "512890.SH": 0.35, "518880.SH": 0.30}),
        ("35%纳指100 + 35%红利低波 + 30%黄金 (季调)", {"513100.SH": 0.35, "512890.SH": 0.35, "518880.SH": 0.30}),
        ("全球四资产等权: 纳指+标普+红利低波+黄金 (季调)", {"513100.SH": 0.25, "513500.SH": 0.25, "512890.SH": 0.25, "518880.SH": 0.25}),
    ]:
        res = backtest_rebalanced_portfolio(
            close, w, name=cname, rebalance="quarterly", fee_rate=FEE, risk_free_rate=RF
        )
        combos[cname] = (res.nav, res.total_turnover)

    # 倒波动率
    for cname, clist in [
        ("倒波动率: 标普500 + 红利低波 (60d季调)", ["513500.SH", "512890.SH"]),
        ("倒波动率: 纳指100 + 红利低波 (60d季调)", ["513100.SH", "512890.SH"]),
        ("倒波动率: 纳指100 + 红利低波 + 黄金 (60d季调)", ["513100.SH", "512890.SH", "518880.SH"]),
        ("倒波动率: 标普500 + 红利低波 + 黄金 (60d季调)", ["513500.SH", "512890.SH", "518880.SH"]),
    ]:
        combos[cname] = backtest_inv_vol_risk_parity(history, clist, vol_window=60, rebalance="quarterly")

    print("\n--- 跨市场组合对比（按夏普降序） ---")
    c_rows = []
    nav_map = {}
    for cname, (nav, to) in combos.items():
        m = compute_return_metrics(nav, initial=1., risk_free_rate=RF)
        nav_map[cname] = nav
        c_rows.append(
            {
                "组合": cname,
                "区间": f"{m['start_date']}~{m['end_date']}",
                "累计%": round(m["total_return"] * 100, 2),
                "年化%": round(m["cagr"] * 100, 2),
                "波动%": round(m["ann_volatility"] * 100, 2),
                "夏普": round(m["sharpe"], 2),
                "最大回撤%": round(m["max_drawdown"] * 100, 2),
                "卡玛": round(m["calmar"], 2),
                "换手": round(to, 1),
            }
        )
    print(pd.DataFrame(c_rows).sort_values("夏普", ascending=False).to_string(index=False))

    # 分年度对比
    ann = compute_annual_returns(pd.DataFrame(nav_map))
    print("\n--- 核心跨市场组合分年度收益率 (%) ---")
    keep = [
        "50%标普500 + 50%红利低波 (季调)",
        "50%纳指100 + 50%红利低波 (季调)",
        "倒波动率: 纳指100 + 红利低波 (60d季调)",
        "倒波动率: 纳指100 + 红利低波 + 黄金 (60d季调)",
        "倒波动率: 标普500 + 红利低波 + 黄金 (60d季调)",
    ]
    print((ann[[k for k in keep if k in ann.columns]] * 100).round(2).T.to_string())


if __name__ == "__main__":
    run_window("近5年窗口", date(2021, 12, 27), date(2026, 12, 26))
    run_window("近8年长周期(红利低波上市以来)", date(2019, 1, 18), date(2026, 12, 26))
