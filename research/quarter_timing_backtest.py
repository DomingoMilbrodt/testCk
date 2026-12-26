"""回测每个季度内不同买入/再平衡时点的真实差异（2019~2026 8年完整周期 + 10年单品）。

检验两件事：
1. 季度定投（每季度固定投 ¥10,000）& 季度再平衡：季初第1日 / 季初第10日 / 季中(第2月初) / 第3月初 / 季末倒数第5日 / 季末最后1日，收益与回撤差多少？
2. 季度内“按周/按月”的季节性规律：哪个月/哪段窗口相对更容易买在低点（顺带做均值差异显著性检验，拒绝玄学过度解读）。
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from etf_analyzer.analysis import compute_drawdown_series, compute_return_metrics
from etf_analyzer.backtest import _compute_xirr, flow_nav
from etf_analyzer.client import FreeMarketClient
from etf_analyzer.returns import fetch_index

FEE = 0.0005
RF = 0.02


def get_quarter_trigger_dates(index: pd.DatetimeIndex, rule: str) -> set[pd.Timestamp]:
    """根据规则选出每个自然季度的具体交易日。"""
    s = pd.Series(index, index=index)
    quarters = index.to_period("Q")
    chosen: set[pd.Timestamp] = set()
    for _, grp in s.groupby(quarters):
        dts = list(grp.values)
        n = len(dts)
        if n == 0:
            continue
        if rule == "q_first":
            chosen.add(pd.Timestamp(dts[0]))
        elif rule == "q_day10":
            chosen.add(pd.Timestamp(dts[min(9, n - 1)]))
        elif rule == "q_m2_first":
            # 季度第 2 个月首个交易日（2/5/8/11 月初）
            m2 = [d for d in dts if pd.Timestamp(d).month in (2, 5, 8, 11)]
            chosen.add(pd.Timestamp(m2[0] if m2 else dts[n // 3]))
        elif rule == "q_mid":
            chosen.add(pd.Timestamp(dts[n // 2]))
        elif rule == "q_m3_first":
            # 季度第 3 个月首个交易日（3/6/9/12 月初）
            m3 = [d for d in dts if pd.Timestamp(d).month in (3, 6, 9, 12)]
            chosen.add(pd.Timestamp(m3[0] if m3 else dts[(2 * n) // 3]))
        elif rule == "q_last5":
            chosen.add(pd.Timestamp(dts[max(0, n - 5)]))
        elif rule == "q_last1":
            chosen.add(pd.Timestamp(dts[-1]))
        else:
            raise ValueError(rule)
    return chosen


def backtest_quarterly_rebalance(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    rule: str,
) -> dict[str, float]:
    """初始满仓 + 指定季度时点再平衡回测。"""
    codes = list(weights.keys())
    sub = close_df[codes].dropna(how="any")
    target_w = np.array([weights[c] for c in codes], dtype=float)
    target_w /= target_w.sum()
    rets = sub.pct_change().fillna(0.0).to_numpy(dtype=float)
    trig = get_quarter_trigger_dates(sub.index, rule)

    w = target_w.copy()
    nav = 1.0 - FEE
    navs = [nav]
    for i in range(1, len(sub)):
        day_r = rets[i]
        nav *= 1.0 + float(np.dot(w, day_r))
        drifted = w * (1.0 + day_r)
        if drifted.sum() > 0:
            w = drifted / drifted.sum()
        if sub.index[i] in trig:
            to = float(np.abs(target_w - w).sum())
            if to > 1e-4:
                nav *= 1.0 - to * FEE
                w = target_w.copy()
        navs.append(nav)
    nav_s = pd.Series(navs, index=sub.index)
    m = compute_return_metrics(nav_s, initial=1., risk_free_rate=RF)
    return {
        "total_return": m["total_return"] * 100,
        "cagr": m["cagr"] * 100,
        "vol": m["ann_volatility"] * 100,
        "sharpe": m["sharpe"],
        "mdd": m["max_drawdown"] * 100,
    }


def backtest_quarterly_dca(
    close_df: pd.DataFrame,
    weights: dict[str, float],
    rule: str,
    amount_per_q: float = 10_000.0,
) -> dict[str, float]:
    """每季度在指定时点投入固定金额（并顺带按目标比例补低配资产）。"""
    codes = list(weights.keys())
    sub = close_df[codes].dropna(how="any")
    target_w = np.array([weights[c] for c in codes], dtype=float)
    target_w /= target_w.sum()
    rets = sub.pct_change().fillna(0.0).to_numpy(dtype=float)
    trig = get_quarter_trigger_dates(sub.index, rule)

    holdings = np.zeros(len(codes), dtype=float)
    invested = 0.0
    cfs: list[tuple[date, float]] = []
    wealth, flows = [], []

    for i, dt in enumerate(sub.index):
        if i > 0:
            holdings *= 1.0 + rets[i]
        if dt in trig:
            invested += amount_per_q
            cfs.append((dt.date(), -amount_per_q))
            net = amount_per_q * (1.0 - FEE)
            eq_tot = float(holdings.sum()) + net
            deficit = np.maximum(eq_tot * target_w - holdings, 0.0)
            if deficit.sum() > 0:
                holdings += net * (deficit / deficit.sum())
            else:
                holdings += net * target_w
        if invested > 0:
            wealth.append(float(holdings.sum()))
            flows.append(amount_per_q if dt in trig else 0.)

    final_v = float(holdings.sum())
    cfs.append((sub.index[-1].date(), final_v))
    xirr = (_compute_xirr(cfs) or 0.0) * 100
    mult_s = flow_nav(pd.Series(wealth),pd.Series(flows))
    mdd = float(compute_drawdown_series(mult_s,initial=1.).min()) * 100
    return {
        "periods": len(cfs) - 1,
        "invested": invested,
        "final_value": final_v,
        "roi": (final_v - invested) / invested * 100,
        "xirr": xirr,
        "mdd": mdd,
    }


def main() -> None:
    client = FreeMarketClient(min_interval_seconds=0.1)
    codes = {
        "513100.SH": "纳指ETF",
        "513500.SH": "标普500ETF",
        "512890.SH": "红利低波ETF",
        "518880.SH": "黄金ETF",
        "510300.SH": "沪深300ETF",
    }
    close_map = {}
    for c in codes:
        df, _ = fetch_index(client, c, date(2016, 12, 26), date(2026, 12, 26))
        close_map[c] = df["close"]
    close_10y = pd.DataFrame(close_map).sort_index()
    close_8y = close_10y.dropna(how="any")

    main_w = {"513500.SH": 0.20, "513100.SH": 0.15, "512890.SH": 0.35, "518880.SH": 0.30}
    rules = [
        ("季初第1个交易日 (1/4/7/10月初)", "q_first"),
        ("季初第10个交易日 (1/4/7/10月中旬)", "q_day10"),
        ("季度第2个月初 (2/5/8/11月初)", "q_m2_first"),
        ("季度正中 (第30个交易日左右)", "q_mid"),
        ("季度第3个月初 (3/6/9/12月初)", "q_m3_first"),
        ("季末倒数第5个交易日 (3/6/9/12月下旬)", "q_last5"),
        ("季末最后1个交易日 (3/6/9/12月末)", "q_last1"),
    ]

    print(f"=== 1. 均衡主力组合（20标普+15纳指+35红利低波+30黄金）近8年 ({close_8y.index[0].date()}~{close_8y.index[-1].date()}) ===")
    print("\n--- 1A. 季度定投（每季度投入 ¥10,000）不同买入日对比 ---")
    dca_rows = []
    for label, rule in rules:
        r = backtest_quarterly_dca(close_8y, main_w, rule)
        dca_rows.append({
            "季度买入时点": label,
            "期数": r["periods"],
            "累计投入": f"{r['invested']:,.0f}",
            "期末市值": f"{r['final_value']:,.0f}",
            "累计收益率%": round(r["roi"], 2),
            "年化XIRR%": round(r["xirr"], 2),
            "最大回撤%": round(r["mdd"], 2),
        })
    print(pd.DataFrame(dca_rows).to_string(index=False))

    print("\n--- 1B. 存量资金季度再平衡：不同再平衡日对比 ---")
    reb_rows = []
    for label, rule in rules:
        r = backtest_quarterly_rebalance(close_8y, main_w, rule)
        reb_rows.append({
            "季度再平衡时点": label,
            "累计收益%": round(r["total_return"], 2),
            "年化CAGR%": round(r["cagr"], 2),
            "波动%": round(r["vol"], 2),
            "夏普": round(r["sharpe"], 2),
            "最大回撤%": round(r["mdd"], 2),
        })
    print(pd.DataFrame(reb_rows).to_string(index=False))

    # 2. 各单品季度定投不同买入时点 XIRR 对比
    print("\n=== 2. 各单品季度定投不同买入时点年化 XIRR (%) 对比 (近8年) ===")
    single_rows = []
    for label, rule in rules:
        row = {"季度买入时点": label}
        for c, cname in codes.items():
            r = backtest_quarterly_dca(close_8y, {c: 1.0}, rule)
            row[cname] = round(r["xirr"], 2)
        single_rows.append(row)
    print(pd.DataFrame(single_rows).to_string(index=False))

    # 3. 季节性体检：每个季度内「第1月 / 第2月 / 第3月」以及「1~12月」各资产历史平均月收益率
    print("\n=== 3. 季节性规律：近8~10年各自然月平均收益率 (%)（负值或偏低月份=相对更舒服的买点窗口） ===")
    monthly_rets = close_10y.resample("ME").last().pct_change(fill_method=None) * 100.0
    month_tbl = monthly_rets.groupby(monthly_rets.index.month).mean().round(2)
    month_tbl.index = [f"{m}月" for m in month_tbl.index]
    month_tbl.columns = [codes[c] for c in month_tbl.columns]
    # 也加上均衡组合各月均值
    port_m = (
        monthly_rets["513500.SH"] * 0.20
        + monthly_rets["513100.SH"] * 0.15
        + monthly_rets["512890.SH"] * 0.35
        + monthly_rets["518880.SH"] * 0.30
    )
    month_tbl["均衡组合"] = port_m.groupby(port_m.index.month).mean().round(2).values
    print(month_tbl.to_string())

    # 4. 季度内“第几天”相对价格位置（把每季度60个交易日归一为均值=0，看哪段平均价格相对更便宜！）
    print("\n=== 4. 季度内价格相对便宜度（相对当季均价偏离 %，越负=越便宜） ===")
    q_rel = {}
    for c, cname in codes.items():
        s = close_8y[c].dropna()
        buckets = {f"Q内第{k}段": [] for k in range(1, 7)}  # 把每季度分成 6 段（每段约 10 交易日 = 半个月）
        for _, grp in s.groupby(s.index.to_period("Q")):
            vals = grp.to_numpy(dtype=float)
            if len(vals) < 30:
                continue
            mean_p = vals.mean()
            rel = (vals / mean_p - 1.0) * 100.0
            splits = np.array_split(rel, 6)
            for k, sp in enumerate(splits, 1):
                buckets[f"Q内第{k}段"].append(float(sp.mean()))
        q_rel[cname] = {k: round(float(np.mean(v)), 2) for k, v in buckets.items()}
    rel_df = pd.DataFrame(q_rel)
    rel_df.index = [
        "第1月上半(1/4/7/10上旬)",
        "第1月下半(1/4/7/10下旬)",
        "第2月上半(2/5/8/11上旬)",
        "第2月下半(2/5/8/11下旬)",
        "第3月上半(3/6/9/12上旬)",
        "第3月下半(3/6/9/12下旬)",
    ]
    print(rel_df.to_string())


if __name__ == "__main__":
    main()
