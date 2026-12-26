"""20年真实历史回测：按 PE / PB 分位点建仓（前月估值信号，使用滚动历史分位 + ETF前复权含分红净值）。

对比两个核心问题：
1. 条件未来收益：在 低估区(PE<30%) / 类似当前位置(PE 40%~65% 且 PB低位) / 高估区(PE>70%) 买入并持有 3 年 / 5 年，收益与回撤差多少？
2. 实战等待对比：当你身处“类似现在的位置（PE处于40%~70%中枢区）”手里有钱时：
   - 立刻买入长期持有
   - 死等 PE 跌到 <30%（或 <20%）低估区再买（空仓吃 2% 货基利息，真实计算等待月数与踏空成本）
   - 折中方案：立刻买 50% 底仓 + 剩余 50% 等 PE<30% 补仓（或 12 个月兜底）
"""

from __future__ import annotations

from datetime import date

import akshare as ak
import numpy as np
import pandas as pd

from etf_analyzer.client import FreeMarketClient

RF = 0.02
MONTHLY_CASH = (1.0 + RF) ** (1.0 / 12.0) - 1.0
FEE = 0.0005


import re


def _build_exact_total_return_nav(ticker: str) -> pd.Series:
    """用官方单位净值 + 历史分红明细构造严格乘法复权净值（含分红再投资，绝无负价失真）。"""
    nav_df = ak.fund_open_fund_info_em(symbol=ticker, indicator="单位净值走势").copy()
    nav_df["date"] = pd.to_datetime(nav_df["净值日期"])
    nav_df["unit_nav"] = pd.to_numeric(nav_df["单位净值"], errors="coerce")
    nav_df = nav_df.dropna(subset=["date", "unit_nav"]).drop_duplicates("date").sort_values("date").set_index("date")

    div_map: dict[pd.Timestamp, float] = {}
    try:
        div_df = ak.fund_open_fund_info_em(symbol=ticker, indicator="分红送配详情")
        if div_df is not None and not div_df.empty:
            for _, row in div_df.iterrows():
                ex_s = str(row.get("除息日", "")).strip()
                if not ex_s or ex_s in ("---", "nan", "None"):
                    continue
                m = re.search(r"(?:派现金|派|分红)[^\d]*([0-9]+(?:\.[0-9]+)?)", str(row.get("每10份分红", "")))
                if not m:
                    raise ValueError("无法解析每份派息金额")
                if m:
                    per_share_div = float(m.group(1)) / 10.0
                    dt = pd.Timestamp(ex_s)
                    div_map[dt] = div_map.get(dt, 0.0) + per_share_div
    except Exception as exc:
        raise ValueError(f"{ticker} 分红数据不可用") from exc

    # 严格按除息日做乘法红利再投资：r_t = (NAV_t + div_t) / NAV_{t-1} - 1
    unit = nav_df["unit_nav"].to_numpy(dtype=float)
    dates = nav_df.index
    tr = np.ones(len(unit), dtype=float)
    for i in range(1, len(unit)):
        d_cash = div_map.get(dates[i], 0.0)
        # 若基金拆分（单日净值骤降超 30% 且无对应大额分红），优先用日增长率列兜底
        raw_r = (unit[i] + d_cash) / unit[i - 1] - 1.0
        if raw_r < -0.25 and "日增长率" in nav_df.columns and pd.notna(nav_df["日增长率"].iloc[i]):
            raw_r = float(nav_df["日增长率"].iloc[i]) / 100.0
        tr[i] = tr[i - 1] * (1.0 + raw_r)

    return pd.Series(tr, index=dates, name="tr_nav")


def load_monthly_etf_and_valuation(
    etf_code: str,
    lg_symbol: str,
    start_year: int = 2007,
) -> pd.DataFrame:
    """将 ETF 乘法复权月度净值（含分红再投资）与乐咕乐股历史月度 PE/PB 对齐。"""
    ticker = etf_code.split(".")[0]
    tr_daily = _build_exact_total_return_nav(ticker)
    tr_daily = tr_daily.loc[tr_daily.index >= pd.Timestamp(f"{start_year}-01-01")]
    etf_monthly = tr_daily.resample("ME").last().dropna()

    pe_df = ak.stock_index_pe_lg(symbol=lg_symbol).copy()
    pb_df = ak.stock_index_pb_lg(symbol=lg_symbol).copy()
    pe_df["date"] = pd.to_datetime(pe_df["日期"])
    pb_df["date"] = pd.to_datetime(pb_df["日期"])

    # 统一对齐到自然月末
    pe_df["ym"] = pe_df["date"].dt.to_period("M")
    pb_df["ym"] = pb_df["date"].dt.to_period("M")
    etf_m = etf_monthly.to_frame("etf_close")
    etf_m["ym"] = etf_m.index.to_period("M")

    merged = (
        etf_m.merge(
            pe_df[["ym", "滚动市盈率", "等权滚动市盈率", "静态市盈率"]],
            on="ym",
            how="inner",
        )
        .merge(pb_df[["ym", "市净率", "等权市净率"]], on="ym", how="inner")
        .drop_duplicates(subset=["ym"], keep="last")
        .sort_values("ym")
        .reset_index(drop=True)
    )
    merged["month"] = merged["ym"].astype(str)

    # 前月估值信号：用截至当月的过去 60 个月（5年）滚动历史计算 PE/PB 分位点
    for col, out_col in [
        ("滚动市盈率", "pe_pct_5y"),
        ("等权滚动市盈率", "pe_eq_pct_5y"),
        ("市净率", "pb_pct_5y"),
        ("等权市净率", "pb_eq_pct_5y"),
    ]:
        vals = merged[col].to_numpy(dtype=float)
        pcts = np.full(len(vals), np.nan)
        for i in range(59, len(vals)):
            win = vals[max(0, i - 59) : i + 1]
            pcts[i] = float((win <= vals[i]).mean()) * 100.0
        merged[out_col] = pcts

    # 同样计算近 10 年（120个月，满 120 个月）滚动分位作为稳健性参考
    for col, out_col in [("滚动市盈率", "pe_pct_10y"), ("市净率", "pb_pct_10y")]:
        vals = merged[col].to_numpy(dtype=float)
        pcts = np.full(len(vals), np.nan)
        for i in range(119, len(vals)):
            win = vals[max(0, i - 119) : i + 1]
            pcts[i] = float((win <= vals[i]).mean()) * 100.0
        merged[out_col] = pcts

    if not merged["ym"].diff().iloc[1:].map(lambda d: d.n == 1).all():
        raise ValueError("估值或净值月份不连续")
    return merged


def analyze_index_valuation(df: pd.DataFrame, title: str, *, hold_months: int = 36) -> None:
    print(f"\n==================== {title} ({df['month'].iloc[0]} ~ {df['month'].iloc[-1]}, 共 {len(df)} 月) ====================")
    latest = df.iloc[-1]
    print(
        f"最新({latest['month']}): PE_TTM={latest['滚动市盈率']:.2f} (5年分位 {latest['pe_pct_5y']:.1f}%, 10年分位 {latest['pe_pct_10y']:.1f}%) | "
        f"PB={latest['市净率']:.2f} (5年分位 {latest['pb_pct_5y']:.1f}%, 10年分位 {latest['pb_pct_10y']:.1f}%)"
    )

    print("以前月估值在次月末模拟成交。重叠持有窗口不独立，月度回撤不含月内低点。")
    prices = df["etf_close"].to_numpy(dtype=float)
    pe_pct = df["pe_pct_5y"].shift(1).to_numpy(dtype=float)
    pb_pct = df["pb_pct_5y"].shift(1).to_numpy(dtype=float)

    # 计算每个起点持有 hold_months 的未来年化收益与持有期最大回撤
    records = []
    for i in range(len(df) - hold_months):
        if np.isnan(pe_pct[i]) or np.isnan(pb_pct[i]):
            continue
        seg = prices[i : i + hold_months + 1]
        tot = seg[-1] / seg[0] - 1.0
        cagr = (1.0 + tot) ** (12.0 / hold_months) - 1.0
        cummax = np.maximum.accumulate(seg)
        mdd = float(np.min(seg / cummax - 1.0))

        # 分区定义（按滚动 5 年 PE 分位）
        if pe_pct[i] < 30:
            zone = "1.低估区 (PE分位<30%)"
        elif pe_pct[i] <= 65:
            zone = "2.中枢区/类似现在 (PE 30%~65%)"
        else:
            zone = "3.偏高区 (PE分位>65%)"

        # 更细分：低PE+低PB vs 中PE+低PB
        if pe_pct[i] < 30 and pb_pct[i] < 30:
            combo_zone = "A.双低估 (PE<30%且PB<30%)"
        elif 35 <= pe_pct[i] <= 65 and pb_pct[i] < 35:
            combo_zone = "B.类似现在 (PE中枢+PB低位)"
        elif 35 <= pe_pct[i] <= 65 and pb_pct[i] >= 35:
            combo_zone = "C.双中枢 (PE中枢+PB中高)"
        elif pe_pct[i] > 65:
            combo_zone = "D.高PE区 (PE>65%)"
        else:
            combo_zone = "E.其他"

        records.append({
            "idx": i,
            "month": df["month"].iloc[i],
            "pe_pct": pe_pct[i],
            "pb_pct": pb_pct[i],
            "cagr": cagr,
            "tot": tot,
            "mdd": mdd,
            "zone": zone,
            "combo_zone": combo_zone,
        })
    rec_df = pd.DataFrame(records)

    print(f"\n--- 视角A1：按入场时【PE 5年分位】统计未来持有 {hold_months//12} 年表现 ---")
    g1 = rec_df.groupby("zone").agg(
        样本月数=("cagr", "count"),
        平均年化=("cagr", lambda s: round(s.mean() * 100, 2)),
        中位年化=("cagr", lambda s: round(s.median() * 100, 2)),
        正收益胜率=("cagr", lambda s: round((s > 0).mean() * 100, 1)),
        最差10分位年化=("cagr", lambda s: round(np.percentile(s, 10) * 100, 2)),
        平均最大回撤=("mdd", lambda s: round(s.mean() * 100, 2)),
    )
    print(g1.to_string())

    print(f"\n--- 视角A2：按【PE + PB 组合区间】统计未来持有 {hold_months//12} 年表现 ---")
    g2 = rec_df.groupby("combo_zone").agg(
        样本月数=("cagr", "count"),
        平均年化=("cagr", lambda s: round(s.mean() * 100, 2)),
        中位年化=("cagr", lambda s: round(s.median() * 100, 2)),
        正收益胜率=("cagr", lambda s: round((s > 0).mean() * 100, 1)),
        平均最大回撤=("mdd", lambda s: round(s.mean() * 100, 2)),
    )
    print(g2.to_string())

    # --- 视角 B：实战等待回测！限定起点为“类似现在的位置 (PE 分位 40%~70%)” ---
    # 对比从这个起点出发、总考察期 3 年 & 5 年：立刻买入 vs 等 PE<30% 再买 vs 等 PE<20% 再买 vs 50%底仓+等PE<30%补(12月兜底)
    for horizon in (36, 60):
        start_candidates = [
            i for i in range(len(df) - horizon)
            if not np.isnan(pe_pct[i]) and 40.0 <= pe_pct[i] <= 70.0
        ]
        if len(start_candidates) < 5:
            continue

        def sim_from(i0: int, mode: str) -> dict[str, float]:
            cash = 1.0
            shares = 0.0
            bought = False
            wait_m = 0
            navs = []
            for step in range(horizon + 1):
                t = i0 + step
                px = prices[t]
                if step > 0:
                    cash *= 1.0 + MONTHLY_CASH
                if mode == "now":
                    if step == 0:
                        shares = (cash * (1.0 - FEE)) / px
                        cash = 0.0
                        bought = True
                elif mode == "wait_pe30":
                    if not bought:
                        if pe_pct[t] < 30.0:
                            shares = (cash * (1.0 - FEE)) / px
                            cash = 0.0
                            bought = True
                            wait_m = step
                elif mode == "wait_pe20":
                    if not bought:
                        if pe_pct[t] < 20.0:
                            shares = (cash * (1.0 - FEE)) / px
                            cash = 0.0
                            bought = True
                            wait_m = step
                elif mode == "wait_pe30_pb30":
                    if not bought:
                        if pe_pct[t] < 30.0 and pb_pct[t] < 30.0:
                            shares = (cash * (1.0 - FEE)) / px
                            cash = 0.0
                            bought = True
                            wait_m = step
                elif mode == "hybrid_pe30_12m":
                    if step == 0:
                        buy = cash * 0.5
                        shares += (buy * (1.0 - FEE)) / px
                        cash -= buy
                    elif not bought and (pe_pct[t] < 30.0 or step == 12):
                        shares += (cash * (1.0 - FEE)) / px
                        cash = 0.0
                        bought = True
                        wait_m = step
                navs.append(cash + shares * px)
            nav_arr = np.array(navs)
            tot = nav_arr[-1] - 1.0
            cagr = (1.0 + tot) ** (12.0 / horizon) - 1.0
            mdd = float(np.min(nav_arr / np.maximum.accumulate(nav_arr).clip(min=1.) - 1.0))
            return {
                "cagr": cagr,
                "mdd": mdd,
                "bought": 1.0 if bought else 0.0,
                "wait_m": float(wait_m if bought else horizon),
            }

        print(f"\n--- 视角B：身处【类似现在位置 PE 40%~70%】出发，总考察期 {horizon//12} 年（共 {len(start_candidates)} 个历史起点，空仓计2%货基） ---")
        b_rows = []
        base_cagrs = None
        for m_label, mode in [
            ("现在位置直接满仓持有", "now"),
            ("50%底仓 + 等PE<30%补(1年兜底)", "hybrid_pe30_12m"),
            ("空仓死等 PE分位<30% 再买", "wait_pe30"),
            ("空仓死等 PE<30%且PB<30% 再买", "wait_pe30_pb30"),
            ("空仓死等 PE分位<20% 再买", "wait_pe20"),
        ]:
            rs = [sim_from(i0, mode) for i0 in start_candidates]
            cagrs = np.array([r["cagr"] for r in rs])
            mdds = np.array([r["mdd"] for r in rs])
            boughts = np.array([r["bought"] for r in rs])
            waits = np.array([r["wait_m"] for r in rs])
            if base_cagrs is None:
                base_cagrs = cagrs
            beat = float((cagrs > base_cagrs).mean()) * 100
            b_rows.append({
                "决策方式": m_label,
                "平均年化%": round(float(cagrs.mean()) * 100, 2),
                "中位年化%": round(float(np.median(cagrs)) * 100, 2),
                "平均最大回撤%": round(float(mdds.mean()) * 100, 2),
                "跑赢直接买%": round(beat, 1),
                "期内等到概率%": round(float(boughts.mean()) * 100, 1),
                "平均等待月数": round(float(waits.mean()), 1),
            })
        print(pd.DataFrame(b_rows).to_string(index=False))


def main() -> None:
    df_div = load_monthly_etf_and_valuation("510880.SH", "上证红利", start_year=2007)
    analyze_index_valuation(df_div, "上证红利ETF (510880.SH，前复权含分红 + 20年PE/PB)", hold_months=36)

    df_300 = load_monthly_etf_and_valuation("510300.SH", "沪深300", start_year=2012)
    analyze_index_valuation(df_300, "沪深300ETF (510300.SH，前复权含分红 + 14年PE/PB)", hold_months=36)


if __name__ == "__main__":
    main()
