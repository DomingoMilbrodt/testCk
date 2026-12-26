"""图表可视化与 Markdown 研究报告生成模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf_analyzer.analysis import AnalysisBundle, compute_drawdown_series
from etf_analyzer.backtest import BacktestResult
from etf_analyzer.data import MarketDataset

BROAD_COLOR = "#2563EB"
DIVIDEND_COLOR = "#DC2626"
ACCENT_COLORS = [
    "#2563EB",
    "#DC2626",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#374151",
    "#DB2777",
    "#65A30D",
    "#9333EA",
]


def configure_chinese_font() -> str | None:
    """自动检测并配置支持中文的 matplotlib 字体。"""
    preferred = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "PingFang SC",
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen: str | None = None
    for name in preferred:
        if name in available:
            chosen = name
            break
    if chosen is None:
        # 检查系统 OpenType/TTC 字体文件（matplotlib 有时不默认索引 .ttc）
        for font_path in (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        ):
            if Path(font_path).exists():
                fm.fontManager.addfont(font_path)
                chosen = fm.FontProperties(fname=font_path).get_name()
                break

    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def _fmt_pct(val: Any) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val) * 100:.2f}%"


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val):.{digits}f}"


def _df_to_markdown(df: pd.DataFrame) -> str:
    """无外部 tabulate 依赖的简洁 Markdown 表格渲染器。"""
    if df.empty:
        return "_暂无数据_"
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _plot_category_nav(analysis: AnalysisBundle, out_path: Path) -> None:
    nav_df = analysis.category_nav
    if nav_df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    color_map = {"宽基ETF等权": BROAD_COLOR, "红利ETF等权": DIVIDEND_COLOR}

    for col in nav_df.columns:
        s = nav_df[col].dropna()
        if s.empty:
            continue
        norm = s / s.iloc[0]
        color = color_map.get(col, "#374151")
        ax1.plot(norm.index, norm.values, label=col, linewidth=2.0, color=color)
        dd = compute_drawdown_series(norm) * 100.0
        ax2.fill_between(dd.index, dd.values, 0, alpha=0.22, color=color, label=col)
        ax2.plot(dd.index, dd.values, linewidth=1.2, color=color)

    ax1.set_title("A股宽基 ETF 等权 vs 红利 ETF 等权：累计净值与回撤对比", fontsize=13, pad=10)
    ax1.set_ylabel("归一化净值 (起点=1.0)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    ax2.set_ylabel("动态回撤 (%)")
    ax2.set_xlabel("交易日期")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_risk_return_scatter(analysis: AnalysisBundle, out_path: Path) -> None:
    df = analysis.etf_metrics.dropna(subset=["ann_volatility", "cagr"]).copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    for cat_key, color, label in (
        ("broad", BROAD_COLOR, "宽基ETF"),
        ("dividend", DIVIDEND_COLOR, "红利ETF"),
        ("global", "#059669", "跨境/黄金ETF"),
    ):
        sub = df[df["category_key"] == cat_key]
        if sub.empty:
            continue
        ax.scatter(
            sub["ann_volatility"] * 100.0,
            sub["cagr"] * 100.0,
            s=115,
            alpha=0.88,
            color=color,
            edgecolors="white",
            linewidth=1.0,
            label=label,
            zorder=3,
        )

    # 碰撞避让：基于已放置标签的近似数据坐标选择无重叠偏移方向
    x_min, x_max = float(df["ann_volatility"].min() * 100.0), float(df["ann_volatility"].max() * 100.0)
    y_min, y_max = float(df["cagr"].min() * 100.0), float(df["cagr"].max() * 100.0)
    x_span = max(x_max - x_min, 5.0)
    y_span = max(y_max - y_min, 5.0)

    placed_labels: list[tuple[float, float]] = []
    offsets = [(8, 5), (8, -14), (8, 16), (-125, 5), (-125, -14), (24, -22)]
    for _, row in df.sort_values("cagr", ascending=False).iterrows():
        x = float(row["ann_volatility"] * 100.0)
        y = float(row["cagr"] * 100.0)
        chosen_dx, chosen_dy = offsets[0]
        for dx, dy in offsets:
            lx = x + (dx / 55.0) * (x_span / 10.0)
            ly = y + (dy / 30.0) * (y_span / 10.0)
            if all(abs(lx - px) > x_span * 0.14 or abs(ly - py) > y_span * 0.065 for px, py in placed_labels):
                chosen_dx, chosen_dy = dx, dy
                placed_labels.append((lx, ly))
                break
        else:
            placed_labels.append((x, y))

        ax.annotate(
            f"{row['short_name']} ({row['thscode']})",
            (x, y),
            xytext=(chosen_dx, chosen_dy),
            textcoords="offset points",
            fontsize=8.5,
            va="bottom" if chosen_dy >= 0 else "top",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.6} if abs(chosen_dy) > 8 or chosen_dx < 0 else None,
        )

    ax.axhline(0, color="#6B7280", linestyle=":", linewidth=1.0)
    ax.set_xlim(x_min - 1.5, x_max + 4.5)
    ax.set_ylim(y_min - 2.2, y_max + 2.6)
    ax.set_title("风险-收益散点图：年化波动率 vs 年化收益率 (CAGR)", fontsize=13, pad=10)
    ax.set_xlabel("年化波动率 (%)")
    ax.set_ylabel("年化收益率 CAGR (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_annual_returns(analysis: AnalysisBundle, out_path: Path) -> None:
    ann = analysis.annual_returns
    cols = [c for c in ("宽基ETF等权", "红利ETF等权") if c in ann.columns]
    if ann.empty or not cols:
        return

    fig, ax = plt.subplots(figsize=(10, 5.2))
    years = [str(y) for y in ann.index]
    x = np.arange(len(years))
    width = 0.36
    color_map = {"宽基ETF等权": BROAD_COLOR, "红利ETF等权": DIVIDEND_COLOR}

    for idx, col in enumerate(cols):
        offset = (idx - (len(cols) - 1) / 2.0) * width
        vals = ann[col].fillna(0.0).to_numpy(dtype=float) * 100.0
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=col,
            color=color_map.get(col, ACCENT_COLORS[idx]),
            alpha=0.9,
        )
        for bar, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            y_pos = v + (0.6 if v >= 0 else -0.6)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{v:.1f}%",
                ha="center",
                va=va,
                fontsize=8.5,
            )

    ax.axhline(0, color="#374151", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("年度收益率 (%)")
    ax.set_title("分自然年度收益对比：宽基 ETF 等权 vs 红利 ETF 等权", fontsize=13, pad=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_correlation_heatmap(
    dataset: MarketDataset, analysis: AnalysisBundle, out_path: Path
) -> None:
    corr = analysis.correlation
    if corr.empty or len(corr) < 2:
        return

    name_map = {etf.thscode: f"{etf.short_name}\n{etf.thscode}" for etf in dataset.etfs}
    labels = [name_map.get(c, c) for c in corr.columns]
    mat = corr.to_numpy(dtype=float)

    size = max(7.0, 0.72 * len(labels) + 2.0)
    fig, ax = plt.subplots(figsize=(size, size * 0.88))
    im = ax.imshow(mat, cmap="RdYlBu_r", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = mat[i, j]
            if np.isnan(val):
                continue
            txt_color = "white" if val > 0.75 or val < 0.25 else "#111827"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)

    ax.set_title("宽基 ETF 与红利 ETF 日收益率相关性矩阵", fontsize=13, pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson 相关系数")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_strategy_backtest(
    backtest_results: dict[str, BacktestResult], out_path: Path
) -> None:
    if not backtest_results:
        return

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    for idx, (name, res) in enumerate(backtest_results.items()):
        s = res.nav.dropna()
        if s.empty:
            continue
        norm = s
        color = ACCENT_COLORS[idx % len(ACCENT_COLORS)]
        ls = "--" if res.strategy_type == "ma_trend" else "-"
        ax1.plot(norm.index, norm.values, label=name, linewidth=1.8, linestyle=ls, color=color)
        dd = res.drawdown * 100.0
        ax2.plot(dd.index, dd.values, label=name, linewidth=1.2, linestyle=ls, alpha=0.85, color=color)

    ax1.set_title("历史行情策略回测：累计净值与动态回撤对比（含交易成本）", fontsize=13, pad=10)
    ax1.set_ylabel("策略净值 (起点=1.0)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=True)

    ax2.set_ylabel("回撤 (%)")
    ax2.set_xlabel("交易日期")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_report(
    dataset: MarketDataset,
    analysis: AnalysisBundle,
    backtest_results: dict[str, BacktestResult],
    strategy_summary: pd.DataFrame,
    dca_summary: pd.DataFrame,
    *,
    output_dir: str | Path = "outputs",
    fee_bps: float = 5.,
    dca_amount: float = 1000.,
) -> Path:
    """导出 CSV 数据、渲染可视化图表并生成 Markdown 综合研究报告。"""
    out_root = Path(output_dir)
    charts_dir = out_root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    configure_chinese_font()

    # 1. 保存结构化 CSV 结果
    analysis.etf_metrics.to_csv(out_root / "etf_metrics.csv", index=False)
    analysis.category_metrics.to_csv(out_root / "category_metrics.csv", index=False)
    analysis.annual_returns.to_csv(out_root / "annual_returns.csv")
    analysis.correlation.to_csv(out_root / "correlation.csv")
    analysis.dividend_summary.to_csv(out_root / "dividend_summary.csv", index=False)
    strategy_summary.to_csv(out_root / "strategy_summary.csv", index=False)
    dca_summary.to_csv(out_root / "dca_summary.csv", index=False)

    # 2. 渲染图表
    chart_files = {
        "category_nav": charts_dir / "category_nav.png",
        "risk_return": charts_dir / "risk_return_scatter.png",
        "annual_returns": charts_dir / "annual_returns.png",
        "correlation": charts_dir / "correlation_heatmap.png",
        "strategy_backtest": charts_dir / "strategy_backtest.png",
    }
    _plot_category_nav(analysis, chart_files["category_nav"])
    _plot_risk_return_scatter(analysis, chart_files["risk_return"])
    _plot_annual_returns(analysis, chart_files["annual_returns"])
    _plot_correlation_heatmap(dataset, analysis, chart_files["correlation"])
    _plot_strategy_backtest(backtest_results, chart_files["strategy_backtest"])

    # 3. 格式化 Markdown 表格
    etf_display = pd.DataFrame(
        {
            "代码": analysis.etf_metrics["thscode"],
            "简称": analysis.etf_metrics["short_name"],
            "类别": analysis.etf_metrics["category"],
            "跟踪指数": analysis.etf_metrics["benchmark"],
            "累计收益": analysis.etf_metrics["total_return"].map(_fmt_pct),
            "年化收益(CAGR)": analysis.etf_metrics["cagr"].map(_fmt_pct),
            "年化波动率": analysis.etf_metrics["ann_volatility"].map(_fmt_pct),
            "夏普比率": analysis.etf_metrics["sharpe"].map(_fmt_num),
            "最大回撤": analysis.etf_metrics["max_drawdown"].map(_fmt_pct),
            "卡玛比率": analysis.etf_metrics["calmar"].map(_fmt_num),
            "日均成交额(亿)": analysis.etf_metrics["avg_daily_turnover_yi"].map(_fmt_num),
        }
    )

    cat_display = pd.DataFrame(
        {
            "等权组合": analysis.category_metrics["basket"],
            "区间": analysis.category_metrics["start_date"].fillna("") + " ~ " + analysis.category_metrics["end_date"].fillna(""),
            "累计收益": analysis.category_metrics["total_return"].map(_fmt_pct),
            "年化收益(CAGR)": analysis.category_metrics["cagr"].map(_fmt_pct),
            "年化波动率": analysis.category_metrics["ann_volatility"].map(_fmt_pct),
            "夏普比率": analysis.category_metrics["sharpe"].map(_fmt_num),
            "索提诺比率": analysis.category_metrics["sortino"].map(_fmt_num),
            "最大回撤": analysis.category_metrics["max_drawdown"].map(_fmt_pct),
            "卡玛比率": analysis.category_metrics["calmar"].map(_fmt_num),
        }
    )

    ann_cols = [c for c in ("宽基ETF等权", "红利ETF等权") if c in analysis.annual_returns.columns]
    ann_display = pd.DataFrame()
    if ann_cols:
        ann_display["年份"] = analysis.annual_returns.index.astype(str)
        for c in ann_cols:
            ann_display[c] = analysis.annual_returns[c].map(_fmt_pct).values
        if "宽基ETF等权" in ann_cols and "红利ETF等权" in ann_cols:
            spread = analysis.annual_returns["红利ETF等权"] - analysis.annual_returns["宽基ETF等权"]
            ann_display["红利超额(红利-宽基)"] = spread.map(_fmt_pct).values

    strat_display = pd.DataFrame()
    if not strategy_summary.empty:
        strat_display = pd.DataFrame(
            {
                "策略名称": strategy_summary["strategy"],
                "回测区间": strategy_summary["start_date"].fillna("") + " ~ " + strategy_summary["end_date"].fillna(""),
                "累计收益": strategy_summary["total_return"].map(_fmt_pct),
                "年化收益": strategy_summary["cagr"].map(_fmt_pct),
                "年化波动率": strategy_summary["ann_volatility"].map(_fmt_pct),
                "夏普比率": strategy_summary["sharpe"].map(_fmt_num),
                "最大回撤": strategy_summary["max_drawdown"].map(_fmt_pct),
                "卡玛比率": strategy_summary["calmar"].map(_fmt_num),
                "累计换手": strategy_summary["total_turnover"].map(_fmt_num),
            }
        )

    dca_display = pd.DataFrame()
    if not dca_summary.empty:
        dca_display = pd.DataFrame(
            {
                "代码": dca_summary["thscode"],
                "简称": dca_summary["short_name"],
                "类别": dca_summary["category"],
                "定投期数": dca_summary["periods"],
                "累计投入(元)": dca_summary["total_invested"].map(lambda v: f"{v:,.0f}"),
                "期末市值(元)": dca_summary["final_value"].map(lambda v: f"{v:,.0f}"),
                "定投累计收益率": dca_summary["dca_return"].map(_fmt_pct),
                "年化 XIRR": dca_summary["xirr"].map(_fmt_pct),
                "最大回撤": dca_summary["max_drawdown"].map(_fmt_pct),
            }
        )

    div_display = pd.DataFrame()
    if not analysis.dividend_summary.empty:
        div_display = pd.DataFrame(
            {
                "代码": analysis.dividend_summary["thscode"],
                "简称": analysis.dividend_summary["short_name"],
                "类别": analysis.dividend_summary["category"],
                "历史分红次数": analysis.dividend_summary["dividend_count"].fillna("-"),
                "累计每10份派现(元)": analysis.dividend_summary["dividend_total"].map(lambda v: _fmt_num(v, 4)),
                "最近除息日": analysis.dividend_summary["latest_ex_date"].fillna("-"),
                "最近每10份派现(元)": analysis.dividend_summary["latest_per_10_cash"].map(lambda v: _fmt_num(v, 4)),
            }
        )

    corr_s = analysis.correlation_summary
    adjust_label = {
        "estimated_tr": "腾讯加法前复权还原 + 除息日现金再投估算，拆并份额沿用行情源处理。未核验官方全收益序列",
        "qfq": "前复权 (qfq，已包含历史分红除权调整)",
        "hfq": "后复权 (hfq)",
    }.get(dataset.adjust, "不复权")
    report_lines = [
        "# A股宽基 ETF 与红利 ETF 历史行情分析与回测报告",
        "",
        "## 数据口径与说明",
        "- **数据来源**：免费开源 [AKShare](https://github.com/akfamily/akshare)（腾讯财经前复权日线 + 天天基金历史分红，无需 API Key）",
        f"- **行情口径**：场内 ETF 日线 (`1d`) — {adjust_label}",
        f"- **数据区间**：`{dataset.start_date}` 至 `{dataset.end_date}`",
        f"- **拉取时间**：`{dataset.fetched_at or '本地缓存'}`",
        "- **免责声明**：本报告仅用于量化研究与历史数据回测分析，**不构成任何投资建议**。历史业绩不代表未来表现。",
        "",
        "## 一、类别整体对比：宽基 ETF vs 红利 ETF",
        "",
        _df_to_markdown(cat_display),
        "",
        "![宽基 vs 红利等权净值与回撤](charts/category_nav.png)",
        "",
        "### 分年度收益率对比（首尾年份可能不完整）",
        "",
        _df_to_markdown(ann_display),
        "",
        "![分年度收益率对比](charts/annual_returns.png)",
        "",
        "## 二、标的池个体表现明细",
        "",
        _df_to_markdown(etf_display),
        "",
        "![风险收益散点图](charts/risk_return_scatter.png)",
        "",
        "## 三、相关性与分散化特征",
        "",
        f"- 宽基 ETF 内部平均相关系数：`{_fmt_num(corr_s.get('broad_intra_corr'), 3)}`",
        f"- 红利 ETF 内部平均相关系数：`{_fmt_num(corr_s.get('dividend_intra_corr'), 3)}`",
        f"- **宽基 ETF vs 红利 ETF 跨类别平均相关系数**：`{_fmt_num(corr_s.get('broad_vs_dividend_corr'), 3)}`",
        "",
        "![相关性热力图](charts/correlation_heatmap.png)",
        "",
        "## 四、分红记录概览",
        "",
        _df_to_markdown(div_display),
        "",
        "## 五、历史行情策略回测对比",
        "",
        "使用所选标的共同交易日。样本足够时留出 61 日预热，统一建仓日。信号最晚使用前一交易日数据，收盘成交，原持仓享有当日涨跌。",
        f"费率为单边 {fee_bps:g} 基点，按成交比例估算，期末按市值计。允许零碎份额，未设最低佣金或溢价过滤。年化收益按实际天数计算，波动率按 252 日折算。动量仅含宽基和红利。",
        "",
        _df_to_markdown(strat_display),
        "",
        "![策略回测净值与回撤对比](charts/strategy_backtest.png)",
        "",
        "## 六、月度定投 (DCA) 回测对比",
        "",
        f"从样本首日开始，每月首个可用交易日投入 ¥{dca_amount:,.2f}，单边 {fee_bps:g} 基点。XIRR 按实际现金流计算，最大回撤基于剔除入金的时间加权净值。",
        "",
        _df_to_markdown(dca_display),
        "",
    ]

    if not ann_cols:
        report_lines = report_lines[:report_lines.index("## 一、类别整体对比：宽基 ETF vs 红利 ETF")] + report_lines[report_lines.index("## 二、标的池个体表现明细"):]
    if len(analysis.correlation) < 2:
        report_lines = [line for line in report_lines if "correlation_heatmap.png" not in line]
    report_path = out_root / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return report_path
