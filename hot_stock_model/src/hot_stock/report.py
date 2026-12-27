"""热点股票走势模型：高清中文图表渲染与 Markdown 深度研究报告生成。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hot_stock.model import HotStockAnalysisResult, ModelEvaluation


def configure_chinese_font() -> str | None:
    preferred = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "PingFang SC",
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Micro Hei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen: str | None = None
    for name in preferred:
        if name in available:
            chosen = name
            break
    if chosen is None:
        for fp in (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        ):
            if Path(fp).exists():
                fm.fontManager.addfont(fp)
                chosen = fm.FontProperties(fname=fp).get_name()
                break
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_暂无数据_"
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            val = row[c]
            if pd.isna(val):
                cells.append("-")
            else:
                cells.append(str(val).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _plot_outcome_distribution(res: HotStockAnalysisResult, out_path: Path) -> None:
    t250 = res.tier_distribution_250d
    t60 = res.tier_distribution_60d
    if t250.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    colors = ["#6B7280", "#3B82F6", "#059669", "#F59E0B", "#EA580C", "#DC2626"]

    # 左图：250日最大涨幅层级占比
    x = np.arange(len(t250))
    bars = ax1.bar(x, t250["占比%"], color=colors[: len(t250)], alpha=0.9)
    for bar, pct, cnt in zip(bars, t250["占比%"], t250["事件数"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            pct + 0.8,
            f"{pct:.1f}%\n({cnt})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(t250["走势层级"], rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("占比 (%)")
    ax1.set_title("5日两板触发后 1 年内最大涨幅分层（成熟队列）", fontsize=12, pad=10)
    ax1.set_ylim(0, max(float(t250["占比%"].max()) * 1.24, 15))
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 右图：60日 vs 250日最大涨幅对比（核实“无后续行情”比例）
    mature = res.events[res.events["fwd_days"] >= 250]
    g250 = mature["max_gain_250d"].dropna().clip(lower=-0.2, upper=5.0) * 100.0
    ax2.hist(g250, bins=40, color="#2563EB", alpha=0.72, edgecolor="white")
    for thresh, label, col in [
        (15, "15% 无后续线", "#6B7280"),
        (100, "100% 翻倍线", "#F59E0B"),
        (200, "200% 3倍线", "#EA580C"),
        (400, "400% 5倍线", "#DC2626"),
    ]:
        ax2.axvline(thresh, color=col, linestyle="--", linewidth=1.4, label=label)
    ax2.set_title("后续 1 年内最大涨幅分布直方图（截断于 500%）", fontsize=12, pad=10)
    ax2.set_xlabel("触发日收盘后最大涨幅 (%)")
    ax2.set_ylabel("热点事件数量")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_factor_comparison(res: HotStockAnalysisResult, out_path: Path) -> None:
    keys = [
        ("形态结构(连板vs反包)", "形态"),
        ("板块属性(10cm主板vs20cm双创)", "板块"),
        ("触发日流通市值分层", "触发日流通市值"),
        ("启动前60日位置(低位vs高位)", "启动前60日涨幅"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    for ax, (k, col) in zip(axes.ravel(), keys):
        tbl = res.factor_tables.get(k)
        if tbl is None or tbl.empty:
            continue
        x = np.arange(len(tbl))
        w = 0.36
        b1 = ax.bar(x - w / 2, tbl["翻倍股(>=100%)%"], width=w, color="#DC2626", alpha=0.88, label="翻倍率(>=100%)")
        b2 = ax.bar(x + w / 2, tbl["无后续行情(<15%)%"], width=w, color="#6B7280", alpha=0.82, label="60日无后续(<15%)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 0.6,
                        f"{h:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(tbl[col], rotation=18, ha="right", fontsize=8.5)
        ax.set_title(k, fontsize=11.5, pad=8)
        ax.set_ylabel("概率 (%)")
        ymax = max(
            float(tbl["翻倍股(>=100%)%"].max()),
            float(tbl["无后续行情(<15%)%"].max()),
        )
        ax.set_ylim(0, max(ymax * 1.25, 10))
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("单因子拆解：哪些特征更容易走出翻倍大牛 vs 沦为无后续行情", fontsize=13.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_model_oos(model_eval: ModelEvaluation | None, out_path: Path) -> None:
    if model_eval is None or model_eval.quintile_table.empty:
        return
    q = model_eval.quintile_table
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    x = np.arange(len(q))
    w = 0.36

    b1 = ax1.bar(x - w / 2, q["翻倍率(>=100%)%"], width=w, color="#DC2626", alpha=0.9, label="样本外真实翻倍率(>=100%)")
    b2 = ax1.bar(x + w / 2, q["无后续(<15%)%"], width=w, color="#6B7280", alpha=0.82, label="样本外60日无后续(<15%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(q["样本外模型分层"], fontsize=9)
    ax1.set_ylabel("样本外占比 (%)")
    ax1.set_title(
        f"走势模型样本外五分位检验 ({model_eval.test_period})\n"
        f"LR AUC={model_eval.lr_auc:.3f} | HGB AUC={model_eval.hgb_auc:.3f}",
        fontsize=11,
        pad=10,
    )
    ymax = max(
        float(q["翻倍率(>=100%)%"].max()),
        float(q["无后续(<15%)%"].max()),
    )
    ax1.set_ylim(0, max(ymax * 1.28, 15))
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 右图：特征标准化系数 Top 12
    top_f = model_eval.feature_coefs.head(12).iloc[::-1]
    colors = ["#DC2626" if v > 0 else "#2563EB" for v in top_f["std_coef"]]
    ax2.barh(top_f["label"], top_f["std_coef"], color=colors, alpha=0.88)
    ax2.axvline(0, color="#374151", linewidth=0.9)
    ax2.set_xlabel("标准化逻辑回归系数（红=正向助推翻倍 / 蓝=负向抑制翻倍）")
    ax2.set_title("翻倍潜力核心驱动因子权重 (Top 12)", fontsize=11.5, pad=10)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_yearly_comparison(res: HotStockAnalysisResult, out_path: Path) -> None:
    yr = res.yearly_summary
    if yr.empty:
        return
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    x = np.arange(len(yr))
    w = 0.25
    b1 = ax.bar(x - w, yr["无后续行情(<15%)%"], width=w, color="#6B7280", label="60日无后续(<15%)")
    b2 = ax.bar(x, yr["翻倍股(>=100%)%"], width=w, color="#F59E0B", label="翻倍股(>=100%)")
    b3 = ax.bar(x + w, yr["3倍股(>=200%)%"], width=w, color="#DC2626", label="3倍股(>=200%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(y)}年\n(n={int(n)})" for y, n in zip(yr["触发年份"], yr["样本数"])])
    ax.set_ylabel("占比 (%)")
    ax.set_title("近三年分年度对比：翻倍股/3倍股产出率 vs 无后续行情率", fontsize=12.5, pad=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_hot_stock_report(
    res: HotStockAnalysisResult,
    *,
    scan_meta: dict[str, Any],
    output_dir: str | Path = "outputs",
) -> Path:
    """导出结构化 CSV、高清中文图表与 Markdown 综合研究报告。"""
    out_root = Path(output_dir)
    charts_dir = out_root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    configure_chinese_font()

    # 1. 保存 CSV 产物
    res.events.to_csv(out_root / "events_full.csv", index=False)
    res.cohort_summary.to_csv(out_root / "cohort_summary.csv", index=False)
    res.tier_distribution_250d.to_csv(out_root / "tier_distribution_250d.csv", index=False)
    res.tier_distribution_60d.to_csv(out_root / "tier_distribution_60d.csv", index=False)
    res.yearly_summary.to_csv(out_root / "yearly_summary.csv", index=False)
    res.top_multibaggers.to_csv(out_root / "top_multibaggers.csv", index=False)
    res.worst_traps.to_csv(out_root / "worst_traps.csv", index=False)
    if res.model_double is not None:
        res.model_double.quintile_table.to_csv(out_root / "model_double_oos_quintiles.csv", index=False)
        res.model_double.feature_coefs.to_csv(out_root / "model_double_feature_coefs.csv", index=False)

    # 2. 渲染图表
    _plot_outcome_distribution(res, charts_dir / "outcome_distribution.png")
    _plot_factor_comparison(res, charts_dir / "factor_comparison.png")
    _plot_yearly_comparison(res, charts_dir / "yearly_comparison.png")
    _plot_model_oos(res.model_double, charts_dir / "model_oos_quintiles.png")

    # 3. 格式化典型大牛与埋人表
    top_disp = res.top_multibaggers.copy()
    for col in ("ret_pre_60d", "max_gain_60d", "max_gain_250d", "max_gain_all"):
        top_disp[col] = top_disp[col].map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "-")
    top_disp["est_float_cap_yi_t"] = top_disp["est_float_cap_yi_t"].map(
        lambda v: f"{v:.1f}亿" if pd.notna(v) else "-"
    )
    top_disp = top_disp.rename(
        columns={
            "code": "代码",
            "name": "名称",
            "board": "板块",
            "trigger_date": "触发日期",
            "pattern": "形态",
            "est_float_cap_yi_t": "触发日流通市值",
            "ret_pre_60d": "启动前60日涨幅",
            "max_gain_60d": "60日最高涨幅",
            "max_gain_250d": "1年内最高涨幅",
            "max_gain_all": "触发后至今最高",
            "days_to_peak_250d": "达峰交易日",
        }
    )

    lines = [
        "# A股热点股票走势模型研究报告：“5个交易日内2次涨停”后续走势与多倍牛股建模",
        "",
        "## 数据口径与研究设计",
        f"- **数据来源**：免费零 Key 腾讯证券原始日线与除权除息明细（覆盖全量活跃沪深 A 股 `{scan_meta.get('scanned_stocks', '-')}` 只，已剔除 ST/*ST、退市股及次新股上市前 5 个无涨跌幅交易日）",
        f"- **扫描区间**：`{scan_meta.get('scan_start', '-')}` 至 `{scan_meta.get('scan_end', '-')}`（近 3 年完整窗口）",
        f"- **触发定义**：当日封死涨停（主板 10% / 创业板与科创板 20%，严格按除权除息昨收计算）且近 5 个交易日内涨停次数 ≥ 2；同一股票触发后设 `{scan_meta.get('cooldown_days', 60)}` 个交易日冷却期去重，共捕获 **`{len(res.events)}`** 次独立热点启动事件（涉及 `{res.events['code'].nunique()}` 只股票）。",
        "- **复权与收益口径**：全部采用基于除权除息字典重构的**乘法复权价**，统计触发日收盘后未来 60 日 / 250 日（1年）的最高涨幅、收盘收益、相对触发日的低点跌幅及次日可交易开盘介入模拟收益。",
        "- **观察期**　年度分层、因子、翻倍目标均要求观察满 250 个交易日，60 日目标要求满 60 日。个股低点跌幅相对触发收盘计算。",
        "- **模型**　沿用旧版候选队列 65% 所在日期为界，同日全部划到测试侧。只用训练集估算缩尾边界，剔除跨界标签。新数据用个股实际标签截止日，旧缓存用切分日至扫描末日全部工作日数作保守隔离。有效训练期可能明显缩短。",
        "- **限制**　股票池由扫描时活跃状态决定，历史 ST 及退市样本不完整。事件统计沿用原始扫描，二波组合另核验两次涨停。模型分数不参与二波交易。",
        "- **免责声明**：本报告仅用于历史数据量化分析与建模研究，**不构成任何投资建议**。",
        "",
        "## 一、核心全景：翻倍/3倍/5倍股有多少？完全没后续行情的有多少？",
        "",
        _df_to_md(res.cohort_summary),
        "",
        "### 1 年内最高涨幅分层分布（后续满 250 交易日）",
        "",
        _df_to_md(res.tier_distribution_250d),
        "",
        "### 60 个交易日（约 3 个月）内最高涨幅分层分布（验证短期有无后续行情）",
        "",
        _df_to_md(res.tier_distribution_60d),
        "",
        "![5日两板后续涨幅分布](charts/outcome_distribution.png)",
        "",
        "### 分年份表现对比",
        "",
        _df_to_md(res.yearly_summary),
        "",
        "![分年度翻倍与无后续对比](charts/yearly_comparison.png)",
        "",
        "## 二、单因子拆解：什么特征区分“多倍大牛”与“见顶埋人”？",
        "",
        "![单因子分层对比](charts/factor_comparison.png)",
        "",
    ]

    for title, tbl in res.factor_tables.items():
        lines.extend([f"### {title}", "", _df_to_md(tbl), ""])

    lines.extend(["## 三、热点股票走势预测模型（按日期切分，隔离训练标签窗口）", ""])
    for m_ev in (res.model_double, res.model_strong, res.model_trap):
        if m_ev is None:
            continue
        lines.extend(
            [
                f"### 模型目标：{m_ev.target_name}",
                f"- **训练集**：`{m_ev.train_period}`（n={m_ev.train_count}，正样本率 {m_ev.train_pos_rate*100:.2f}%）",
                f"- **样本外测试集**：`{m_ev.test_period}`（n={m_ev.test_count}，正样本率 {m_ev.test_pos_rate*100:.2f}%）",
                f"- **样本外判别力**：逻辑回归 `ROC-AUC = {m_ev.lr_auc:.3f}`（AP={m_ev.lr_ap:.3f}）｜梯度提升树 `ROC-AUC = {m_ev.hgb_auc:.3f}`（AP={m_ev.hgb_ap:.3f}）",
                "",
                _df_to_md(m_ev.quintile_table),
                "",
            ]
        )

    lines.extend(
        [
            "![样本外模型五分位检验与特征权重](charts/model_oos_quintiles.png)" if res.model_double else "完整标签不足，未拟合翻倍模型。",
            "",
            "## 四、近三年典型多倍大牛股案例（Top 20，按触发后 1 年内最高涨幅排序）",
            "",
            _df_to_md(top_disp),
            "",
        ]
    )

    report_path = out_root / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
