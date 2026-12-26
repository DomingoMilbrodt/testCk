"""统计分析、零未来函数回测引擎与报告生成的端到端测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etf_analyzer.analysis import analyze_universe, compute_return_metrics
from etf_analyzer.backtest import (
    backtest_buy_and_hold,
    backtest_dca,
    backtest_hybrid_plan,
    backtest_ma_trend,
    backtest_momentum_rotation,
    backtest_rebalanced_portfolio,
    backtest_risk_parity,
    run_default_backtests,
)
from etf_analyzer.data import MarketDataset, build_dataset
from etf_analyzer.report import generate_report
from etf_analyzer.universe import ETFInfo


def _make_synthetic_dataset(n_days: int = 520) -> MarketDataset:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    etfs = [
        ETFInfo("510300.SH", "华泰柏瑞沪深300ETF", "沪深300ETF", "broad", "沪深300", "大盘"),
        ETFInfo("159915.SZ", "易方达创业板ETF", "创业板ETF", "broad", "创业板指", "成长"),
        ETFInfo("510880.SH", "华泰柏瑞上证红利ETF", "上证红利ETF", "dividend", "上证红利", "红利"),
        ETFInfo("512890.SH", "华泰柏瑞红利低波ETF", "红利低波ETF", "dividend", "中证红利低波", "红利低波"),
    ]

    market_factor = rng.normal(0.0002, 0.011, size=n_days)
    value_factor = rng.normal(0.00035, 0.006, size=n_days)

    specs = {
        "510300.SH": (4.0, 1.0 * market_factor + rng.normal(0, 0.003, n_days)),
        "159915.SZ": (2.2, 1.35 * market_factor - 0.3 * value_factor + rng.normal(0, 0.006, n_days)),
        "510880.SH": (2.8, 0.45 * market_factor + 0.9 * value_factor + rng.normal(0, 0.003, n_days)),
        "512890.SH": (1.0, 0.35 * market_factor + 1.0 * value_factor + rng.normal(0, 0.0025, n_days)),
    }

    bars: dict[str, pd.DataFrame] = {}
    for code, (p0, rets) in specs.items():
        close = p0 * np.cumprod(1.0 + rets)
        df = pd.DataFrame(
            {
                "open": close * 0.998,
                "high": close * 1.008,
                "low": close * 0.992,
                "close": close,
                "volume": rng.integers(5_000_000, 30_000_000, size=n_days).astype(float),
                "turnover": close * rng.integers(5_000_000, 30_000_000, size=n_days).astype(float),
            },
            index=dates,
        )
        df.index.name = "date"
        bars[code] = df

    dividends = {
        "510880.SH": {
            "dividend_count": 4,
            "dividend_total_per_10": 4.2,
            "item": [{"ex_dividend_date": "2025-01-15", "per_ten_cash": 1.1}],
        },
        "512890.SH": {
            "dividend_count": 5,
            "dividend_total_per_10": 2.5,
            "item": [{"ex_dividend_date": "2025-01-15", "per_ten_cash": 0.5}],
        },
    }
    return build_dataset(
        etfs,
        bars,
        dividends=dividends,
        start_date=dates[0].strftime("%Y-%m-%d"),
        end_date=dates[-1].strftime("%Y-%m-%d"),
        fetched_at="2026-12-26T11:00:00+08:00",
    )


def test_metrics_known_series() -> None:
    dates = pd.bdate_range("2024-01-02", periods=253)
    # 稳定上涨后回撤 20% 再回升
    nav = pd.Series(np.linspace(1.0, 1.2, 253), index=dates)
    nav.iloc[120] = nav.iloc[119] * 0.8
    m = compute_return_metrics(nav, risk_free_rate=0.02)
    assert m["total_return"] == pytest.approx(0.2, rel=1e-4)
    assert m["cagr"] == pytest.approx(1.2 ** (365.2425 / (dates[-1] - dates[0]).days) - 1)
    assert m["max_drawdown"] == pytest.approx(-0.2, rel=1e-4)
    assert m["mdd_recovery_date"] is not None


def test_buy_and_hold_and_rebalance_fees() -> None:
    ds = _make_synthetic_dataset(260)
    bh = backtest_buy_and_hold(ds.close["510300.SH"], name="300BH", fee_rate=0.001)
    assert bh.nav.iloc[0] == pytest.approx(0.999)
    assert bh.total_fees == pytest.approx(0.001)

    rb = backtest_rebalanced_portfolio(
        ds.close,
        {"510300.SH": 0.5, "512890.SH": 0.5},
        name="50/50",
        rebalance="quarterly",
        fee_rate=0.0005,
    )
    assert len(rb.nav) == len(ds.close)
    assert rb.total_turnover >= 1.0


def test_dca_xirr_positive_on_uptrend() -> None:
    dates = pd.bdate_range("2023-01-03", periods=504)
    # 年化约 10% 的平滑上涨曲线
    daily_g = (1.10) ** (1 / 252) - 1.0
    price = pd.Series(1.0 * (1.0 + daily_g) ** np.arange(len(dates)), index=dates)
    res = backtest_dca(price, name="TestDCA", amount_per_period=1000.0, freq="monthly", fee_rate=0.0)
    assert res.extra["periods"] >= 20
    assert res.extra["final_value"] > res.extra["total_invested"]
    assert res.extra["xirr"] is not None
    assert 0.08 < res.extra["xirr"] < 0.12


def test_momentum_rotation_has_no_lookahead() -> None:
    """修改未来价格不应影响之前调仓日的选基结果。"""
    ds = _make_synthetic_dataset(200)
    res1 = backtest_momentum_rotation(
        ds.close, lookback=20, top_k=1, rebalance="monthly", trend_ma=40
    )
    # 极端篡改最后 20 个交易日价格
    modified = ds.close.copy()
    modified.iloc[-20:, 0] *= 5.0
    res2 = backtest_momentum_rotation(
        modified, lookback=20, top_k=1, rebalance="monthly", trend_ma=40
    )

    cutoff = ds.close.index[-21]
    pd.testing.assert_series_equal(
        res1.nav.loc[:cutoff], res2.nav.loc[:cutoff], check_names=False
    )


def test_ma_trend_no_lookahead() -> None:
    ds = _make_synthetic_dataset(200)
    res1 = backtest_ma_trend(ds.close["510300.SH"], name="MA1", fast_window=10, slow_window=30)
    mod_price = ds.close["510300.SH"].copy()
    mod_price.iloc[-15:] *= 3.0
    res2 = backtest_ma_trend(mod_price, name="MA2", fast_window=10, slow_window=30)
    cutoff = ds.close.index[-16]
    pd.testing.assert_series_equal(
        res1.nav.loc[:cutoff], res2.nav.loc[:cutoff], check_names=False
    )


def test_end_to_end_analysis_backtest_and_report(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(400)
    analysis = analyze_universe(ds)
    assert len(analysis.etf_metrics) == 4
    assert {"宽基ETF等权", "红利ETF等权"}.issubset(set(analysis.category_nav.columns))
    assert analysis.correlation_summary["broad_vs_dividend_corr"] is not None

    bt_results, strat_df, dca_df = run_default_backtests(ds)
    assert not strat_df.empty
    assert len(dca_df) == 4

    report_path = generate_report(
        ds, analysis, bt_results, strat_df, dca_df, output_dir=tmp_path / "out"
    )
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "A股宽基 ETF 与红利 ETF" in content
    assert "不构成任何投资建议" in content
    for chart in (
        "category_nav.png",
        "risk_return_scatter.png",
        "annual_returns.png",
        "correlation_heatmap.png",
        "strategy_backtest.png",
    ):
        chart_file = tmp_path / "out" / "charts" / chart
        assert chart_file.exists() and chart_file.stat().st_size > 5_000


def test_risk_parity_no_lookahead() -> None:
    ds = _make_synthetic_dataset(220)
    res1 = backtest_risk_parity(
        ds.close, ["510300.SH", "512890.SH"], name="RP1", vol_window=40, rebalance="quarterly"
    )
    modified = ds.close.copy()
    modified.iloc[-15:, 0] *= 3.0
    res2 = backtest_risk_parity(
        modified, ["510300.SH", "512890.SH"], name="RP2", vol_window=40, rebalance="quarterly"
    )
    cutoff = ds.close.index[-16]
    pd.testing.assert_series_equal(
        res1.nav.loc[:cutoff], res2.nav.loc[:cutoff], check_names=False
    )


def test_hybrid_plan_execution() -> None:
    ds = _make_synthetic_dataset(300)
    res = backtest_hybrid_plan(
        ds.close,
        {"510300.SH": 0.5, "512890.SH": 0.5},
        name="Hybrid5050",
        initial_capital=100_000.0,
        monthly_dca=2_000.0,
    )
    assert res.extra["total_invested"] > 100_000.0
    assert res.extra["final_wealth"] > 0.0
    assert res.extra["xirr"] is not None
    assert len(res.nav) == len(ds.close)
