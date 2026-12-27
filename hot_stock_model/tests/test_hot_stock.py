"""hot_stock_model 核心模块单元测试：除权复权、涨停识别、5日两板提取、特征与模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_stock.client import (
    StockMeta,
    parse_corporate_action,
    parse_kline_rows_to_dataframe,
)
from hot_stock.detector import detect_limit_ups, extract_double_limit_up_events
from hot_stock.features import build_event_feature_row, classify_outcome_tier
from hot_stock.model import run_hot_stock_analysis
from hot_stock.report import generate_hot_stock_report


def test_parse_corporate_action_and_multiplicative_adjustment() -> None:
    cash, bonus = parse_corporate_action({"fh_sh": "3.2", "FHcontent": "10派3.2元"})
    assert cash == pytest.approx(0.32)
    assert bonus == pytest.approx(0.0)

    cash2, bonus2 = parse_corporate_action({"FHcontent": "10派2元转5股"})
    assert cash2 == pytest.approx(0.20)
    assert bonus2 == pytest.approx(0.50)

    # 验证 10送10（股价腰斩）时，乘法复权价连续不暴跌
    rows = [
        ["2024-06-03", "10.00", "10.00", "10.00", "10.00", "1000", {}, "2.0", "1000.0"],
        ["2024-06-04", "5.00", "5.50", "5.50", "5.00", "2000", {"FHcontent": "10转10股"}, "4.0", "1100.0"],
    ]
    df = parse_kline_rows_to_dataframe(rows)
    assert df["adj_pre_close"].iloc[1] == pytest.approx(5.0)
    assert df["adj_close"].iloc[1] / df["adj_close"].iloc[0] == pytest.approx(1.10)


def test_limit_up_detection_and_double_zt_cooldown() -> None:
    dates = pd.bdate_range("2024-01-02", periods=90)
    closes = [10.0] * 90
    highs = [10.0] * 90
    lows = [9.8] * 90
    opens = [9.9] * 90

    # 第 20 天与第 22 天两次涨停（N字反包，间隔2天），第 23 天再次涨停应被冷却期过滤
    closes[20] = 11.0
    highs[20] = 11.0
    closes[21] = 10.8
    highs[21] = 11.2
    closes[22] = 11.88
    highs[22] = 11.88
    closes[23] = 13.07
    highs[23] = 13.07
    # 后续走成翻倍（最高 25.0）
    for j in range(24, 90):
        closes[j] = 13.07 + (j - 23) * 0.2
        highs[j] = closes[j] + 0.5
        lows[j] = closes[j] - 0.3
        opens[j] = closes[j] - 0.1

    rows = [
        [
            d.strftime("%Y-%m-%d"),
            f"{opens[i]:.2f}",
            f"{closes[i]:.2f}",
            f"{highs[i]:.2f}",
            f"{lows[i]:.2f}",
            "50000",
            {},
            "8.5",
            "6000.0",
        ]
        for i, d in enumerate(dates)
    ]
    df = parse_kline_rows_to_dataframe(rows)
    df_zt = detect_limit_ups(df, 0.10, ipo_cutoff_date="2025-01-01")
    assert bool(df_zt["is_limit_up"].iloc[20]) is True
    assert bool(df_zt["is_limit_up"].iloc[21]) is False
    assert bool(df_zt["is_limit_up"].iloc[22]) is True

    meta = StockMeta("sh600001", "600001", "测试股", "main", 0.10, False)
    events = extract_double_limit_up_events(
        df_zt,
        meta,
        scan_start_date="2024-01-01",
        scan_end_date="2024-12-31",
        cooldown_days=60,
    )
    assert len(events) == 1
    assert events[0].pattern == "N字反包"
    assert events[0].gap_days == 2

    feat = build_event_feature_row(df_zt, meta, events[0])
    assert feat["max_gain_250d"] > 1.0
    assert classify_outcome_tier(feat["max_gain_250d"]) == "翻倍股(100%~200%)"


def test_end_to_end_model_and_report_on_synthetic_events(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 260
    dates = pd.date_range("2024-01-05", periods=n, freq="3D")
    # 构造带真实信号强度的合成样本验证时间切分模型 AUC > 0.65
    low_pos = rng.uniform(0.05, 0.95, n)
    cap = rng.uniform(15.0, 400.0, n)
    board_20 = rng.integers(0, 2, n)
    signal = -2.2 * low_pos - 0.008 * cap + 0.8 * board_20 + rng.normal(0, 0.5, n)
    max_gain_250 = np.where(signal > -1.8, rng.uniform(1.05, 4.5, n), rng.uniform(-0.02, 0.45, n))
    max_gain_60 = np.clip(max_gain_250 * 0.55, -0.05, 3.0)

    df = pd.DataFrame(
        {
            "symbol": [f"sh600{i:03d}" for i in range(n)],
            "code": [f"600{i:03d}" for i in range(n)],
            "name": [f"测试{i}" for i in range(n)],
            "board": np.where(board_20 == 1, "chinext", "main"),
            "board_20pct": board_20,
            "trigger_date": [d.strftime("%Y-%m-%d") for d in dates],
            "trigger_year": [d.year for d in dates],
            "first_zt_date": [d.strftime("%Y-%m-%d") for d in dates],
            "pattern": np.where(rng.integers(0, 2, n) == 1, "连续二板", "N字反包"),
            "is_consecutive": rng.integers(0, 2, n),
            "gap_days": rng.integers(1, 5, n),
            "zt_count_5d": 2,
            "is_yiziban_t": rng.integers(0, 2, n),
            "is_yiziban_next": 0,
            "tradable_next_day": 1,
            "raw_close_t": 12.0,
            "ret_pre_5d": rng.uniform(0.15, 0.35, n),
            "ret_pre_20d": rng.uniform(-0.1, 0.5, n),
            "ret_pre_60d": low_pos * 0.8 - 0.2,
            "ret_pre_120d": low_pos * 1.1 - 0.3,
            "pos_250d": low_pos,
            "dist_from_low_250d": low_pos * 1.2,
            "bias_ma20": rng.uniform(0.05, 0.3, n),
            "bias_ma60": rng.uniform(-0.1, 0.4, n),
            "turnover_t": rng.uniform(3.0, 30.0, n),
            "turnover_5d": rng.uniform(3.0, 25.0, n),
            "turnover_ratio_20d": rng.uniform(1.2, 6.0, n),
            "vol_ratio_5d_20d": rng.uniform(1.2, 5.0, n),
            "amount_yi_t": rng.uniform(1.0, 25.0, n),
            "est_float_cap_yi_t": cap,
            "market_above_ma20": rng.integers(0, 2, n).astype(float),
            "market_above_ma60": rng.integers(0, 2, n).astype(float),
            "market_ret_20d": rng.uniform(-0.08, 0.10, n),
            "fwd_days": 260,
            "next_open_gap_pct": rng.uniform(-2.0, 5.0, n),
            "max_gain_10d": max_gain_60 * 0.5,
            "max_gain_20d": max_gain_60 * 0.7,
            "max_gain_60d": max_gain_60,
            "max_gain_120d": max_gain_250 * 0.85,
            "max_gain_250d": max_gain_250,
            "max_gain_all": max_gain_250,
            "days_to_peak_250d": rng.integers(10, 220, n),
            "close_ret_5d": rng.uniform(-0.15, 0.25, n),
            "close_ret_20d": rng.uniform(-0.25, 0.45, n),
            "close_ret_60d": rng.uniform(-0.30, 0.80, n),
            "close_ret_120d": rng.uniform(-0.35, 1.20, n),
            "close_ret_250d": rng.uniform(-0.40, 2.00, n),
            "max_dd_20d": rng.uniform(-0.25, -0.02, n),
            "max_dd_60d": rng.uniform(-0.35, -0.05, n),
            "no_followup_60d": (max_gain_60 < 0.15).astype(float),
            "instant_trap_60d": (max_gain_60 < 0.05).astype(float),
            "is_2x_250d": (max_gain_250 >= 1.0).astype(int),
            "is_3x_250d": (max_gain_250 >= 2.0).astype(int),
            "is_5x_250d": (max_gain_250 >= 4.0).astype(int),
            "is_2x_all": (max_gain_250 >= 1.0).astype(int),
            "is_3x_all": (max_gain_250 >= 2.0).astype(int),
            "is_5x_all": (max_gain_250 >= 4.0).astype(int),
            "outcome_tier_250d": [classify_outcome_tier(x) for x in max_gain_250],
            "outcome_tier_60d": [classify_outcome_tier(x) for x in max_gain_60],
            "tradable_sim_ret": rng.uniform(-0.12, 0.60, n),
            "tradable_sim_days": rng.integers(3, 60, n),
        }
    )

    res = run_hot_stock_analysis(df)
    assert res.model_double is not None
    assert res.model_double.lr_auc > 0.70

    report_path = generate_hot_stock_report(
        res,
        scan_meta={"scanned_stocks": 5000, "scan_start": "2024-01-01", "scan_end": "2026-12-25", "cooldown_days": 60},
        output_dir=tmp_path / "out",
    )
    assert report_path.exists()
    for chart in (
        "outcome_distribution.png",
        "factor_comparison.png",
        "yearly_comparison.png",
        "model_oos_quintiles.png",
    ):
        p = tmp_path / "out" / "charts" / chart
        assert p.exists() and p.stat().st_size > 5_000


def test_90d_anatomy_shakeout_and_peak_exit() -> None:
    from hot_stock.big_run_90d import extract_90d_anatomy_for_event

    dates = pd.bdate_range("2024-01-02", periods=140)
    # 触发日 t=20 收盘 10.0；先深蹲洗盘到 D30 跌至 8.0 (-20%)，再拉升至 D60 见顶 24.0 (+140%)，随后回落至 15.0
    closes = np.full(140, 10.0)
    for k in range(1, 11):
        closes[20 + k] = 10.0 - 0.2 * k  # 跌到 8.0 (-20%)
    for k in range(11, 41):
        closes[20 + k] = 8.0 + (16.0 * (k - 10) / 30.0)  # 涨到 24.0 (+140%)
    for k in range(41, 120):
        closes[20 + k] = max(14.0, 24.0 - 0.4 * (k - 40))

    rows = [
        [
            d.strftime("%Y-%m-%d"),
            f"{closes[i]:.2f}",
            f"{closes[i]:.2f}",
            f"{closes[i]*1.02:.2f}",
            f"{closes[i]*0.98:.2f}",
            "50000",
            {},
            "8.0",
            "5000.0",
        ]
        for i, d in enumerate(dates)
    ]
    df = parse_kline_rows_to_dataframe(rows)
    df_zt = detect_limit_ups(df, 0.10, ipo_cutoff_date="2025-01-01")
    ana = extract_90d_anatomy_for_event(df_zt, 20, 0.10, horizon=90)
    assert ana["is_2x_90d"] == 1
    assert ana["days_to_peak_90d"] == 40
    assert ana["pre_peak_min_ret"] < -0.15
    assert ana["path_archetype_90d"].startswith("深蹲洗盘型")
    assert ana["gain_break_ma10_after_peak"] > ana["close_ret_90d"]
