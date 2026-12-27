"""热点股票触发时点特征工程（严格零未来函数）与后续走势/可交易回测标签计算。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hot_stock.client import StockMeta
from hot_stock.detector import HotTriggerEvent

OUTCOME_ORDER = [
    "无后续行情(<15%)",
    "温和脉冲(15%~50%)",
    "强势主升(50%~100%)",
    "翻倍股(100%~200%)",
    "3倍~5倍股(200%~400%)",
    "5倍及以上(>=400%)",
]


def classify_outcome_tier(max_gain: float) -> str:
    """将触发日收盘后的最大涨幅归入清晰层级。"""
    if pd.isna(max_gain):
        return "样本不足"
    if max_gain >= 4.0:
        return "5倍及以上(>=400%)"
    if max_gain >= 2.0:
        return "3倍~5倍股(200%~400%)"
    if max_gain >= 1.0:
        return "翻倍股(100%~200%)"
    if max_gain >= 0.50:
        return "强势主升(50%~100%)"
    if max_gain >= 0.15:
        return "温和脉冲(15%~50%)"
    return "无后续行情(<15%)"


def _simulate_tradable_trade(
    df: pd.DataFrame,
    t_idx: int,
    *,
    stop_loss: float = -0.10,
    trailing_stop: float = -0.15,
    max_hold_days: int = 120,
    round_trip_cost: float = 0.0015,
) -> tuple[float, int]:
    """次日开盘价介入（一字涨停无法买入则返回 NaN）+ 固定止损 / 移动回撤止盈模拟。"""
    n = len(df)
    if t_idx + 1 >= n:
        return np.nan, 0

    entry_idx = t_idx + 1
    # 次日一字涨停无法在开盘买入
    if bool(df["is_yiziban"].iloc[entry_idx]):
        return np.nan, 0

    adj_open = df["adj_open"].to_numpy(dtype=float)
    adj_high = df["adj_high"].to_numpy(dtype=float)
    adj_low = df["adj_low"].to_numpy(dtype=float)
    adj_close = df["adj_close"].to_numpy(dtype=float)

    entry_px = adj_open[entry_idx]
    if not np.isfinite(entry_px) or entry_px <= 0:
        return np.nan, 0

    peak_px = max(entry_px, adj_high[entry_idx])
    end_idx = min(n - 1, entry_idx + max_hold_days)

    # T+1 制度：买入当日不能卖出，从 entry_idx + 1 起检查止损/止盈
    for j in range(entry_idx + 1, end_idx + 1):
        # 当日盘中若跌破固定止损或从最高点回撤超 trailing_stop，按触发价或收盘价保守离场
        stop_px = entry_px * (1.0 + stop_loss)
        trail_px = peak_px * (1.0 + trailing_stop)
        exit_trigger = max(stop_px, trail_px)
        if adj_open[j] <= exit_trigger:
            exit_px = adj_open[j]
            return float(exit_px / entry_px - 1.0 - round_trip_cost), j - entry_idx
        if adj_low[j] <= exit_trigger:
            exit_px = min(adj_close[j], exit_trigger)
            return float(exit_px / entry_px - 1.0 - round_trip_cost), j - entry_idx
        peak_px = max(peak_px, adj_high[j])

    exit_px = adj_close[end_idx]
    return float(exit_px / entry_px - 1.0 - round_trip_cost), end_idx - entry_idx


def build_event_feature_row(
    df: pd.DataFrame,
    meta: StockMeta,
    event: HotTriggerEvent,
    market_regime: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """为单个“5日两板”事件提取零未来函数特征与精确乘法复权后续走势指标。"""
    t = event.trigger_idx
    n = len(df)
    adj_c = df["adj_close"].to_numpy(dtype=float)
    adj_h = df["adj_high"].to_numpy(dtype=float)
    adj_l = df["adj_low"].to_numpy(dtype=float)
    adj_o = df["adj_open"].to_numpy(dtype=float)
    raw_c = df["close"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float)
    turns = df["turnover_pct"].to_numpy(dtype=float)
    amts = df["amount_wan"].to_numpy(dtype=float)

    c_t = adj_c[t]

    def _pre_ret(lookback: int) -> float:
        if t - lookback < 0 or adj_c[t - lookback] <= 0:
            return np.nan
        return float(c_t / adj_c[t - lookback] - 1.0)

    # 启动前位置特征（严格 <= t）
    w250 = adj_c[max(0, t - 249) : t + 1]
    h250 = float(np.nanmax(w250)) if len(w250) else np.nan
    l250 = float(np.nanmin(w250)) if len(w250) else np.nan
    pos_250d = float((c_t - l250) / (h250 - l250)) if h250 > l250 else np.nan
    dist_from_low_250d = float(c_t / l250 - 1.0) if l250 > 0 else np.nan

    # 均线偏离
    ma20 = float(np.mean(adj_c[max(0, t - 19) : t + 1]))
    ma60 = float(np.mean(adj_c[max(0, t - 59) : t + 1]))
    bias_ma20 = float(c_t / ma20 - 1.0) if ma20 > 0 else np.nan
    bias_ma60 = float(c_t / ma60 - 1.0) if ma60 > 0 else np.nan

    # 量能与换手特征
    turn_t = float(turns[t]) if np.isfinite(turns[t]) else np.nan
    turn_5d = float(np.nanmean(turns[max(0, t - 4) : t + 1]))
    turn_pre_20d = (
        float(np.nanmean(turns[max(0, t - 24) : max(1, t - 4)]))
        if t >= 10
        else np.nan
    )
    turn_ratio_20d = (
        float(turn_5d / turn_pre_20d)
        if np.isfinite(turn_5d) and np.isfinite(turn_pre_20d) and turn_pre_20d > 0.05
        else np.nan
    )

    vol_5d = float(np.mean(vols[max(0, t - 4) : t + 1]))
    vol_pre_20d = float(np.mean(vols[max(0, t - 24) : max(1, t - 4)])) if t >= 10 else np.nan
    vol_ratio_5d_20d = (
        float(vol_5d / vol_pre_20d)
        if np.isfinite(vol_pre_20d) and vol_pre_20d > 0
        else np.nan
    )

    amt_yi_t = float(amts[t] / 10000.0) if np.isfinite(amts[t]) else np.nan
    # 触发日当时点位精确估算流通市值（亿元）= 成交额(亿) / (换手率% / 100)，零未来函数！
    est_float_cap_yi_t = (
        float(amt_yi_t / (turn_t / 100.0))
        if np.isfinite(amt_yi_t) and np.isfinite(turn_t) and turn_t > 0.05
        else np.nan
    )
    # 若触发日为一字板导致换手极低失真，回退到触发前 5 日中位估算市值
    if not np.isfinite(est_float_cap_yi_t) or est_float_cap_yi_t > 50_000 or est_float_cap_yi_t < 1.0:
        est_list = []
        for k in range(max(0, t - 10), t):
            if np.isfinite(amts[k]) and np.isfinite(turns[k]) and turns[k] > 0.2:
                est_list.append((amts[k] / 10000.0) / (turns[k] / 100.0))
        est_float_cap_yi_t = float(np.median(est_list)) if est_list else np.nan

    # 大盘环境特征
    mkt = (market_regime or {}).get(event.trigger_date, {})

    # ------------------------------------------------------------------
    # 未来走势标签（严格使用 t+1 之后的乘法复权价）
    # ------------------------------------------------------------------
    fwd_days = n - 1 - t

    def _fwd_max_gain(horizon: int | None) -> float:
        if fwd_days < 1:
            return np.nan
        end = n if horizon is None else min(n, t + 1 + horizon)
        seg_h = adj_h[t + 1 : end]
        return float(np.nanmax(seg_h) / c_t - 1.0) if len(seg_h) else np.nan

    def _fwd_close_ret(horizon: int) -> float:
        if t + horizon >= n:
            return np.nan
        return float(adj_c[t + horizon] / c_t - 1.0)

    def _fwd_max_dd(horizon: int) -> float:
        if fwd_days < 1:
            return np.nan
        end = min(n, t + 1 + horizon)
        seg_l = adj_l[t + 1 : end]
        return float(np.nanmin(seg_l) / c_t - 1.0) if len(seg_l) else np.nan

    max_gain_10d = _fwd_max_gain(10)
    max_gain_20d = _fwd_max_gain(20)
    max_gain_60d = _fwd_max_gain(60)
    max_gain_120d = _fwd_max_gain(120)
    max_gain_250d = _fwd_max_gain(250)
    max_gain_all = _fwd_max_gain(None)

    # 达到 250 日内最高点所需交易日数
    days_to_peak_250d: int | float = np.nan
    if fwd_days >= 1:
        seg_h_250 = adj_h[t + 1 : min(n, t + 251)]
        if len(seg_h_250):
            days_to_peak_250d = int(np.argmax(seg_h_250)) + 1

    next_open_gap_pct = (
        float((adj_o[t + 1] / c_t - 1.0) * 100.0) if t + 1 < n else np.nan
    )
    sim_ret, sim_hold_days = _simulate_tradable_trade(df, t)

    # 判定“完全没有后续行情”：
    # 1) 严格口径(60日)：触发后 60 个交易日最高涨幅 < +15%
    # 2) 极致埋人(60日)：触发后 60 日最高涨幅 < +5%，或最高涨幅 < +10% 且最大回撤 <= -20%
    no_followup_60d = (
        bool(max_gain_60d < 0.15) if pd.notna(max_gain_60d) else np.nan
    )
    max_dd_60d = _fwd_max_dd(60)
    instant_trap_60d = (
        bool(
            (max_gain_60d < 0.05)
            or (max_gain_60d < 0.10 and pd.notna(max_dd_60d) and max_dd_60d <= -0.20)
        )
        if pd.notna(max_gain_60d)
        else np.nan
    )

    return {
        "symbol": event.symbol,
        "code": event.code,
        "name": event.name,
        "board": event.board,
        "board_20pct": 1 if event.limit_ratio >= 0.19 else 0,
        "trigger_date": event.trigger_date,
        "trigger_year": int(event.trigger_date[:4]),
        "first_zt_date": event.first_zt_date,
        "pattern": event.pattern,
        "is_consecutive": 1 if event.gap_days == 1 else 0,
        "gap_days": event.gap_days,
        "zt_count_5d": event.zt_count_5d,
        "is_yiziban_t": 1 if event.is_yiziban_t else 0,
        "is_yiziban_next": 1 if event.is_yiziban_next else 0,
        "tradable_next_day": 0 if event.is_yiziban_next else 1,
        "raw_close_t": float(raw_c[t]),
        "ret_pre_5d": _pre_ret(5),
        "ret_pre_20d": _pre_ret(20),
        "ret_pre_60d": _pre_ret(60),
        "ret_pre_120d": _pre_ret(120),
        "pos_250d": pos_250d,
        "dist_from_low_250d": dist_from_low_250d,
        "bias_ma20": bias_ma20,
        "bias_ma60": bias_ma60,
        "turnover_t": turn_t,
        "turnover_5d": turn_5d,
        "turnover_ratio_20d": turn_ratio_20d,
        "vol_ratio_5d_20d": vol_ratio_5d_20d,
        "amount_yi_t": amt_yi_t,
        "est_float_cap_yi_t": est_float_cap_yi_t,
        "market_above_ma20": mkt.get("above_ma20", np.nan),
        "market_above_ma60": mkt.get("above_ma60", np.nan),
        "market_ret_20d": mkt.get("ret_20d", np.nan),
        # 未来走势标签
        "fwd_days": fwd_days,
        "end_60d": str(df["date"].iloc[t+60]) if fwd_days >= 60 else None,
        "end_250d": str(df["date"].iloc[t+250]) if fwd_days >= 250 else None,
        "next_open_gap_pct": next_open_gap_pct,
        "max_gain_10d": max_gain_10d,
        "max_gain_20d": max_gain_20d,
        "max_gain_60d": max_gain_60d,
        "max_gain_120d": max_gain_120d,
        "max_gain_250d": max_gain_250d,
        "max_gain_all": max_gain_all,
        "days_to_peak_250d": days_to_peak_250d,
        "close_ret_5d": _fwd_close_ret(5),
        "close_ret_20d": _fwd_close_ret(20),
        "close_ret_60d": _fwd_close_ret(60),
        "close_ret_120d": _fwd_close_ret(120),
        "close_ret_250d": _fwd_close_ret(250),
        "max_dd_20d": _fwd_max_dd(20),
        "max_dd_60d": max_dd_60d,
        "no_followup_60d": no_followup_60d,
        "instant_trap_60d": instant_trap_60d,
        "is_2x_250d": int(max_gain_250d >= 1.0) if pd.notna(max_gain_250d) else np.nan,
        "is_3x_250d": int(max_gain_250d >= 2.0) if pd.notna(max_gain_250d) else np.nan,
        "is_5x_250d": int(max_gain_250d >= 4.0) if pd.notna(max_gain_250d) else np.nan,
        "is_2x_all": int(max_gain_all >= 1.0) if pd.notna(max_gain_all) else np.nan,
        "is_3x_all": int(max_gain_all >= 2.0) if pd.notna(max_gain_all) else np.nan,
        "is_5x_all": int(max_gain_all >= 4.0) if pd.notna(max_gain_all) else np.nan,
        "outcome_tier_250d": classify_outcome_tier(max_gain_250d),
        "outcome_tier_60d": classify_outcome_tier(max_gain_60d),
        "tradable_sim_ret": sim_ret,
        "tradable_sim_days": sim_hold_days,
    }


def compute_market_regime_map(index_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """根据大盘指数（如沪深300 sh000300）构造每日零未来函数市场环境映射表。"""
    if index_df.empty:
        return {}
    work = index_df.sort_values("date").reset_index(drop=True)
    c = work["close"].to_numpy(dtype=float)
    ma20 = pd.Series(c).rolling(20, min_periods=10).mean().to_numpy()
    ma60 = pd.Series(c).rolling(60, min_periods=20).mean().to_numpy()
    ret20 = pd.Series(c).pct_change(20).to_numpy()

    out: dict[str, dict[str, float]] = {}
    for i, dt in enumerate(work["date"].astype(str)):
        out[dt] = {
            "above_ma20": float(c[i] > ma20[i]) if np.isfinite(ma20[i]) else np.nan,
            "above_ma60": float(c[i] > ma60[i]) if np.isfinite(ma60[i]) else np.nan,
            "ret_20d": float(ret20[i]) if np.isfinite(ret20[i]) else np.nan,
        }
    return out
