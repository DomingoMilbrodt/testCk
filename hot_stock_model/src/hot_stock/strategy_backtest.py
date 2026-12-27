"""热点股二波回测。按信号收盘排序，次日竞价预留资金，逐日估值。"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hot_stock.client import TencentMarketScanner, classify_board
from hot_stock.report import _df_to_md, configure_chinese_font

SHANGHAI_TZ = timezone(timedelta(hours=8))
BUY_COST = 0.0008   # 买入手续费 + 滑点 8 bps
SELL_COST = 0.0013  # 卖出印花税(5bps) + 手续费 + 滑点 13 bps


@dataclass
class TradeRecord:
    """单笔完整交易记录（精确支持两段分批卖出的现金回流与日频盯市）。"""

    strategy: str
    symbol: str
    code: str
    name: str
    board: str
    trigger_date: str
    gap_days: int
    signal_date: str
    entry_date: str
    exit_date: str | None
    entry_price: float
    exit_price: float | None
    net_return: float
    peak_return: float
    hold_days: int
    exit_reason: str
    trigger_year: int
    entry_year: int
    rank_score: float = 0.0
    partial_exit_date: str | None = None
    partial_exit_frac: float = 0.0
    partial_realized_ratio: float = 0.0  # 首笔部分卖出回流现金占初始投入的倍数
    order_limit: float | None = None
    rejected: str = ""
    shares: int = 0
    allocation: float = 0.0
    mark_date: str = ""


def cache_triggered_klines(
    events_csv: Path,
    *,
    klines_gz_path: Path,
    hs300_csv_path: Path,
    max_workers: int = 32,
) -> pd.DataFrame:
    """并发拉取全部触发股票的事件窗口日线与沪深300基准并压缩缓存，供离线极速回测。"""
    events = pd.read_csv(events_csv, dtype={"code": str})
    if events.empty:
        raise ValueError("事件表为空")

    min_dt = pd.to_datetime(events["trigger_date"]).min().date() - timedelta(days=90)
    end_dt = datetime.now(tz=SHANGHAI_TZ).date()

    stock_windows: dict[str, list[tuple[str, str]]] = {}
    for sym, grp in events.groupby("symbol"):
        wins = []
        for tdt in grp["trigger_date"].astype(str):
            d0 = pd.Timestamp(tdt).date()
            wins.append(
                (
                    (d0 - timedelta(days=45)).isoformat(),
                    (d0 + timedelta(days=210)).isoformat(),
                )
            )
        stock_windows[str(sym)] = wins

    scanner = TencentMarketScanner(max_workers=max_workers)
    print("步骤 1/2: 拉取沪深 300 基准指数...")
    hs300 = scanner.fetch_raw_kline("sh000300", min_dt, end_dt)
    hs300_csv_path.parent.mkdir(parents=True, exist_ok=True)
    hs300[["date", "open", "high", "low", "close", "volume"]].to_csv(
        hs300_csv_path, index=False
    )

    symbols = sorted(stock_windows.keys())
    print(f"步骤 2/2: {max_workers} 线程拉取并压缩缓存 {len(symbols)} 只触发股票的回测窗口日线...")
    t0 = time.time()

    keep_cols = [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_pre_close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "volume",
        "turnover_pct",
    ]

    def _fetch_one(sym: str) -> pd.DataFrame | None:
        df = scanner.fetch_raw_kline(sym, min_dt, end_dt)
        if df.empty:
            return None
        dates = df["date"].astype(str)
        mask = pd.Series(False, index=df.index)
        for lo, hi in stock_windows[sym]:
            mask |= (dates >= lo) & (dates <= hi)
        sub = df.loc[mask].copy()
        if sub.empty:
            return None
        sub["symbol"] = sym
        for c in ("open", "high", "low", "close", "adj_pre_close", "adj_open", "adj_high", "adj_low", "adj_close"):
            sub[c] = sub[c].round(4)
        sub["turnover_pct"] = sub["turnover_pct"].round(3)
        sub["volume"] = sub["volume"].fillna(0).round(0).astype(np.int64)
        return sub[keep_cols]

    parts: list[pd.DataFrame] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_one, s) for s in symbols]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                parts.append(res)
            if done % 500 == 0 or done == len(symbols):
                print(
                    f"  缓存进度: {done}/{len(symbols)} ({done/len(symbols)*100:.1f}%), "
                    f"耗时 {time.time()-t0:.1f}s",
                    flush=True,
                )

    all_df = pd.concat(parts, ignore_index=True)
    klines_gz_path.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(klines_gz_path, index=False, compression="gzip")
    size_mb = klines_gz_path.stat().st_size / (1024 * 1024)
    print(f"缓存完成: {len(all_df):,} 行已保存至 {klines_gz_path} ({size_mb:.2f} MB)")
    return all_df


def _prepare_stock_arrays(df: pd.DataFrame, limit_ratio: float) -> dict[str, Any]:
    """预计算单只股票的均线、涨跌停可交易标记与 numpy 数组以实现极速回测。"""
    work = df.sort_values("date").reset_index(drop=True)
    n = len(work)
    dates = work["date"].astype(str).to_numpy()
    o = work["open"].to_numpy(dtype=float)
    h = work["high"].to_numpy(dtype=float)
    lo = work["low"].to_numpy(dtype=float)
    c = work["close"].to_numpy(dtype=float)
    pre_c = work["adj_pre_close"].to_numpy(dtype=float)

    ao = work["adj_open"].to_numpy(dtype=float)
    ah = work["adj_high"].to_numpy(dtype=float)
    al = work["adj_low"].to_numpy(dtype=float)
    ac = work["adj_close"].to_numpy(dtype=float)
    vol = work["volume"].to_numpy(dtype=float)
    turn = work["turnover_pct"].to_numpy(dtype=float)

    pct = np.where(pre_c > 0, (c / pre_c - 1.0) * 100.0, np.nan)
    limit_up_px = np.where(
        pre_c > 0, np.floor(pre_c * (1.0 + limit_ratio) * 100.0 + 0.5 + 1e-9) / 100.0, np.nan
    )
    limit_dn_px = np.where(
        pre_c > 0, np.floor(pre_c * (1.0 - limit_ratio) * 100.0 + 0.5 + 1e-9) / 100.0, np.nan
    )

    # 竞价时不能用当天最高/最低判断能否成交。触及不利方向的限价就放弃。
    invalid = ~np.isfinite(o) | (o <= 0) | ~np.isfinite(pre_c) | (pre_c <= 0)
    unbuyable_open = invalid | (o >= limit_up_px - 1e-8)
    unsellable_open = invalid | (o <= limit_dn_px + 1e-8)
    is_zt_close = (
        np.isfinite(limit_up_px)
        & (c >= limit_up_px - 1e-8)
        & (abs(c - h) <= 1e-6)
        & (pct >= limit_ratio * 100.0 - 0.5)
    )

    s_ac = pd.Series(ac)
    s_vol = pd.Series(vol)
    return {
        "n": n,
        "dates": dates,
        "date_to_idx": {d: i for i, d in enumerate(dates)},
        "raw_open": o,
        "raw_close": c,
        "ratio": limit_ratio,
        "reference": pre_c,
        "limit_up": limit_up_px,
        "limit_down": limit_dn_px,
        "ao": ao,
        "ah": ah,
        "al": al,
        "ac": ac,
        "vol": vol,
        "turn": turn,
        "pct": pct,
        "unbuyable_open": unbuyable_open,
        "unsellable_open": unsellable_open,
        "is_zt_close": is_zt_close,
        "ma5": s_ac.rolling(5, min_periods=3).mean().to_numpy(dtype=float),
        "ma10": s_ac.rolling(10, min_periods=5).mean().to_numpy(dtype=float),
        "ma20": s_ac.rolling(20, min_periods=10).mean().to_numpy(dtype=float),
        "vol_ma5": s_vol.rolling(5, min_periods=3).mean().to_numpy(dtype=float),
    }


def _find_sell_open_idx(arr: dict[str, Any], signal_idx: int) -> int | None:
    """给定收盘卖出信号日 signal_idx，返回次日或首个非跌停可成交开盘日索引。"""
    n = arr["n"]
    for j in range(signal_idx + 1, n):
        if not arr["unsellable_open"][j] and np.isfinite(arr["ao"][j]) and arr["ao"][j] > 0:
            return j
    return None


def simulate_exit_from_entry(
    arr: dict[str, Any],
    entry_idx: int,
    *,
    exit_mode: str = "partial_tp30_runner",
    hard_stop: float = -0.12,
    max_hold_days: int = 90,
    take_profit: float = 0.30,
) -> dict[str, Any] | None:
    """从 entry_idx 开盘买入出发执行离场规则（严格 T+1、收盘触发次日开盘成交、跌停顺延）。

    支持离场模式：
    - 'fixed_tp30': 硬止损 / 固定止盈 +30% / 满 90 日离场
    - 'partial_tp30_runner': 浮盈 >= +30% 先卖 50% 锁定利润，剩余 50% 抬保本 +5% 并守 MA10（>=80% 收紧 MA5/回撤 15%）博弈大妖
    - 'two_stage': 启动期守硬止损；浮盈 >= 30% 抬保本 +5% 并守 MA10；浮盈 >= 70% 收紧至 MA5 或峰顶回撤 15%
    - 'trail15': 硬止损 + 峰顶收盘回撤 15% 移动止盈
    - 'fixed_hold30': 硬止损 + 持有 30 个交易日离场
    - 'ma10_only': 硬止损 + 全程收盘破 MA10 离场
    - 'ma20_only': 硬止损 + 全程收盘破 MA20 离场
    """
    n = arr["n"]
    if entry_idx >= n:
        return None
    entry_px = float(arr["ao"][entry_idx])
    if not np.isfinite(entry_px) or entry_px <= 0:
        return None

    ac = arr["ac"]
    ah = arr["ah"]
    ma5 = arr["ma5"]
    ma10 = arr["ma10"]
    ma20 = arr["ma20"]

    peak_px = max(entry_px, float(ah[entry_idx]))
    peak_ret = peak_px / entry_px - 1.0
    max_idx = min(n - 1, entry_idx + max_hold_days)

    rem_weight = 1.0
    realized_cash = 0.0
    net_shares_unit = (1.0 - BUY_COST) / entry_px
    partial_exit_date: str | None = None
    partial_exit_frac = 0.0
    partial_realized_ratio = 0.0
    last_reason = "未平仓"
    last_exit_idx = None
    pending_until = entry_idx

    def _exec_sell(sig_i: int, frac: float, reason: str) -> int:
        nonlocal rem_weight, realized_cash, partial_exit_date, partial_exit_frac
        nonlocal partial_realized_ratio, last_reason, last_exit_idx, pending_until
        sell_i = _find_sell_open_idx(arr, sig_i)
        if sell_i is None:
            last_reason = "未平仓，待卖出：" + reason
            pending_until = n
            return n
        pending_until = sell_i
        sell_px = float(arr["ao"][sell_i])
        sell_w = min(frac, rem_weight)
        cash_add = sell_w * net_shares_unit * sell_px * (1.0 - SELL_COST)
        realized_cash += cash_add
        if sell_w < rem_weight - 1e-6 and partial_exit_date is None:
            partial_exit_date = str(arr["dates"][sell_i])
            partial_exit_frac = float(sell_w)
            partial_realized_ratio = float(cash_add)
        rem_weight -= sell_w
        last_reason = reason
        last_exit_idx = sell_i if rem_weight <= 1e-6 else None
        return sell_i

    sl_label = f"硬止损{int(round(hard_stop * 100))}%"

    # 买入当日收盘可以生成信号，最早下一交易日开盘卖出。
    for k in range(entry_idx, max_idx + 1):
        peak_px = max(peak_px, float(ah[k]))
        peak_ret = peak_px / entry_px - 1.0
        cur_ret = float(ac[k]) / entry_px - 1.0
        dd_from_peak = float(ac[k]) / peak_px - 1.0
        held = k - entry_idx

        if k < pending_until:
            continue
        if held >= max_hold_days:
            _exec_sell(k, rem_weight, f"满{max_hold_days}日到期离场")
            break
        if exit_mode == "fixed_tp30":
            if cur_ret <= hard_stop + 1e-12:
                _exec_sell(k, 1.0, sl_label)
                break
            if cur_ret >= take_profit - 1e-12:
                _exec_sell(k, 1.0, f"固定止盈+{take_profit:.0%}")
                break
        elif exit_mode == "partial_tp30_runner":
            if partial_exit_date is None:
                if cur_ret <= hard_stop + 1e-12:
                    _exec_sell(k, 1.0, sl_label)
                    break
                if cur_ret >= 0.30 - 1e-12:
                    _exec_sell(k, 0.50, "半仓+30%锁利")
            else:
                if cur_ret <= 0.05:
                    _exec_sell(k, rem_weight, "剩半仓保本+5%")
                    break
                if peak_ret < 0.80:
                    if np.isfinite(ma10[k]) and ac[k] < ma10[k]:
                        _exec_sell(k, rem_weight, "剩半仓破MA10止盈")
                        break
                else:
                    if dd_from_peak <= -0.15 or (np.isfinite(ma5[k]) and ac[k] < ma5[k]):
                        _exec_sell(k, rem_weight, "剩半仓高位MA5/15%锁利")
                        break
        elif exit_mode in ("two_stage", "two_stage_clean"):
            if peak_ret < 0.30:
                if cur_ret <= hard_stop + 1e-12:
                    _exec_sell(k, 1.0, sl_label)
                    break
            elif peak_ret < 0.70:
                if cur_ret <= 0.05 or (np.isfinite(ma10[k]) and ac[k] < ma10[k]):
                    _exec_sell(k, 1.0, "二段MA10/保本止盈")
                    break
            else:
                if dd_from_peak <= -0.15 or (np.isfinite(ma5[k]) and ac[k] < ma5[k]):
                    _exec_sell(k, 1.0, "三段MA5/15%锁利")
                    break
        elif exit_mode == "trail15":
            if cur_ret <= hard_stop + 1e-12:
                _exec_sell(k, 1.0, sl_label)
                break
            if dd_from_peak <= -0.15:
                _exec_sell(k, 1.0, "回撤15%止盈")
                break
        elif exit_mode == "fixed_hold30":
            if cur_ret <= hard_stop + 1e-12:
                _exec_sell(k, 1.0, sl_label)
                break
            if held >= 30:
                _exec_sell(k, 1.0, "持有30日离场")
                break
        elif exit_mode == "ma10_only":
            if cur_ret <= hard_stop + 1e-12:
                _exec_sell(k, 1.0, sl_label)
                break
            if held >= 2 and np.isfinite(ma10[k]) and ac[k] < ma10[k]:
                _exec_sell(k, 1.0, "破MA10离场")
                break
        elif exit_mode == "ma20_only":
            if cur_ret <= hard_stop + 1e-12:
                _exec_sell(k, 1.0, sl_label)
                break
            if held >= 2 and np.isfinite(ma20[k]) and ac[k] < ma20[k]:
                _exec_sell(k, 1.0, "破MA20离场")
                break
        else:
            raise ValueError(f"未知离场模式: {exit_mode!r}")

        if rem_weight <= 1e-6:
            break

    if last_exit_idx is None and pending_until < n:
        last_reason = "未平仓"
    return {
        "exit_idx": last_exit_idx,
        "net_return": realized_cash - 1.0 if last_exit_idx is not None else np.nan,
        "peak_return": float(peak_ret),
        "eff_exit_price": float(arr["ao"][last_exit_idx]) if last_exit_idx is not None else None,
        "exit_reason": last_reason,
        "partial_exit_date": partial_exit_date,
        "partial_exit_frac": partial_exit_frac,
        "partial_realized_ratio": partial_realized_ratio,
    }


# ---------------------------------------------------------------------------
# Strictly Close-Confirmed Signal Detectors (ONLY using <= s data!)
# ---------------------------------------------------------------------------

SignalFn = Callable[[dict[str, Any], int, pd.Series], int | None]


def signal_next_day_chase(arr: dict[str, Any], t: int, ev: pd.Series) -> int | None:
    """S0 基准信号：触发日 t 收盘直接产生信号，次日开盘追高。"""
    return t


def signal_ma10_reclaim_chase(arr: dict[str, Any], t: int, ev: pd.Series) -> int | None:
    """旧范式对照：先缩量回踩 MA10，再等大阳线反攻 (>=+2%) 收盘确认后次日开盘追买。"""
    if pd.notna(ev.get("turnover_t")) and float(ev["turnover_t"]) > 30.0:
        return None
    n = arr["n"]
    trig_vol = float(np.mean(arr["vol"][max(0, t - 4) : t + 1]))
    if trig_vol <= 0:
        return None

    pulled = False
    shrank = False
    for s in range(t + 1, min(n, t + 26)):
        m10 = arr["ma10"][s]
        if np.isfinite(m10) and (arr["al"][s] <= m10 * 1.015 or arr["ac"][s] <= m10 * 1.02):
            pulled = True
        if arr["vol"][s] <= 0.75 * trig_vol:
            shrank = True
        if (
            s >= t + 2
            and pulled
            and shrank
            and np.isfinite(m10)
            and arr["ac"][s] > arr["ao"][s]
            and arr["ac"][s] > arr["ac"][s - 1]
            and arr["ac"][s] >= m10
            and arr["pct"][s] >= 2.0
        ):
            return s
    return None


def signal_ma10_shrink_lowbuy(
    arr: dict[str, Any], t: int, ev: pd.Series, *, structural_filter: bool = True
) -> int | None:
    """核心低吸信号（仅用 <= s 收盘数据）：
    在 t+2..t+20 内缩量（<= 0.60x 启动期均量）回踩触及 MA10 且守住均线支撑（收盘 >= MA10*0.96 且 >= MA20*0.97），
    当日处于平静分歧区间（涨跌幅 -4.5% ~ +3.0%，不追大阳线）。
    """
    max_turn = 25.0 if structural_filter else 30.0
    if pd.notna(ev.get("turnover_t")) and float(ev["turnover_t"]) > max_turn:
        return None
    if structural_filter:
        cap = ev.get("est_float_cap_yi_t")
        pre60 = ev.get("ret_pre_60d")
        if pd.notna(cap) and float(cap) > 150.0:
            return None
        if pd.notna(pre60) and float(pre60) > 0.50:
            return None

    n = arr["n"]
    trig_vol = float(np.mean(arr["vol"][max(0, t - 4) : t + 1]))
    if trig_vol <= 0:
        return None

    for s in range(t + 2, min(n, t + 21)):
        m10 = arr["ma10"][s]
        m20 = arr["ma20"][s]
        if not (np.isfinite(m10) and np.isfinite(m20)):
            continue
        if (
            arr["al"][s] <= m10 * 1.015
            and arr["ac"][s] >= m10 * 0.96
            and arr["ac"][s] >= m20 * 0.97
            and arr["vol"][s] <= 0.60 * trig_vol
            and -4.5 <= arr["pct"][s] <= 3.0
        ):
            return s
    return None


def signal_ma20_shrink_lowbuy(
    arr: dict[str, Any], t: int, ev: pd.Series, *, structural_filter: bool = True
) -> int | None:
    """深洗低吸对照（仅用 <= s 收盘数据）：t+3..t+30 内缩量 (<=0.55x) 回踩 MA20 企稳收止跌小K。"""
    max_turn = 25.0 if structural_filter else 30.0
    if pd.notna(ev.get("turnover_t")) and float(ev["turnover_t"]) > max_turn:
        return None
    if structural_filter:
        cap = ev.get("est_float_cap_yi_t")
        pre60 = ev.get("ret_pre_60d")
        if pd.notna(cap) and float(cap) > 150.0:
            return None
        if pd.notna(pre60) and float(pre60) > 0.50:
            return None

    n = arr["n"]
    trig_vol = float(np.mean(arr["vol"][max(0, t - 4) : t + 1]))
    if trig_vol <= 0:
        return None

    for s in range(t + 3, min(n, t + 31)):
        m20 = arr["ma20"][s]
        if not np.isfinite(m20):
            continue
        if (
            arr["al"][s] <= m20 * 1.02
            and arr["ac"][s] >= m20 * 0.95
            and arr["vol"][s] <= 0.55 * trig_vol
            and arr["ac"][s] >= arr["ao"][s] * 0.99
            and -2.0 <= arr["pct"][s] <= 4.0
        ):
            return s
    return None


def compute_candidate_rank_score(ev: pd.Series) -> float:
    """收盘同日多信号排序得分（越低越优先）：偏好低启动位置、中小流通市值、非爆量触发。"""
    cap = float(ev["est_float_cap_yi_t"]) if pd.notna(ev.get("est_float_cap_yi_t")) else 100.0
    pre60 = float(ev["ret_pre_60d"]) if pd.notna(ev.get("ret_pre_60d")) else 0.20
    turn_t = float(ev["turnover_t"]) if pd.notna(ev.get("turnover_t")) else 15.0
    return pre60 + 0.002 * cap + 0.01 * turn_t


def simulate_portfolio_curve(
    trades: list[TradeRecord],
    stock_arrays: dict[str, dict[str, Any]],
    trading_dates: list[str],
    *,
    max_positions: int = 5,
    initial_capital: float = 1_000_000.0,
    cash_annual_rate: float = 0.015,
    preserve_order: bool = False,
    cost_multiplier: float = 1.,
    max_entry_weight: float = 1.,
    monthly_in: float = 0.,
    min_commission: float = 0.,
) -> tuple[pd.Series, dict[str, Any]]:
    """按严格时间顺序执行模拟账户日频盯市模拟（精确支持分批止盈现金回流与空仓货基计息）。"""
    if len(trading_dates) == 0 or max_positions < 1 or initial_capital <= 0:
        raise ValueError("需要交易日、正数持仓上限和本金")
    if not 0 < max_entry_weight <= 1 or min_commission < 0 or monthly_in < 0:
        raise ValueError("单股权重、月供或最低佣金无效")
    buy, sell = BUY_COST * cost_multiplier, SELL_COST * cost_multiplier
    if not (0 <= buy < 1 and 0 <= sell < 1):
        raise ValueError("交易费率无效")
    def top_up(v):
        # 原费率已含万三佣金，仅补足不足最低佣金的部分。
        return max(0., min_commission - v * .0003) * cost_multiplier

    def debit(v):
        return v / (1 - buy) + top_up(v)

    def proceeds(v):
        return v * (1 - sell) - top_up(v)

    ordered = trades if preserve_order else sorted(trades, key=lambda t: (t.rank_score, t.code))
    by_date: dict[str, list[TradeRecord]] = {}
    for tr in ordered:
        by_date.setdefault(tr.entry_date, []).append(tr)
    interest = (1.0 + cash_annual_rate) ** (1.0 / 252.0)
    cash = initial_capital
    active: dict[str, TradeRecord] = {}
    values: dict[str, float] = {}
    fills, orders, wealth, balances = [], [], [], []
    deposits, largest = [], []
    for i, dt in enumerate(trading_dates):
        deposit = monthly_in if i and dt[:7] != trading_dates[i-1][:7] else 0.
        deposits.append(deposit)
        if i:
            cash = cash * interest + deposit
        # 预挂单阶段只使用昨日已有现金和空位。卖单与买单同时参加竞价。
        slots = max_positions - len(active)
        equity = cash + sum(values.values())
        reserved = min(cash / slots, equity / max_positions, equity * max_entry_weight) if slots else 0.
        planned = []
        seen = set(active)
        for tr in by_date.get(dt, []):
            if len(planned) >= slots:
                break
            if tr.symbol in seen or reserved <= 0:
                continue
            arr = stock_arrays[tr.symbol]
            j = arr["date_to_idx"].get(dt)
            # 老版外部调用者可省略限价，改用当日涨停限价确定数量。
            limit = tr.order_limit
            if limit is None and j is not None:
                limit = arr["limit_up"][j]
            if not limit or not np.isfinite(limit) or limit <= 0:
                continue
            qty = int(reserved * (1 - buy) / limit)
            if tr.board != "star":
                qty = qty // 100 * 100
            while qty > 0 and debit(qty * limit) > reserved + 1e-8:
                qty -= 1 if tr.board == "star" else 100
            if qty < (200 if tr.board == "star" else 100):
                continue
            planned.append((tr, qty, limit, j))
            seen.add(tr.symbol)

        for sym, pos in list(active.items()):
            if pos.partial_exit_date == dt:
                cash += pos.allocation * pos.partial_realized_ratio
            if pos.exit_date == dt:
                cash += pos.allocation * (1 + pos.net_return - pos.partial_realized_ratio)
                del active[sym]
                del values[sym]

        for tr, qty, limit, j in planned:
            arr = stock_arrays[tr.symbol]
            reason = tr.rejected
            if j is None:
                reason = "缺行情或停牌"
            elif arr["unbuyable_open"][j]:
                reason = "涨停或无有效开盘"
            elif arr["raw_open"][j] > limit + 1e-8:
                reason = "超过限价"
            orders.append(dict(date=dt, symbol=tr.symbol, shares=qty, limit=limit,
                               status=reason or "成交", budget=reserved))
            if reason:
                continue
            gross = qty * arr["raw_open"][j]
            cost = debit(gross)
            cash -= cost
            pos = replace(tr, shares=qty, allocation=cost)
            # 模拟半仓时按入场股数取整。小于两笔最低数量的持仓在首次止盈时一次卖完。
            if tr.exit_date:
                pos.net_return = proceeds(gross * tr.exit_price / tr.entry_price) / cost - 1
            if pos.partial_exit_date:
                half = qty // 2 if tr.board == "star" else qty // 200 * 100
                frac = half / qty if half >= (200 if tr.board == "star" else 100) else 1.
                j1 = arr["date_to_idx"][tr.partial_exit_date]
                first_ratio = proceeds(gross * frac * arr["ao"][j1] / tr.entry_price) / cost
                if frac == 1.:
                    pos = replace(pos, exit_date=tr.partial_exit_date, exit_price=arr["ao"][j1],
                                  hold_days=j1-j, net_return=first_ratio-1, exit_reason="不足分批，全部止盈",
                                  partial_exit_date=None, partial_exit_frac=0., partial_realized_ratio=0.,
                                  peak_return=arr["ah"][j:j1].max()/tr.entry_price-1)
                else:
                    pos.partial_exit_frac = frac
                    pos.partial_realized_ratio = first_ratio
                    if tr.exit_date:
                        final_ratio = proceeds(gross * (1-frac) * tr.exit_price / tr.entry_price) / cost
                        pos.net_return = pos.partial_realized_ratio + final_ratio - 1
            active[tr.symbol] = pos
            fills.append(pos)

        for sym, pos in active.items():
            arr = stock_arrays[sym]
            idx = arr["date_to_idx"].get(dt)
            if idx is None:
                continue  # 停牌期间保留上一有效估值，记录其实际日期
            rem = 1 - pos.partial_exit_frac if pos.partial_exit_date and dt >= pos.partial_exit_date else 1.
            start_idx = arr["date_to_idx"][pos.entry_date]
            basis = pos.shares * arr["raw_open"][start_idx]
            values[sym] = basis * rem * arr["ac"][idx] / pos.entry_price
            pos.mark_date = dt
        if cash < -1e-5 or len(active) > max_positions:
            raise ArithmeticError("账户透支或超出持仓数")
        wealth.append(cash + sum(values.values()))
        largest.append(max(values.values(), default=0.))
        balances.append(cash)
    # 截断回放时不能把未来成交日期、价格或峰值写入明细。
    for sym, pos in active.items():
        arr = stock_arrays[sym]
        last = arr["date_to_idx"][pos.mark_date]
        first = arr["date_to_idx"][pos.entry_date]
        pos.exit_date = pos.exit_price = None
        pos.net_return = np.nan
        pos.exit_reason = "未平仓"
        pos.hold_days = last - first
        pos.peak_return = arr["ah"][first:last+1].max() / pos.entry_price - 1
        if pos.partial_exit_date and pos.partial_exit_date > trading_dates[-1]:
            pos.partial_exit_date = None
            pos.partial_exit_frac = pos.partial_realized_ratio = 0.
    account = pd.Series(wealth, index=pd.to_datetime(trading_dates))
    nav = (account / (account.shift(1, fill_value=initial_capital) + deposits)).cumprod()
    rets = nav / nav.shift(1, fill_value=1.) - 1
    years = max((nav.index[-1] - nav.index[0]).days, 1) / 365.25
    tot_ret = float(nav.iloc[-1] - 1)
    cagr = float(nav.iloc[-1] ** (1 / years) - 1) if len(nav) > 1 else np.nan
    vol = float(rets.std() * np.sqrt(252))
    sharpe = (rets.mean() * 252 - 0.02) / vol if vol > 1e-9 else 0.
    mdd = float((nav / nav.cummax().clip(lower=1.) - 1).min())
    return nav, {
        "account": account, "largest": largest,
        "executed_trades": len(fills), "fills": fills, "orders": orders, "cash": balances,
        "total_return": tot_ret, "cagr": cagr, "ann_vol": vol, "sharpe": sharpe,
        "max_drawdown": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "annual_returns": ((1 + rets).groupby(rets.index.year).prod() - 1).to_dict(),
    }


def compute_random_order_median_return(
    trades: list[TradeRecord],
    stock_arrays: dict[str, dict[str, Any]],
    trading_dates: list[str],
    *,
    max_positions: int = 5,
    n_trials: int = 15,
    seed: int = 42,
) -> float:
    """对同日多候选信号执行 15 次随机打乱排序并回测组合累计收益中位数，检验是否依赖运气排序。"""
    if not trades:
        return simulate_portfolio_curve([], stock_arrays, trading_dates)[1]["total_return"]
    rng = np.random.default_rng(seed)
    tots: list[float] = []
    for _ in range(n_trials):
        perm = [trades[i] for i in rng.permutation(len(trades))]
        _, pm = simulate_portfolio_curve(
            perm,
            stock_arrays,
            trading_dates,
            max_positions=max_positions,
            preserve_order=True,
        )
        tots.append(pm["total_return"])
    return float(np.median(tots))


def _summarize_trades(
    strategy_name: str,
    trades: list[TradeRecord],
    port_metrics: dict[str, Any],
    *,
    rnd_median_tot: float | None = None,
) -> dict[str, Any]:
    closed = [tr for tr in port_metrics["fills"] if tr.exit_date is not None]
    rets = np.array([t.net_return for t in closed], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    win_rate = float((rets > 0).mean()) * 100.0 if closed else np.nan
    avg_win = float(wins.mean()) * 100.0 if len(wins) else 0.0
    avg_loss = float(losses.mean()) * 100.0 if len(losses) else 0.0
    payoff_ratio = abs(avg_win / avg_loss) if avg_loss < -1e-9 else np.nan
    profit_factor = (
        float(wins.sum() / abs(losses.sum()))
        if len(losses) and abs(losses.sum()) > 1e-9
        else np.nan
    )

    row: dict[str, Any] = {
        "策略": strategy_name,
        "候选": len(trades),
        "委托": len(port_metrics["orders"]),
        "平仓": len(closed),
        "未平仓": port_metrics["executed_trades"] - len(closed),
        "模拟买入": int(port_metrics["executed_trades"]),
        "单笔胜率%": round(win_rate, 1),
        "盈亏比": round(payoff_ratio, 2) if np.isfinite(payoff_ratio) else np.nan,
        "盈利因子(PF)": round(profit_factor, 2) if np.isfinite(profit_factor) else np.nan,
        "单笔期望%": round(float(rets.mean()) * 100.0, 2) if closed else np.nan,
        "捕获>=50%": int((rets >= 0.50).sum()),
        "捕获翻倍": int((rets >= 1.00).sum()),
        "均持股日": round(float(np.mean([t.hold_days for t in closed])), 1) if closed else np.nan,
        "组合累计%": round(port_metrics["total_return"] * 100.0, 1),
        "随机排序中位%": round(rnd_median_tot * 100.0, 1) if rnd_median_tot is not None else np.nan,
        "组合年化%": round(port_metrics["cagr"] * 100.0, 1),
        "组合夏普": round(port_metrics["sharpe"], 2),
        "最大回撤%": round(port_metrics["max_drawdown"] * 100.0, 1),
        "2024%": round(port_metrics["annual_returns"].get(2024, np.nan) * 100.0, 1),
        "2025%": round(port_metrics["annual_returns"].get(2025, np.nan) * 100.0, 1),
        "2026%": round(port_metrics["annual_returns"].get(2026, np.nan) * 100.0, 1),
    }
    return row


# ---------------------------------------------------------------------------
# Clean, Zero-Overlap Charts
# ---------------------------------------------------------------------------


def _plot_equity_curves(
    nav_map: dict[str, pd.Series],
    hs300_nav: pd.Series,
    out_path: Path,
    max_positions: int,
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.6, 8.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]}
    )
    palette = {
        "S0_基准_次日开盘追高": ("#9CA3AF", 1.5, "-"),
        "S1_旧范式_回踩反攻追阳": ("#A78BFA", 1.4, "-"),
        "S2_MA20深洗低吸+大盘择时": ("#0891B2", 1.5, "-"),
        "S3_MA10缩量低吸_无择时": ("#D97706", 1.6, "-"),
        "S4_MA10低吸+大盘MA20择时": ("#2563EB", 1.9, "-"),
        "S5_MA10低吸+共振+分批止盈": ("#DC2626", 2.5, "-"),
        "S6_MA10低吸+共振+两段追踪": ("#059669", 1.8, "-"),
        "S7_MA10低吸+共振+固定+30%": ("#7C3AED", 2.4, "-"),
    }

    if not hs300_nav.empty:
        h = hs300_nav / hs300_nav.iloc[0]
        ax1.plot(h.index, h.values, color="#111827", linestyle="--", linewidth=1.6, alpha=0.85, label="沪深300基准")
        hdd = (h / h.cummax() - 1.0) * 100.0
        ax2.plot(hdd.index, hdd.values, color="#111827", linestyle="--", linewidth=1.2, alpha=0.7)

    for name, nav in nav_map.items():
        if nav.empty:
            continue
        col, lw, ls = palette.get(name, ("#374151", 1.5, "-"))
        ax1.plot(nav.index, nav.values, color=col, linewidth=lw, linestyle=ls, label=name)
        dd = (nav / nav.cummax().clip(lower=1.) - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=max(1.1, lw * 0.65), alpha=0.85)

    ax1.axhline(1.0, color="#6B7280", linewidth=0.8, linestyle=":")
    ax1.set_title(
        f"“5日两板”二波低吸实战回测：模拟账户资金曲线（初始100万，最多{max_positions}只等权，含T+1与21bps成本）",
        fontsize=12.5,
        pad=10,
    )
    ax1.set_ylabel("账户净值 (起点=1.0)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.4, ncol=2, frameon=True, framealpha=0.92)

    ax2.set_ylabel("动态回撤 (%)")
    ax2.set_xlabel("交易日期")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_strategy_bars(summary_df: pd.DataFrame, out_path: Path) -> None:
    """采用横向条形图彻底消除中文策略名称重叠，左侧展示单笔期望+PF，右侧展示组合累计收益与随机排序中位数。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), sharey=True)
    y = np.arange(len(summary_df))[::-1]
    labels = summary_df["策略"].tolist()

    # 左图：单笔期望收益 & 盈利因子
    ev_vals = summary_df["单笔期望%"].to_numpy(dtype=float)
    pf_vals = summary_df["盈利因子(PF)"].to_numpy(dtype=float)
    cols1 = ["#DC2626" if v > 0 else "#6B7280" for v in ev_vals]
    ax1.barh(y, ev_vals, color=cols1, alpha=0.88, height=0.58)
    ax1.axvline(0, color="#374151", linewidth=0.9)
    for yi, v, pf in zip(y, ev_vals, pf_vals):
        ha = "left" if v >= 0 else "right"
        x_pos = v + (0.12 if v >= 0 else -0.12)
        ax1.text(x_pos, yi, f"{v:+.2f}% (PF={pf:.2f})", va="center", ha=ha, fontsize=8.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.set_xlabel("单笔交易平均净收益 (%)")
    ax1.set_title("逐笔期望收益与盈利因子 (PF > 1.0 为正期望)", fontsize=11.5, pad=10)
    ax1.set_xlim(min(ev_vals.min() - 6, -5.8), max(ev_vals.max() + 6, 6.8))
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    # 右图：模拟账户累计收益 vs 随机排序中位数 vs 最大回撤
    tot_vals = summary_df["组合累计%"].to_numpy(dtype=float)
    rnd_vals = summary_df["随机排序中位%"].to_numpy(dtype=float)
    h = 0.34
    ax2.barh(y + h / 2, tot_vals, height=h, color="#2563EB", alpha=0.90, label="规则排序累计%")
    ax2.barh(y - h / 2, rnd_vals, height=h, color="#10B981", alpha=0.82, label="15次随机选股中位%")
    ax2.axvline(0, color="#374151", linewidth=0.9)
    for yi, tv, rv, mdd in zip(y, tot_vals, rnd_vals, summary_df["最大回撤%"]):
        ha1 = "left" if tv >= 0 else "right"
        ax2.text(tv + (2.5 if tv >= 0 else -2.5), yi + h / 2, f"{tv:+.1f}% (回撤{mdd:.0f}%)", va="center", ha=ha1, fontsize=7.8, color="#1E3A8A")
        if np.isfinite(rv):
            ha2 = "left" if rv >= 0 else "right"
            ax2.text(rv + (2.5 if rv >= 0 else -2.5), yi - h / 2, f"{rv:+.1f}%", va="center", ha=ha2, fontsize=7.6, color="#065F46")
    ax2.set_xlabel("3年组合累计收益率 (%)")
    ax2.set_title("模拟账户 3 年累计收益（附 15 次随机同日选股稳健校验）", fontsize=11.5, pad=10)
    lo_x = min(np.nanmin(tot_vals), np.nanmin(rnd_vals)) - 104
    hi_x = max(np.nanmax(tot_vals), np.nanmax(rnd_vals)) + 104
    ax2.set_xlim(lo_x, hi_x)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_exit_ablation(ablation_df: pd.DataFrame, out_path: Path) -> None:
    """横向双图对比同一同组买点下 6 种卖法的收益、夏普与大牛捕获能力（零标签重叠）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), sharey=True)
    y = np.arange(len(ablation_df))[::-1]
    labels = ablation_df["策略"].tolist()

    ev_vals = ablation_df["单笔期望%"].to_numpy(dtype=float)
    cols1 = ["#DC2626" if v >= 3.0 else ("#F59E0B" if v > 0 else "#6B7280") for v in ev_vals]
    ax1.barh(y, ev_vals, color=cols1, alpha=0.88, height=0.56)
    ax1.axvline(0, color="#374151", linewidth=0.9)
    for yi, v, wr, pr in zip(y, ev_vals, ablation_df["单笔胜率%"], ablation_df["盈亏比"]):
        ax1.text(v + 0.12, yi, f"{v:+.2f}% | 胜率{wr:.1f}% 盈亏比{pr:.2f}", va="center", ha="left", fontsize=8.3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.set_xlabel("单笔平均净收益 (%)")
    ax1.set_title("同买点（MA10缩量低吸+共振）6种卖法 · 逐笔期望与盈亏比", fontsize=11.2, pad=10)
    ax1.set_xlim(min(0, ev_vals.min()-1), max(ev_vals.max() * 1.9, 7.6))
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    tot = ablation_df["组合累计%"].to_numpy(dtype=float)
    sh = ablation_df["组合夏普"].to_numpy(dtype=float)
    b50 = ablation_df["捕获>=50%"].to_numpy(dtype=int)
    b100 = ablation_df["捕获翻倍"].to_numpy(dtype=int)
    ax2.barh(y, tot, color="#059669", alpha=0.86, height=0.56)
    ax2.axvline(0, color="#374151", linewidth=0.9)
    for yi, tv, sv, c50, c100 in zip(y, tot, sh, b50, b100):
        ax2.text(
            tv + 2.5,
            yi,
            f"{tv:+.1f}% | 夏普{sv:.2f} | >=50%:{c50}笔 / 翻倍:{c100}笔",
            va="center",
            ha="left",
            fontsize=8.1,
        )
    ax2.set_xlabel("3年组合累计收益 (%)")
    ax2.set_title("同买点 6 种卖法：模拟账户收益、夏普与大牛捕获权衡", fontsize=11.2, pad=10)
    ax2.set_xlim(min(0, tot.min()-2), max(tot.max() + 108, 222))
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_regime_and_yearly(
    breadth_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    hs300_ann: dict[int, float],
    out_path: Path,
) -> None:
    """左图：单日热点企稳广度（市场情绪共振）与单笔期望/胜率关系；右图：关键策略分年度收益 vs 沪深300。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3))

    # 左图：广度共振效应
    x1 = np.arange(len(breadth_df))
    ev = breadth_df["单笔期望%"].to_numpy(dtype=float)
    wr = breadth_df["单笔胜率%"].to_numpy(dtype=float)
    cols = ["#DC2626" if v > 0 else "#6B7280" for v in ev]
    b = ax1.bar(x1, ev, width=0.52, color=cols, alpha=0.88, label="单笔期望收益%")
    ax1.axhline(0, color="#374151", linewidth=0.9)
    for rect, v, n_c in zip(b, ev, breadth_df["笔数"]):
        va = "bottom" if v >= 0 else "top"
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            v + (0.20 if v >= 0 else -0.22),
            f"{v:+.2f}%\n(n={int(n_c)})",
            ha="center",
            va=va,
            fontsize=8.1,
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(breadth_df["当日全市场企稳数"].tolist(), fontsize=8.8)
    ax1.set_ylabel("单笔期望净收益 (%)")
    ax1.set_ylim(min(ev.min() - 2.0, -4.0), max(ev.max() + 2.4, 8.6))
    ax1.set_title("情绪共振机制（全样本无大盘开关）：S3 已平仓样本按企稳家数分组", fontsize=10.8, pad=10)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax1_r = ax1.twinx()
    ax1_r.plot(x1, wr, color="#2563EB", marker="o", linewidth=2.0, label="单笔胜率%")
    for xi, wv in zip(x1, wr):
        ax1_r.text(
            xi,
            wv + 2.4,
            f"{wv:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1D4ED8",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82),
        )
    ax1_r.set_ylabel("单笔胜率 (%)", color="#1D4ED8")
    ax1_r.set_ylim(0, 110)

    # 右图：分年度收益对比（2024 / 2025 / 2026）
    pick_names = [
        "S0_基准_次日开盘追高",
        "S3_MA10缩量低吸_无择时",
        "S5_MA10低吸+共振+分批止盈",
        "S7_MA10低吸+共振+固定+30%",
    ]
    short_labels = ["沪深300", "S0追高", "S3无择时低吸", "S5共振+分批", "S7共振+30%"]
    years = [2024, 2025, 2026]
    yr_colors = {2024: "#2563EB", 2025: "#059669", 2026: "#EA580C"}

    data_by_yr: dict[int, list[float]] = {yr: [hs300_ann.get(yr, 0.0) * 100.0] for yr in years}
    sub_map = summary_df.set_index("策略")
    for nm in pick_names:
        for yr in years:
            data_by_yr[yr].append(float(sub_map.loc[nm, f"{yr}%"]) if nm in sub_map.index else 0.0)

    x2 = np.arange(len(short_labels))
    w = 0.25
    for idx_y, yr in enumerate(years):
        vals = data_by_yr[yr]
        bars = ax2.bar(x2 + (idx_y - 1) * w, vals, width=w, color=yr_colors[yr], alpha=0.88, label=f"{yr}年")
        for rect, v in zip(bars, vals):
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                v + (1.8 if v >= 0 else -2.2),
                f"{v:+.0f}%",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.4,
            )
    ax2.axhline(0, color="#374151", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_labels, fontsize=8.8)
    ax2.set_ylabel("年度收益率 (%)")
    hs26 = hs300_ann.get(2026, 0.0) * 100.0
    ax2.set_title(f"分年度模拟表现：牛熊切换（2026沪深300 {hs26:+.1f}%）下的抗跌力", fontsize=10.8, pad=10)
    ax2.set_ylim(-110, max(100, np.max(list(data_by_yr.values()))+16))
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_consecutive(stress: pd.DataFrame, out_path: Path) -> None:
    """按起点展示重开账户的 12 个月收益及对应区间最大回撤。"""
    part = stress[(stress.区间 == "12个月") & (stress.费率倍数 == 1)]
    if part.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 7.2), sharex=True, height_ratios=[1.4, 1])
    colors = ["#728093", "#007777", "#3073bf", "#ac7930", "#986ea5", "#b24230"]
    for (name, g), color in zip(part.groupby("策略", sort=False), colors):
        x = np.arange(len(g))
        for ax, key in zip(axes, ["累计收益", "最大回撤"]):
            ax.plot(x, 100*g[key], color=color, marker="o", ms=3, lw=1.8, label=name[3:])
    axes[0].axhline(0, color="#657380", lw=.9)
    axes[0].set_ylabel("累计收益 (%)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False)
    axes[1].set_ylabel("最大回撤 (%)")
    axes[1].set_xticks(x[::2], g.开始.str[:7].iloc[::2], rotation=25)
    axes[1].set_xlabel("独立建仓月份  ·  窗口互相重叠  ·  末月截至缓存最后交易日")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("连续二板  |  不同起点的十二个月持有结果", fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@dataclass
class WaveInputs:
    dates: list[str]
    arrays: dict[str, dict[str, Any]]
    events: pd.DataFrame
    valid_events: list
    breadth: dict[str, int]
    benchmark: pd.Series
    yearly: dict[int, float]
    candidates: Callable[..., list[TradeRecord]]
    sessions: list[str]
    index_close: pd.Series


def load_wave_inputs(
    events_csv: Path, klines_gz_path: Path, hs300_csv_path: Path, *,
    start_date: str = "2024-01-02",
) -> WaveInputs:
    """共用信号生成逻辑，保留所有候选，资金约束在账户中处理。"""
    events = pd.read_csv(events_csv, dtype={"code": str})
    klines = pd.read_csv(klines_gz_path)
    hs300 = pd.read_csv(hs300_csv_path).sort_values("date").reset_index(drop=True)
    hs300["ma20"] = hs300["close"].rolling(20, min_periods=10).mean()
    hs300["above_ma20"] = (hs300["close"] > hs300["ma20"]).astype(int)
    hs_by_date = hs300.set_index("date").to_dict("index")

    trading_dates = [d for d in hs300["date"].astype(str).tolist() if d >= start_date]
    hs300_nav = hs300.loc[hs300["date"] >= start_date].set_index("date")["close"]
    hs300_nav.index = pd.to_datetime(hs300_nav.index)
    hs300_rets = hs300_nav.pct_change().dropna()
    hs300_ann = {
        int(yr): float((1.0 + grp).prod() - 1.0)
        for yr, grp in hs300_rets.groupby(hs300_rets.index.year)
    }

    stock_arrays: dict[str, dict[str, Any]] = {}
    for sym, grp in klines.groupby("symbol"):
        _, lr = classify_board(str(sym))
        stock_arrays[str(sym)] = _prepare_stock_arrays(grp, lr)

    sessions = hs300["date"].tolist()
    next_session = dict(zip(sessions, sessions[1:]))
    stock_days = set(trading_dates)
    if not stock_days:
        raise ValueError("没有可用交易日")
    # 旧缓存允许涨停价下方一分钱。仅保留两次收盘都达到理论价格的事件。

    ev_items: list[tuple[pd.Series, dict[str, Any], int]] = []
    for _, ev in events.iterrows():
        sym = str(ev["symbol"])
        arr = stock_arrays.get(sym)
        if arr is None:
            continue
        t = arr["date_to_idx"].get(str(ev["trigger_date"]))
        if t is None:
            continue
        first = arr["date_to_idx"].get(str(ev["first_zt_date"]))
        if first is None or not (arr["is_zt_close"][first] and arr["is_zt_close"][t]):
            continue
        ev_items.append((ev, arr, t))

    # 严格收盘计算“每日收盘全市场 MA10 缩量企稳热点股家数”（仅用 <= sig_date 收盘数据）
    close_breadth: dict[str, int] = {}
    for ev, arr, t in ev_items:
        s_u = signal_ma10_shrink_lowbuy(arr, t, ev, structural_filter=False)
        if s_u is not None:
            sd = str(arr["dates"][s_u])
            close_breadth[sd] = close_breadth.get(sd, 0) + 1

    def candidates(
        name: str,
        sig_fn: SignalFn,
        exit_mode: str,
        *,
        use_hs_ma20: bool = False,
        min_breadth: int = 0,
        gap_cap: float | None = 0.03,
        sl: float = -.12,
        take_profit: float = .30,
        consecutive: bool = False,
    ) -> list[TradeRecord]:
        trades: list[TradeRecord] = []
        for ev, arr, t in ev_items:
            if consecutive and ev["gap_days"] != 1:
                continue
            s_idx = sig_fn(arr, t, ev)
            if s_idx is None:
                continue
            sig_date = str(arr["dates"][s_idx])
            if use_hs_ma20:
                hm = hs_by_date.get(sig_date)
                if not hm or not hm["above_ma20"]:
                    continue
            if min_breadth > 0 and close_breadth.get(sig_date, 0) < min_breadth:
                continue

            ent_dt = next_session.get(sig_date)
            if ent_dt not in stock_days:
                continue
            entry_idx = arr["date_to_idx"].get(ent_dt)
            # 拒单也保留候选及顺序。竞价结果只影响该笔是否成交。
            missing = entry_idx is None
            ref = arr["reference"][entry_idx] if not missing else arr["raw_close"][s_idx]
            limit = np.floor(ref * (1 + (gap_cap if gap_cap is not None else arr["ratio"])) * 100
                             + (1e-8 if gap_cap is not None else .50000001)) / 100
            sim = None if missing else simulate_exit_from_entry(
                arr, entry_idx, exit_mode=exit_mode, hard_stop=sl, take_profit=take_profit
            )
            if sim is None:
                sim = dict(exit_idx=None, net_return=np.nan, peak_return=np.nan,
                           eff_exit_price=None, exit_reason="拒单", partial_exit_date=None,
                           partial_exit_frac=0., partial_realized_ratio=0.)
            exit_idx = sim["exit_idx"]
            ext_dt = str(arr["dates"][exit_idx]) if exit_idx is not None else None
            last = exit_idx if exit_idx is not None else arr["n"] - 1
            trades.append(
                TradeRecord(
                    strategy=name,
                    symbol=str(ev["symbol"]),
                    code=str(ev["code"]),
                    name=str(ev["name"]),
                    board=str(ev["board"]),
                    trigger_date=str(ev["trigger_date"]),
                    gap_days=int(ev["gap_days"]),
                    signal_date=sig_date,
                    entry_date=ent_dt,
                    exit_date=ext_dt,
                    entry_price=np.nan if missing else float(arr["ao"][entry_idx]),
                    order_limit=limit,
                    rejected="缺少开盘" if sim["exit_reason"] == "拒单" else "",
                    exit_price=sim["eff_exit_price"],
                    net_return=sim["net_return"],
                    peak_return=sim["peak_return"],
                    hold_days=0 if missing else int(last - entry_idx),
                    exit_reason=sim["exit_reason"],
                    trigger_year=int(str(ev["trigger_date"])[:4]),
                    entry_year=int(ent_dt[:4]),
                    rank_score=compute_candidate_rank_score(ev),
                    partial_exit_date=sim["partial_exit_date"],
                    partial_exit_frac=sim["partial_exit_frac"],
                    partial_realized_ratio=sim["partial_realized_ratio"],
                )
            )

        return trades

    return WaveInputs(trading_dates, stock_arrays, events, ev_items, close_breadth,
                      hs300_nav, hs300_ann, candidates, sessions, hs300.set_index("date")["close"])


def run_wave2_backtest_suite(
    events_csv: Path,
    klines_gz_path: Path,
    hs300_csv_path: Path,
    *,
    output_dir: str | Path = "outputs",
    max_positions: int = 5,
    hard_stop: float = -0.12,
) -> Path:
    """加载本地缓存数据，执行全套递进买法/卖法消融/跨周期检验并输出报告与高清图表。"""
    out_root = Path(output_dir)
    charts_dir = out_root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    configure_chinese_font()

    inputs = load_wave_inputs(events_csv, klines_gz_path, hs300_csv_path)
    trading_dates, stock_arrays = inputs.dates, inputs.arrays
    events, ev_items, close_breadth = inputs.events, inputs.valid_events, inputs.breadth
    hs300_nav, hs300_ann = inputs.benchmark, inputs.yearly

    def _run_strategy(*, compute_rnd=True, **spec):
        spec.setdefault("sl", hard_stop)
        trades = inputs.candidates(**spec)
        nav, pm = simulate_portfolio_curve(
            trades, stock_arrays, trading_dates, max_positions=max_positions
        )
        rnd_med = (
            compute_random_order_median_return(
                trades, stock_arrays, trading_dates, max_positions=max_positions, n_trials=15
            )
            if compute_rnd
            else None
        )
        return trades, nav, pm, rnd_med

    # 1. 递进式 8 策略主对比：从“次日追高(-98%)”到“回踩低吸+大盘择时+情绪共振+分批/固定止盈”
    strategy_specs: list[dict[str, Any]] = [
        dict(name="S0_基准_次日开盘追高", sig_fn=signal_next_day_chase, exit_mode="trail15", use_hs_ma20=False, min_breadth=0, gap_cap=None),
        dict(name="S1_旧范式_回踩反攻追阳", sig_fn=signal_ma10_reclaim_chase, exit_mode="two_stage", use_hs_ma20=False, min_breadth=0, gap_cap=None),
        dict(name="S2_MA20深洗低吸+大盘择时", sig_fn=signal_ma20_shrink_lowbuy, exit_mode="partial_tp30_runner", use_hs_ma20=True, min_breadth=0, gap_cap=0.03),
        dict(name="S3_MA10缩量低吸_无择时", sig_fn=signal_ma10_shrink_lowbuy, exit_mode="partial_tp30_runner", use_hs_ma20=False, min_breadth=0, gap_cap=0.03),
        dict(name="S4_MA10低吸+大盘MA20择时", sig_fn=signal_ma10_shrink_lowbuy, exit_mode="partial_tp30_runner", use_hs_ma20=True, min_breadth=0, gap_cap=0.03),
        dict(name="S5_MA10低吸+共振+分批止盈", sig_fn=signal_ma10_shrink_lowbuy, exit_mode="partial_tp30_runner", use_hs_ma20=True, min_breadth=4, gap_cap=0.03),
        dict(name="S6_MA10低吸+共振+两段追踪", sig_fn=signal_ma10_shrink_lowbuy, exit_mode="two_stage", use_hs_ma20=True, min_breadth=4, gap_cap=0.03),
        dict(name="S7_MA10低吸+共振+固定+30%", sig_fn=signal_ma10_shrink_lowbuy, exit_mode="fixed_tp30", use_hs_ma20=True, min_breadth=4, gap_cap=0.03),
    ]

    nav_map, main_rows, periods, ledgers, all_orders = {}, [], [], [], []
    split_day = "2025-07-01"
    checks = []
    calendar = pd.DatetimeIndex(trading_dates).to_period("M")
    starts = np.flatnonzero(~calendar.duplicated())
    starts = [i for i in starts if calendar[i]+11 <= calendar[-1]]


    def evaluate(spec, *, detail=False):
        trades, nav, pm, rnd = _run_strategy(**spec)
        name = spec["name"]
        row = _summarize_trades(name, trades, pm, rnd_median_tot=rnd)
        if detail:
            nav_map[name] = nav
            ledgers.extend(asdict(t) for t in pm["fills"])
            all_orders.extend(dict(strategy=name, **o) for o in pm["orders"])
            if name.startswith("S5_"):
                pd.DataFrame([dict(symbol=t.symbol, name=t.name, signal=t.signal_date,
                                   auction=t.entry_date, score=t.rank_score) for t in trades]).to_csv(
                    out_root / "wave2_candidates.csv", index=False)
        if spec.get("consecutive"):
            for multiplier in (1., 2.):
                for i in [None, *starts]:
                    dates = trading_dates if i is None else trading_dates[i:calendar.searchsorted(calendar[i]+12)]
                    subset = [t for t in trades if dates[0] <= t.entry_date <= dates[-1]]
                    _, replay = simulate_portfolio_curve(
                        subset, stock_arrays, dates, max_positions=max_positions, cost_multiplier=multiplier
                    )
                    checks.append(dict(策略=name, 区间="全程" if i is None else "12个月",
                                       费率倍数=multiplier, 开始=dates[0], 结束=dates[-1],
                                       买入=replay["executed_trades"], 累计收益=replay["total_return"],
                                       最大回撤=replay["max_drawdown"]))
        # 两段各自从空仓重开，截点前仍持有的仓位沿用当日收盘估值。
        for tag, dates in [("前段", [d for d in trading_dates if d < split_day]),
                           ("后段", [d for d in trading_dates if d >= split_day])]:
            if not dates:
                continue
            subset = [t for t in trades if dates[0] <= t.entry_date <= dates[-1]]
            _, metrics = simulate_portfolio_curve(subset, stock_arrays, dates, max_positions=max_positions)
            row[tag+"累计%"] = round(metrics["total_return"] * 100, 2)
            periods.append(dict(策略=name, 时段=tag, 开始=dates[0], 结束=dates[-1],
                                买入=metrics["executed_trades"], 累计收益=metrics["total_return"],
                                最大回撤=metrics["max_drawdown"]))
        return row

    for spec in strategy_specs:
        main_rows.append(evaluate(spec, detail=True))
    summary = pd.DataFrame(main_rows)
    base = dict(sig_fn=signal_ma10_shrink_lowbuy, use_hs_ma20=True, min_breadth=4)
    exits = [("固定止盈30%", "fixed_tp30"), ("分批止盈", "partial_tp30_runner"),
             ("两段追踪", "two_stage"), ("高点回撤15%", "trail15"),
             ("持有30日", "fixed_hold30"), ("跌破MA10", "ma10_only")]
    ablation = pd.DataFrame([evaluate(dict(base, name=label, exit_mode=mode)) for label, mode in exits])
    combos = [dict(base, name=f"连板 止损{sl}% 止盈{tp}%", consecutive=True, sl=-sl/100,
                   take_profit=tp/100, exit_mode="fixed_tp30")
              for sl, tp in [(8,20), (10,25), (12,30), (12,40), (15,50)]]
    combos.append(dict(base, name="连板 止损12% 分批30%", consecutive=True, sl=-.12,
                       exit_mode="partial_tp30_runner"))
    gap = pd.DataFrame([evaluate(spec, detail=True) for spec in combos])
    stress = pd.DataFrame(checks)
    summary_checks = []
    for (label, mult), g in stress.groupby(["策略","费率倍数"], sort=False):
        w = g[g.区间 == "12个月"]
        full = g[g.区间 == "全程"].iloc[0]
        summary_checks.append(dict(策略=label, 费率倍数=mult, 全程收益=f"{full.累计收益:.2%}",
                                   窗口=len(w), 正收益=int((w.累计收益>0).sum()),
                                   中位收益=f"{w.累计收益.median():.2%}",
                                   最差收益=f"{w.累计收益.min():.2%}",
                                   最深回撤=f"{w.最大回撤.min():.2%}"))
    fills = pd.DataFrame(ledgers, columns=TradeRecord.__dataclass_fields__)
    flagship = fills[fills.strategy.astype(str).str.startswith("S5_")]
    best = flagship.dropna(subset=["exit_date"]).sort_values("net_return", ascending=False).head(15)
    cols = ["code", "name", "entry_date", "exit_date", "shares", "net_return", "exit_reason"]
    top = best[cols].copy()
    top["net_return"] = top.net_return.map(lambda r: f"{r:+.2%}")
    top.columns = ["代码", "股票", "买入", "平仓", "买入股数", "净收益", "退出原因"]
    s3 = fills[fills.strategy.astype(str).str.startswith("S3_") & fills.exit_date.notna()]
    breadth_rows = []
    breadth_values = s3.signal_date.map(close_breadth)
    for label, low, high in [("1",1,1), ("2~3",2,3), ("4~6",4,6), ("7~12",7,12), ("≥13",13,np.inf)]:
        vals = s3.loc[breadth_values.between(low, high), "net_return"]
        breadth_rows.append(dict(当日全市场企稳数=label, 笔数=len(vals),
                                 **{"单笔胜率%": (vals>0).mean()*100, "单笔期望%": vals.mean()*100}))
    breadth = pd.DataFrame(breadth_rows)
    for suffix, table in [
        ("stress", stress), ("strategy_summary", summary), ("exit_ablation", ablation), ("period_split", pd.DataFrame(periods)),
        ("consecutive", gap), ("best_strategy_trades", flagship), ("all_fills", fills),
        ("orders", pd.DataFrame(all_orders)), ("breadth_resonance", breadth),
        ("nav", pd.DataFrame(nav_map).rename_axis("date").reset_index()),
    ]:
        table.to_csv(out_root / f"wave2_{suffix}.csv", index=False)

    _plot_consecutive(stress, charts_dir / "wave2_consecutive.png")
    _plot_equity_curves({k: v for k,v in nav_map.items() if k.startswith("S")}, hs300_nav,
                        charts_dir / "wave2_portfolio_equity.png", max_positions)
    if summary["平仓"].min() and ablation["平仓"].min():
        _plot_strategy_bars(summary, charts_dir / "wave2_strategy_metrics.png")
        _plot_exit_ablation(ablation, charts_dir / "wave2_exit_ablation.png")
    if breadth["笔数"].min():
        _plot_regime_and_yearly(breadth, summary, hs300_ann, charts_dir / "wave2_regime_and_yearly.png")

    show = ["策略","候选","委托","模拟买入","平仓","未平仓","单笔胜率%","单笔期望%",
            "组合累计%","最大回撤%","随机排序中位%","前段累计%","后段累计%"]
    def table_view(df):
        return _df_to_md(df[[c for c in show if c in df]])
    stale = fills[fills.exit_date.isna() & (fills.mark_date != trading_dates[-1])]
    warning = "主策略及连板对照的期末持仓均有末日行情。"
    if len(stale):
        warning = ("**缺失行情警告**　以下持仓仅按旧价暂估，资金与仓位继续冻结。"
                   "未核实停牌或退市处置，相关组合收益不可直接采用。\n\n"
                   + _df_to_md(stale[["strategy","symbol","name","entry_date","mark_date"]]))
    lines = [
        "# 二波回测复核版", "",
        f"{trading_dates[0]} 至 {trading_dates[-1]}，100 万元，最多持有 {max_positions} 只。"
        f"原事件 {len(events)} 条，匹配日线且两板均达到理论涨停价 {len(ev_items)} 条。"
        f"沪深 300 同期 {hs300_nav.iloc[-1]/hs300_nav.iloc[0]-1:+.2%}。", "",
        "买入和委托按笔计，候选包括竞价未成交与无空位的信号。单笔统计只含已平仓交易，组合净值含未平仓估值。"
        "前后段以 2025-07-01 为界分别空仓起步，信号保留预热数据。"
        "随机排序列为 15 次打乱同日候选的累计收益中位数。", "",
        "## 八种策略", "", table_view(summary), "", warning, "",
        "![净值与回撤](charts/wave2_portfolio_equity.png)", "",
        "## 连续二板，MA10 缩量低吸，沪深 300 高于 MA20，企稳至少四只", "",
        table_view(gap), "", "组合及参数在已看过的样本上比较。不同卖法会改变后续空位，实际买入股票也会改变。", "",
        "## 连板策略的起点与成本敏感性", "",
        "每月首个交易日独立重开，持有十二个自然月，最后一个月截至行情末日。"
        "窗口高度重叠。费率倍数 2 表示买卖合计 42 个基点。", "",
        _df_to_md(pd.DataFrame(summary_checks)), "", "[逐窗口结果](wave2_stress.csv)", "",
        "![按起点比较](charts/wave2_consecutive.png)" if starts else "", "",
        "## 全部两板的退出对照", "", table_view(ablation), "",
        "## S5 账户涨幅前十五的已平仓交易", "", _df_to_md(top) if len(top) else "暂无平仓交易。", "",
        "[S5 候选](wave2_candidates.csv) · [S5 成交](wave2_best_strategy_trades.csv) · "
        "[委托](wave2_orders.csv) · [主策略与连板成交](wave2_all_fills.csv) · [净值](wave2_nav.csv) · "
        "[分段](wave2_period_split.csv) · [连板汇总](wave2_consecutive.csv)", "",
        "## 执行假设与限制", "",
        "- 收盘确认，次日竞价前按现金、空位、排序和申报限价确定数量。不递补拒单，不使用同次卖出回款。"
        "低吸限价为参考价上浮 3% 后向下取分，追涨对照用涨停价预留。涨停开盘不买，跌停开盘不卖。",
        "- 买入日收盘可发卖出信号，下一交易日开盘起尝试。到期也须等待可成交开盘。"
        "买入按 100 股取整，科创板至少 200 股。分批按入场股数取整，不足两笔时首次止盈全部卖出。",
        "- 以原价定量，持有收益用复权价格近似。买 8、卖 13 个基点，现金年息 1.5%，按 252 个交易日折算。"
        "未建模最低佣金、公司行动后股数变化、委托排队、成交容量和冲击成本。",
        "- 末日未平仓按最近收盘估值，见 mark_date。个股停牌或行情缺失时沿用上次估值。"
        "股票池按扫描时活跃状态筛选，历史 ST、退市和除权参考价仍需独立核对。历史结果仅用于研究。", "",
    ]
    report = out_root / "report_wave2_backtest.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
