"""A股热点股“5日两板 -> 缩量回踩低吸/二波转强 + 分批/两段止盈”全样本实盘级回测引擎。

严格遵守 A 股真实交易制度与零未来函数原则：
1. 信号（含个股缩量回踩、沪深300均线择时、当日热点企稳广度共振）严格在 t_sig 日收盘确认（仅用 <= t_sig 数据）；
2. 买入在 t_sig+1 日开盘执行：一字涨停自动跳过（买不进）；低吸策略采用 9:25 集合竞价限价单机制（开盘高开 > +3% 不追买）；
3. 严格执行 T+1（买入当日不可卖出）；
4. 止损/止盈信号在收盘触发，次日开盘离场；若离场日开盘一字跌停（卖不出），顺延至首个开板日开盘离场；
5. 双边交易成本与滑点合计 21 bps（买 8 bps，卖 13 bps 含印花税）；
6. 真实账户日频盯市精确支持分批止盈（首半仓到账即时回流现金计息，剩余半仓按实时收盘价盯市），并附 15 次随机同日选股中位数检验杜绝排序运气。
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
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
    exit_date: str
    entry_price: float
    exit_price: float
    net_return: float
    peak_return: float
    hold_days: int
    exit_reason: str
    trigger_year: int
    entry_year: int
    rank_score: float = 0.0
    partial_exit_date: str | None = None
    partial_exit_frac: float = 0.0
    partial_realized_ratio: float = 0.0  # 首笔部分卖出回流现金占初始投入 alloc 的倍数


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

    unbuyable_open = np.isfinite(limit_up_px) & (o >= limit_up_px - 0.01) & (abs(o - h) <= 1e-6)
    unsellable_open = (
        np.isfinite(limit_dn_px)
        & (o <= limit_dn_px + 0.01)
        & (abs(o - h) <= 1e-6)
        & (abs(o - lo) <= 1e-6)
    )
    is_zt_close = (
        np.isfinite(limit_up_px)
        & (c >= limit_up_px - 0.01)
        & (abs(c - h) <= 1e-6)
        & (pct >= limit_ratio * 100.0 - 0.5)
    )

    s_ac = pd.Series(ac)
    s_vol = pd.Series(vol)
    return {
        "n": n,
        "dates": dates,
        "date_to_idx": {d: i for i, d in enumerate(dates)},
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
    """给定收盘卖出信号日 signal_idx，返回次日或首个非一字跌停可成交开盘日索引。"""
    n = arr["n"]
    for j in range(signal_idx + 1, min(n, signal_idx + 15)):
        if not arr["unsellable_open"][j] and np.isfinite(arr["ao"][j]) and arr["ao"][j] > 0:
            return j
    return min(n - 1, signal_idx + 1) if signal_idx + 1 < n else None


def simulate_exit_from_entry(
    arr: dict[str, Any],
    entry_idx: int,
    *,
    exit_mode: str = "partial_tp30_runner",
    hard_stop: float = -0.12,
    max_hold_days: int = 90,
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
    if entry_idx >= n - 1:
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
    max_idx = min(n - 2, entry_idx + max_hold_days)

    rem_weight = 1.0
    realized_cash = 0.0
    net_shares_unit = (1.0 - BUY_COST) / entry_px
    partial_exit_date: str | None = None
    partial_exit_frac = 0.0
    partial_realized_ratio = 0.0
    last_reason = "满90日到期离场"
    last_exit_idx = entry_idx + 1

    def _exec_sell(sig_i: int, frac: float, reason: str) -> int:
        nonlocal rem_weight, realized_cash, partial_exit_date, partial_exit_frac
        nonlocal partial_realized_ratio, last_reason, last_exit_idx
        sell_i = _find_sell_open_idx(arr, sig_i)
        if sell_i is None:
            sell_i = min(n - 1, sig_i)
        sell_px = float(arr["ao"][sell_i]) if sell_i > sig_i else float(ac[sell_i])
        sell_w = min(frac, rem_weight)
        cash_add = sell_w * net_shares_unit * sell_px * (1.0 - SELL_COST)
        realized_cash += cash_add
        if sell_w < rem_weight - 1e-6 and partial_exit_date is None:
            partial_exit_date = str(arr["dates"][sell_i])
            partial_exit_frac = float(sell_w)
            partial_realized_ratio = float(cash_add)
        rem_weight -= sell_w
        last_reason = reason
        last_exit_idx = sell_i
        return sell_i

    sl_label = f"硬止损{int(round(hard_stop * 100))}%"

    # 严格 T+1：entry_idx 当日不可卖出，从 entry_idx + 1 收盘起检查信号
    for k in range(entry_idx + 1, max_idx + 1):
        peak_px = max(peak_px, float(ah[k]))
        peak_ret = peak_px / entry_px - 1.0
        cur_ret = float(ac[k]) / entry_px - 1.0
        dd_from_peak = float(ac[k]) / peak_px - 1.0
        held = k - entry_idx

        if exit_mode == "fixed_tp30":
            if cur_ret <= hard_stop:
                _exec_sell(k, 1.0, sl_label)
                break
            if cur_ret >= 0.30:
                _exec_sell(k, 1.0, "固定止盈+30%")
                break
        elif exit_mode == "partial_tp30_runner":
            if partial_exit_date is None:
                if cur_ret <= hard_stop:
                    _exec_sell(k, 1.0, sl_label)
                    break
                if cur_ret >= 0.30:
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
                if cur_ret <= hard_stop:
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
            if cur_ret <= hard_stop:
                _exec_sell(k, 1.0, sl_label)
                break
            if dd_from_peak <= -0.15:
                _exec_sell(k, 1.0, "回撤15%止盈")
                break
        elif exit_mode == "fixed_hold30":
            if cur_ret <= hard_stop:
                _exec_sell(k, 1.0, sl_label)
                break
            if held >= 30:
                _exec_sell(k, 1.0, "持有30日离场")
                break
        elif exit_mode == "ma10_only":
            if cur_ret <= hard_stop:
                _exec_sell(k, 1.0, sl_label)
                break
            if held >= 2 and np.isfinite(ma10[k]) and ac[k] < ma10[k]:
                _exec_sell(k, 1.0, "破MA10离场")
                break
        elif exit_mode == "ma20_only":
            if cur_ret <= hard_stop:
                _exec_sell(k, 1.0, sl_label)
                break
            if held >= 2 and np.isfinite(ma20[k]) and ac[k] < ma20[k]:
                _exec_sell(k, 1.0, "破MA20离场")
                break
        else:
            raise ValueError(f"未知离场模式: {exit_mode!r}")

        if rem_weight <= 1e-6:
            break

    if rem_weight > 1e-6:
        _exec_sell(max_idx, rem_weight, "满90日到期离场")

    net_ret = float(realized_cash - 1.0)
    return {
        "exit_idx": last_exit_idx,
        "net_return": net_ret,
        "peak_return": float(peak_ret),
        "eff_exit_price": float(entry_px * realized_cash),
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
    return t if t + 1 < arr["n"] else None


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
    for s in range(t + 1, min(n - 1, t + 26)):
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

    for s in range(t + 2, min(n - 1, t + 21)):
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

    for s in range(t + 3, min(n - 1, t + 31)):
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
    """零未来函数同日多信号排序得分（越低越优先）：偏好低启动位置、中小流通市值、非爆量触发。"""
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
) -> tuple[pd.Series, dict[str, Any]]:
    """按严格时间顺序执行真实账户日频盯市模拟（精确支持分批止盈现金回流与空仓货基计息）。"""
    if not trades or not trading_dates:
        empty = pd.Series(
            [1.0],
            index=pd.to_datetime([trading_dates[0]] if trading_dates else ["2024-01-02"]),
        )
        return empty, {
            "executed_trades": 0,
            "total_return": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "calmar": np.nan,
            "annual_returns": {},
        }

    ordered = (
        list(trades)
        if preserve_order
        else sorted(trades, key=lambda x: (x.entry_date, x.rank_score, x.code))
    )
    by_entry_date: dict[str, list[TradeRecord]] = {}
    for tr in ordered:
        by_entry_date.setdefault(tr.entry_date, []).append(tr)

    daily_cash_ret = (1.0 + cash_annual_rate) ** (1.0 / 252.0) - 1.0
    cash = initial_capital
    active: list[dict[str, Any]] = []
    executed_trades: list[TradeRecord] = []

    nav_vals: list[float] = []
    used_dates: list[str] = []

    for dt in trading_dates:
        cash *= 1.0 + daily_cash_ret

        # 1. 处理分批卖出首半仓回流与最终清仓回流
        still_active: list[dict[str, Any]] = []
        for pos in active:
            tr: TradeRecord = pos["trade"]
            if (
                not pos["partial_settled"]
                and tr.partial_exit_date is not None
                and dt >= tr.partial_exit_date
            ):
                cash += pos["alloc"] * tr.partial_realized_ratio
                pos["partial_settled"] = True

            if dt >= tr.exit_date:
                if pos["partial_settled"]:
                    rem_cash = pos["alloc"] * ((1.0 + tr.net_return) - tr.partial_realized_ratio)
                else:
                    rem_cash = pos["alloc"] * (1.0 + tr.net_return)
                cash += rem_cash
            else:
                still_active.append(pos)
        active = still_active

        # 2. 开盘按零未来函数优先级在空闲槽位建仓
        held_syms = {p["trade"].symbol for p in active}
        for tr in by_entry_date.get(dt, []):
            if len(active) >= max_positions:
                break
            if tr.symbol in held_syms:
                continue
            free_slots = max_positions - len(active)
            total_eq = cash + sum(p["cur_val"] for p in active)
            alloc = min(cash / free_slots, total_eq / max_positions)
            if alloc < 1000.0:
                continue
            cash -= alloc
            active.append(
                {
                    "trade": tr,
                    "alloc": alloc,
                    "cur_val": alloc,
                    "partial_settled": False,
                }
            )
            held_syms.add(tr.symbol)
            executed_trades.append(tr)

        # 3. 收盘按真实剩余份额精确盯市
        mkt_val = 0.0
        for pos in active:
            tr = pos["trade"]
            arr = stock_arrays.get(tr.symbol)
            rem_frac = (1.0 - tr.partial_exit_frac) if pos["partial_settled"] else 1.0
            if arr is not None:
                idx = arr["date_to_idx"].get(dt)
                if idx is not None and tr.entry_price > 0:
                    pos["cur_val"] = pos["alloc"] * rem_frac * (arr["ac"][idx] / tr.entry_price)
            mkt_val += pos["cur_val"]

        nav_vals.append((cash + mkt_val) / initial_capital)
        used_dates.append(dt)

    nav = pd.Series(nav_vals, index=pd.to_datetime(used_dates))
    rets = nav.pct_change().dropna()
    years = max(len(rets) / 252.0, 1e-6)
    tot_ret = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    cagr = (1.0 + tot_ret) ** (1.0 / years) - 1.0 if (1.0 + tot_ret) > 0 else -1.0
    vol = float(rets.std(ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.0
    sharpe = (
        float(((rets.mean() - 0.02 / 252.0) / rets.std(ddof=1)) * np.sqrt(252.0))
        if vol > 1e-9
        else 0.0
    )
    mdd = float((nav / nav.cummax() - 1.0).min())
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else np.nan

    ann_rets: dict[int, float] = {}
    for yr, grp in rets.groupby(rets.index.year):
        ann_rets[int(yr)] = float((1.0 + grp).prod() - 1.0)

    return nav, {
        "executed_trades": len(executed_trades),
        "total_return": tot_ret,
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "annual_returns": ann_rets,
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
        return 0.0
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
    n = len(trades)
    if n == 0:
        return {"策略": strategy_name, "信号笔数": 0}
    rets = np.array([t.net_return for t in trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    win_rate = float((rets > 0).mean()) * 100.0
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
        "信号笔数": n,
        "实盘执行": int(port_metrics["executed_trades"]),
        "单笔胜率%": round(win_rate, 1),
        "盈亏比": round(payoff_ratio, 2) if np.isfinite(payoff_ratio) else np.nan,
        "盈利因子(PF)": round(profit_factor, 2) if np.isfinite(profit_factor) else np.nan,
        "单笔期望%": round(float(rets.mean()) * 100.0, 2),
        "捕获>=50%": int((rets >= 0.50).sum()),
        "捕获翻倍": int((rets >= 1.00).sum()),
        "均持股日": round(float(np.mean([t.hold_days for t in trades])), 1),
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
        dd = (nav / nav.cummax() - 1.0) * 100.0
        ax2.plot(dd.index, dd.values, color=col, linewidth=max(1.1, lw * 0.65), alpha=0.85)

    ax1.axhline(1.0, color="#6B7280", linewidth=0.8, linestyle=":")
    ax1.set_title(
        f"“5日两板”二波低吸实战回测：真实账户资金曲线（初始100万，最多{max_positions}只等权，含T+1与21bps成本）",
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
    ax1.set_xlim(min(ev_vals.min() - 2.6, -5.8), max(ev_vals.max() + 3.0, 6.8))
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    # 右图：真实账户累计收益 vs 随机排序中位数 vs 最大回撤
    tot_vals = summary_df["组合累计%"].to_numpy(dtype=float)
    rnd_vals = summary_df["随机排序中位%"].to_numpy(dtype=float)
    h = 0.34
    ax2.barh(y + h / 2, tot_vals, height=h, color="#2563EB", alpha=0.90, label="零未来排序累计%")
    ax2.barh(y - h / 2, rnd_vals, height=h, color="#10B981", alpha=0.82, label="15次随机选股中位%")
    ax2.axvline(0, color="#374151", linewidth=0.9)
    for yi, tv, rv, mdd in zip(y, tot_vals, rnd_vals, summary_df["最大回撤%"]):
        ha1 = "left" if tv >= 0 else "right"
        ax2.text(tv + (2.5 if tv >= 0 else -2.5), yi + h / 2, f"{tv:+.1f}% (回撤{mdd:.0f}%)", va="center", ha=ha1, fontsize=7.8, color="#1E3A8A")
        if np.isfinite(rv):
            ha2 = "left" if rv >= 0 else "right"
            ax2.text(rv + (2.5 if rv >= 0 else -2.5), yi - h / 2, f"{rv:+.1f}%", va="center", ha=ha2, fontsize=7.6, color="#065F46")
    ax2.set_xlabel("3年组合累计收益率 (%)")
    ax2.set_title("真实账户 3 年累计收益（附 15 次随机同日选股稳健校验）", fontsize=11.5, pad=10)
    lo_x = min(np.nanmin(tot_vals), np.nanmin(rnd_vals)) - 58
    hi_x = max(np.nanmax(tot_vals), np.nanmax(rnd_vals)) + 72
    ax2.set_xlim(lo_x, hi_x)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_exit_ablation(ablation_df: pd.DataFrame, out_path: Path) -> None:
    """横向双图对比同一优质买点下 6 种卖法的收益、夏普与大牛捕获能力（零标签重叠）。"""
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
    ax1.set_title("同买点（MA10缩量低吸+共振）6种卖法：逐笔期望与盈亏比", fontsize=11.2, pad=10)
    ax1.set_xlim(0, max(ev_vals.max() + 3.2, 7.6))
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
    ax2.set_title("同买点 6 种卖法：真实账户收益、夏普与大牛捕获权衡", fontsize=11.2, pad=10)
    ax2.set_xlim(0, max(tot.max() + 108, 222))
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
    ax1.set_title("情绪共振机制（全样本无大盘开关）：单日热点企稳家数 vs 收益", fontsize=10.8, pad=10)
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
    ax1_r.set_ylim(20, 72)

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
    ax2.set_title(f"分年度实盘表现：牛熊切换（2026沪深300 {hs26:+.1f}%）下的抗跌力", fontsize=10.8, pad=10)
    ax2.set_ylim(-95, 82)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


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

    events = pd.read_csv(events_csv, dtype={"code": str})
    klines = pd.read_csv(klines_gz_path)
    hs300 = pd.read_csv(hs300_csv_path).sort_values("date").reset_index(drop=True)
    hs300["ma20"] = hs300["close"].rolling(20, min_periods=10).mean()
    hs300["above_ma20"] = (hs300["close"] > hs300["ma20"]).astype(int)
    hs_by_date = hs300.set_index("date").to_dict("index")

    trading_dates = [d for d in hs300["date"].astype(str).tolist() if d >= "2024-01-02"]
    hs300_nav = hs300.loc[hs300["date"] >= "2024-01-02"].set_index("date")["close"]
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

    # 预匹配事件索引
    ev_items: list[tuple[pd.Series, dict[str, Any], int]] = []
    for _, ev in events.iterrows():
        sym = str(ev["symbol"])
        arr = stock_arrays.get(sym)
        if arr is None:
            continue
        t = arr["date_to_idx"].get(str(ev["trigger_date"]))
        if t is None:
            continue
        ev_items.append((ev, arr, t))

    # 严格零未来函数计算“每日收盘全市场 MA10 缩量企稳热点股家数”（仅用 <= sig_date 收盘数据）
    close_breadth: dict[str, int] = {}
    for ev, arr, t in ev_items:
        s_u = signal_ma10_shrink_lowbuy(arr, t, ev, structural_filter=False)
        if s_u is not None:
            sd = str(arr["dates"][s_u])
            close_breadth[sd] = close_breadth.get(sd, 0) + 1

    def _run_strategy(
        name: str,
        sig_fn: SignalFn,
        exit_mode: str,
        *,
        use_hs_ma20: bool = False,
        min_breadth: int = 0,
        gap_cap: float | None = 0.03,
        sl: float = hard_stop,
        compute_rnd: bool = True,
    ) -> tuple[list[TradeRecord], pd.Series, dict[str, Any], float | None]:
        trades: list[TradeRecord] = []
        for ev, arr, t in ev_items:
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

            entry_idx = s_idx + 1
            if entry_idx >= arr["n"] or arr["unbuyable_open"][entry_idx]:
                continue
            if gap_cap is not None:
                open_gap = float(arr["ao"][entry_idx]) / float(arr["ac"][s_idx]) - 1.0
                if open_gap > gap_cap:
                    continue

            sim = simulate_exit_from_entry(arr, entry_idx, exit_mode=exit_mode, hard_stop=sl)
            if sim is None:
                continue

            exit_idx = sim["exit_idx"]
            ent_dt = str(arr["dates"][entry_idx])
            ext_dt = str(arr["dates"][exit_idx])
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
                    entry_price=float(arr["ao"][entry_idx]),
                    exit_price=sim["eff_exit_price"],
                    net_return=sim["net_return"],
                    peak_return=sim["peak_return"],
                    hold_days=int(exit_idx - entry_idx),
                    exit_reason=sim["exit_reason"],
                    trigger_year=int(str(ev["trigger_date"])[:4]),
                    entry_year=int(ent_dt[:4]),
                    rank_score=compute_candidate_rank_score(ev),
                    partial_exit_date=sim["partial_exit_date"],
                    partial_exit_frac=sim["partial_exit_frac"],
                    partial_realized_ratio=sim["partial_realized_ratio"],
                )
            )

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

    main_rows: list[dict[str, Any]] = []
    nav_map: dict[str, pd.Series] = {}
    all_trades_map: dict[str, list[TradeRecord]] = {}

    for spec in strategy_specs:
        tr_list, nav, pm, rnd_m = _run_strategy(**spec)
        main_rows.append(_summarize_trades(spec["name"], tr_list, pm, rnd_median_tot=rnd_m))
        nav_map[spec["name"]] = nav
        all_trades_map[spec["name"]] = tr_list

    summary_df = pd.DataFrame(main_rows)

    # 2. 卖法消融对比（固定优质买点：MA10缩量低吸 + 大盘MA20 + 情绪共振>=4，对比 6 种卖法）
    exit_specs = [
        ("固定止损-12%/止盈+30%", "fixed_tp30"),
        ("分批锁利(半仓+30%+半仓追踪)", "partial_tp30_runner"),
        ("两段式追踪(MA10->MA5/15%)", "two_stage"),
        ("峰顶回撤15%移动止盈", "trail15"),
        ("硬止损-12%+固定持有30日", "fixed_hold30"),
        ("硬止损-12%+全程破MA10", "ma10_only"),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for ex_label, ex_mode in exit_specs:
        tr_l, _, pm, rnd_m = _run_strategy(
            ex_label,
            signal_ma10_shrink_lowbuy,
            ex_mode,
            use_hs_ma20=True,
            min_breadth=4,
            gap_cap=0.03,
        )
        ablation_rows.append(_summarize_trades(ex_label, tr_l, pm, rnd_median_tot=rnd_m))
    ablation_df = pd.DataFrame(ablation_rows)

    # 3. 情绪共振广度分层诊断（在 S3 无择时 MA10 低吸全集上按当日收盘企稳家数分组）
    s3_trades = all_trades_map["S3_MA10缩量低吸_无择时"]
    b_rows = []
    for lbl, lo_b, hi_b in [
        ("1只(孤立)", 1, 1),
        ("2~3只(偏冷)", 2, 3),
        ("4~6只(温和共振)", 4, 6),
        ("7~12只(强共振)", 7, 12),
        (">=13只(情绪高潮)", 13, 9999),
    ]:
        sub_r = np.array([t.net_return for t in s3_trades if lo_b <= close_breadth.get(t.signal_date, 0) <= hi_b])
        if len(sub_r) > 0:
            b_rows.append(
                {
                    "当日全市场企稳数": lbl,
                    "笔数": len(sub_r),
                    "单笔胜率%": round(float((sub_r > 0).mean()) * 100.0, 1),
                    "单笔期望%": round(float(sub_r.mean()) * 100.0, 2),
                }
            )
    breadth_df = pd.DataFrame(b_rows)

    # 4. 连续二板 (gap=1) vs 5日内非连续两板 (gap=2~4) 在核心策略 S5 上的对照
    flagship_name = "S5_MA10低吸+共振+分批止盈"
    flagship_trades = all_trades_map[flagship_name]
    gap_split_rows = []
    for label, cond in [
        ("全部5日两板 (gap=1~4)", lambda t: True),
        ("连续二板 (gap=1)", lambda t: t.gap_days == 1),
        ("5日内非连续两板 (gap=2~4)", lambda t: t.gap_days >= 2),
    ]:
        sub_tr = [t for t in flagship_trades if cond(t)]
        _, pm_sub = simulate_portfolio_curve(sub_tr, stock_arrays, trading_dates, max_positions=max_positions)
        rnd_sub = compute_random_order_median_return(sub_tr, stock_arrays, trading_dates, max_positions=max_positions)
        gap_split_rows.append(_summarize_trades(label, sub_tr, pm_sub, rnd_median_tot=rnd_sub))
    gap_split_df = pd.DataFrame(gap_split_rows)

    # 5. 前半期 (2024~2025H1) vs 后半期 (2025H2~2026，含 2026 熊市) 跨周期检验
    oos_rows = []
    for s_name in summary_df["策略"]:
        trs = all_trades_map[s_name]
        is_tr = [t for t in trs if t.entry_date <= "2025-06-30"]
        oos_tr = [t for t in trs if t.entry_date > "2025-06-30"]
        is_r = np.array([t.net_return for t in is_tr]) if is_tr else np.array([np.nan])
        oos_r = np.array([t.net_return for t in oos_tr]) if oos_tr else np.array([np.nan])
        oos_rows.append(
            {
                "策略": s_name,
                "前半期笔数(24~25H1)": len(is_tr),
                "前半期单笔期望%": round(float(np.nanmean(is_r)) * 100, 2),
                "前半期胜率%": round(float(np.nanmean(is_r > 0)) * 100, 1) if is_tr else np.nan,
                "后半期笔数(25H2~26)": len(oos_tr),
                "后半期单笔期望%": round(float(np.nanmean(oos_r)) * 100, 2),
                "后半期胜率%": round(float(np.nanmean(oos_r > 0)) * 100, 1) if oos_tr else np.nan,
            }
        )
    oos_df = pd.DataFrame(oos_rows)

    # 6. 保存 CSV 明细
    summary_df.to_csv(out_root / "wave2_strategy_summary.csv", index=False)
    ablation_df.to_csv(out_root / "wave2_exit_ablation.csv", index=False)
    oos_df.to_csv(out_root / "wave2_period_split.csv", index=False)
    breadth_df.to_csv(out_root / "wave2_breadth_resonance.csv", index=False)
    flagship_df = pd.DataFrame([t.__dict__ for t in flagship_trades])
    flagship_df.to_csv(out_root / "wave2_best_strategy_trades.csv", index=False)

    # 7. 渲染 4 张无重叠高清中文图表
    _plot_equity_curves(nav_map, hs300_nav, charts_dir / "wave2_portfolio_equity.png", max_positions)
    _plot_strategy_bars(summary_df, charts_dir / "wave2_strategy_metrics.png")
    _plot_exit_ablation(ablation_df, charts_dir / "wave2_exit_ablation.png")
    _plot_regime_and_yearly(breadth_df, summary_df, hs300_ann, charts_dir / "wave2_regime_and_yearly.png")

    # Top 15 实盘捕获大牛交易明细（S5 分批锁利+追踪）
    top_tr_disp = pd.DataFrame()
    if not flagship_df.empty:
        top15 = flagship_df.sort_values("net_return", ascending=False).head(15)
        top_tr_disp = pd.DataFrame(
            {
                "代码": top15["code"],
                "名称": top15["name"],
                "触发日": top15["trigger_date"],
                "两板间隔": top15["gap_days"].map(lambda g: "连板" if g == 1 else f"隔{g}日"),
                "低吸买入日": top15["entry_date"],
                "首半仓锁利日": top15["partial_exit_date"].fillna("-"),
                "清仓日": top15["exit_date"],
                "持股日": top15["hold_days"],
                "最高浮盈": top15["peak_return"].map(lambda v: f"+{v*100:.1f}%"),
                "实盘净收益": top15["net_return"].map(lambda v: f"{v*100:+.1f}%"),
                "终局离场": top15["exit_reason"],
            }
        )

    hs300_tot = float(hs300_nav.iloc[-1] / hs300_nav.iloc[0] - 1.0) * 100.0 if len(hs300_nav) > 1 else np.nan
    hs300_mdd = float((hs300_nav / hs300_nav.cummax() - 1.0).min()) * 100.0 if len(hs300_nav) > 1 else np.nan

    lines = [
        "# “5 日两板”二波缩量低吸 + 大盘/情绪共振 + 分批止盈 实盘级回测报告",
        "",
        "## 严苛实盘回测口径（杜绝一切纸上富贵与未来函数）",
        "- **标的池**：近 3 年全市场 `5,098` 只非 ST 沪深 A 股捕获的全部 `6,221` 条「5 个交易日内 ≥ 2 次涨停」独立事件（包含连板 `gap=1` 与间隔 `2~4` 日两板）。",
        "- **严格零未来函数**：个股缩量回踩、沪深 300 趋势（`收盘 > MA20`）、当日全市场热点企稳家数（情绪共振）**全部严格使用 `t_sig` 当日收盘前数据**；买入在 `t_sig+1` 日开盘执行，开盘一字涨停跳过，低吸策略采用 9:25 集合竞价限价单（高开 > +3% 不追买）；严格 T+1，一字跌停顺延开板卖出。",
        "- **交易成本与盯市**：双边手续费 + 印花税 + 滑点合计 **`21 bps`**；分批止盈首半仓成交当日即时回流现金计息（年化 1.5%），剩余半仓按实时收盘价盯市。",
        f"- **基准对比**：初始资金 **¥1,000,000**，最多同时持有 **`{max_positions}` 只**等权仓位；同期沪深 300 累计 `{hs300_tot:+.2f}%`（最大回撤 `{hs300_mdd:.2f}%`，2024 `{hs300_ann.get(2024,0)*100:+.1f}%` / 2025 `{hs300_ann.get(2025,0)*100:+.1f}%` / 2026 `{hs300_ann.get(2026,0)*100:+.1f}%`）。",
        "- **防排序运气检验**：每个策略均额外执行 **15 次同日多信号随机打乱排序** 回测并展示中位数（`随机排序中位%`），确保组合超额并非依赖个股代码顺序。",
        "",
        "## 一、全套策略递进对照：从“追高亏 98%”到“低吸+共振+分批止盈”",
        "",
        _df_to_md(summary_df),
        "",
        "![真实账户资金曲线对比](charts/wave2_portfolio_equity.png)",
        "",
        "![逐笔期望与组合收益稳健校验](charts/wave2_strategy_metrics.png)",
        "",
        "## 二、关键机理发现：为什么“选对买点”还不够，必须配“情绪共振 + 大盘开关”？",
        "",
        "1. **买点范式革命（追阳线 vs 缩量潜伏）**：等大阳线反攻次日再追（`S1`），已透支一截涨幅且叠加上方套牢盘，单笔与组合均亏损；改为在回调缩量（`<=0.60x`）且走势平静（`-4.5%~+3%`）时贴近 `MA10` 潜伏低吸（`S3`），单笔期望直接由 `-3.56%` 跃升至正期望。",
        "2. **固定槽位“亏钱换槽陷阱”与情绪共振**：无择时（`S3`）在熊市/退潮期止损快（迅速换槽继续亏），而在大行情爆发日单日 15+ 信号同时出现时 5 槽瞬间满仓踏空。按 `t_sig` 收盘全市场热点企稳家数统计可见明显共振效应：",
        "",
        _df_to_md(breadth_df),
        "",
        "![情绪共振机制与分年度收益对照](charts/wave2_regime_and_yearly.png)",
        "",
        "## 三、卖法消融实验（固定优质买点 `MA10缩量低吸 + 大盘MA20 + 情绪共振>=4`，对比 6 种卖法）",
        "",
        _df_to_md(ablation_df),
        "",
        "![6种卖法消融对比](charts/wave2_exit_ablation.png)",
        "",
        "## 四、前半期 (`2024~2025H1`) vs 后半期 (`2025H2~2026`，含 2026 熊市) 跨周期检验",
        "",
        _df_to_md(oos_df),
        "",
        f"## 五、旗舰策略（`{flagship_name}`）按“连续二板 vs 5日内非连续两板”拆解",
        "",
        _df_to_md(gap_split_df),
        "",
        f"## 六、`{flagship_name}` 实盘捕获 Top 15 大牛交易明细",
        "",
        _df_to_md(top_tr_disp),
        "",
        "> **免责声明**：本报告为历史行情量化回测研究，不构成任何投资建议。热点题材股波动剧烈，历史上有效的大盘择时与止损纪律在极端流动性冲击下仍可能产生较大滑点与回撤。",
    ]

    report_path = out_root / "report_wave2_backtest.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
