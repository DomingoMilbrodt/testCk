"""严格涨停判定与“5个交易日内出现2次涨停”事件提取器。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hot_stock.client import StockMeta


@dataclass(frozen=True)
class HotTriggerEvent:
    """单个“5日两板”热点触发事件。"""

    symbol: str
    code: str
    name: str
    board: str
    limit_ratio: float
    trigger_idx: int
    trigger_date: str
    first_zt_date: str
    gap_days: int          # 两板间隔交易日数：1=连续二板，2~4=N字反包
    pattern: str           # "连续二板" / "N字反包"
    zt_count_5d: int
    is_yiziban_t: bool     # 触发日是否一字涨停
    is_yiziban_next: bool  # 次日(t+1)是否一字涨停（决定次日能否买进）


def _round_half_up_2(val: float) -> float:
    return float(np.floor(val * 100.0 + 0.5 + 1e-9) / 100.0)


def detect_limit_ups(
    df: pd.DataFrame,
    limit_ratio: float,
    *,
    skip_first_n_if_ipo: int = 5,
    ipo_cutoff_date: str = "2023-07-01",
) -> pd.DataFrame:
    """在日线 DataFrame 上逐日标注是否封死涨停 (`is_limit_up`) 与是否一字板 (`is_yiziban`)。

    规则：
    1. 严格使用除权除息后的昨收 `adj_pre_close` 按 A 股四舍五入到分计算理论涨停价；
    2. 收盘价达到涨停价（允许 0.01 元舍入误差）且收盘价等于当日最高价（封死涨停，排除炸板）；
    3. 若首根 K 线晚于 `ipo_cutoff_date`（近3年上市次新股），跳过其上市前 5 个无涨跌幅限制交易日。
    """
    out = df.copy()
    n = len(out)
    if n == 0:
        out["pct_chg"] = pd.Series(dtype=float)
        out["is_limit_up"] = pd.Series(dtype=bool)
        out["is_yiziban"] = pd.Series(dtype=bool)
        return out

    closes = out["close"].to_numpy(dtype=float)
    highs = out["high"].to_numpy(dtype=float)
    lows = out["low"].to_numpy(dtype=float)
    pre_c = out["adj_pre_close"].to_numpy(dtype=float)

    pct_chg = np.where(pre_c > 0, (closes / pre_c - 1.0) * 100.0, np.nan)
    is_zt = np.zeros(n, dtype=bool)
    is_yizi = np.zeros(n, dtype=bool)

    first_date = str(out["date"].iloc[0])
    start_i = skip_first_n_if_ipo if first_date >= ipo_cutoff_date else 1

    for i in range(max(1, start_i), n):
        pc = pre_c[i]
        if not np.isfinite(pc) or pc <= 0:
            continue
        limit_px = _round_half_up_2(pc * (1.0 + limit_ratio))
        # 收盘达到涨停价且封死在最高价，同时实际涨幅不低于理论涨停幅度的 96%（避免极低价股 1 分钱误差误判）
        min_pct = (limit_ratio * 100.0) - 0.5
        if (
            closes[i] >= limit_px - 0.01
            and abs(closes[i] - highs[i]) <= 1e-6
            and pct_chg[i] >= min_pct
        ):
            is_zt[i] = True
            if abs(lows[i] - highs[i]) <= 1e-6:
                is_yizi[i] = True

    out["pct_chg"] = pct_chg
    out["is_limit_up"] = is_zt
    out["is_yiziban"] = is_yizi
    return out


def extract_double_limit_up_events(
    df: pd.DataFrame,
    meta: StockMeta,
    *,
    scan_start_date: str,
    scan_end_date: str,
    window_days: int = 5,
    min_limit_ups: int = 2,
    cooldown_days: int = 60,
) -> list[HotTriggerEvent]:
    """提取在 `[scan_start_date, scan_end_date]` 内“5个交易日内出现至少2次涨停”的独立热点事件。

    冷却期去重：同一只股票触发后 `cooldown_days` 个交易日内不再重复记为新启动事件，
    避免一只连板妖股在同一轮行情中被重复计数 5~10 次导致统计失真。
    """
    if df.empty or len(df) < window_days + 2:
        return []

    work = df if "is_limit_up" in df.columns else detect_limit_ups(df, meta.limit_ratio)
    dates = work["date"].astype(str).to_numpy()
    is_zt = work["is_limit_up"].to_numpy(dtype=bool)
    is_yizi = work["is_yiziban"].to_numpy(dtype=bool)

    events: list[HotTriggerEvent] = []
    last_trigger_idx = -10_000

    for i in range(1, len(work)):
        if not is_zt[i]:
            continue
        dt_str = dates[i]
        if dt_str < scan_start_date or dt_str > scan_end_date:
            continue
        if i - last_trigger_idx <= cooldown_days:
            continue

        win_start = max(0, i - window_days + 1)
        zt_indices = [j for j in range(win_start, i + 1) if is_zt[j]]
        if len(zt_indices) < min_limit_ups:
            continue

        # 找窗口内紧邻的前一个涨停日以区分“连续二板”与“N字反包”
        prev_zt_idx = zt_indices[-2]
        gap = i - prev_zt_idx
        pattern = "连续二板" if gap == 1 else "N字反包"
        next_yizi = bool(is_yizi[i + 1]) if i + 1 < len(work) else False

        events.append(
            HotTriggerEvent(
                symbol=meta.symbol,
                code=meta.code,
                name=meta.name,
                board=meta.board,
                limit_ratio=meta.limit_ratio,
                trigger_idx=i,
                trigger_date=dt_str,
                first_zt_date=dates[prev_zt_idx],
                gap_days=gap,
                pattern=pattern,
                zt_count_5d=len(zt_indices),
                is_yiziban_t=bool(is_yizi[i]),
                is_yiziban_next=next_yizi,
            )
        )
        last_trigger_idx = i

    return events
