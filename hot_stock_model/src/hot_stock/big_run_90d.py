"""90个交易日大行情股票挖掘与“达峰前洗盘 / 见顶特征 / 事后买卖拆解”模块。

针对近3年全市场所有“5个交易日内出现≥2次涨停”事件（含连续二板与5日内非连续两板），
精确计算未来 90 个交易日内的最高涨幅、达峰路径、洗盘回撤、均线回踩、顶部量价特征与见顶后回吐，
先找出真正走出 90 日大行情（>=50% / 翻倍 / 3倍 / 5倍）的股票，再回过头解剖其买卖操作规律。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hot_stock.client import TencentMarketScanner, classify_board
from hot_stock.detector import detect_limit_ups
from hot_stock.report import _df_to_md, configure_chinese_font

SHANGHAI_TZ = timezone(timedelta(hours=8))

TIER_90D_ORDER = [
    "无后续行情(<15%)",
    "温和脉冲(15%~50%)",
    "大行情(50%~100%)",
    "90日翻倍股(100%~200%)",
    "90日3倍股(200%~400%)",
    "90日5倍股(>=400%)",
]

ARCHETYPE_ORDER = [
    "直冲连板型(不回头快速达峰)",
    "浅洗蓄势型(小回踩起二波)",
    "深蹲洗盘型(先砸>12%再起大牛)",
]


def classify_90d_tier(max_gain_90d: float) -> str:
    if pd.isna(max_gain_90d):
        return "样本不足"
    if max_gain_90d >= 4.0:
        return "90日5倍股(>=400%)"
    if max_gain_90d >= 2.0:
        return "90日3倍股(200%~400%)"
    if max_gain_90d >= 1.0:
        return "90日翻倍股(100%~200%)"
    if max_gain_90d >= 0.50:
        return "大行情(50%~100%)"
    if max_gain_90d >= 0.15:
        return "温和脉冲(15%~50%)"
    return "无后续行情(<15%)"


def classify_big_run_archetype(
    days_to_peak: float,
    pre_peak_min_ret: float,
    pre_peak_max_pullback: float,
) -> str:
    """将 90 日大行情股票的起爆路径归入三类核心原型。"""
    if pd.isna(days_to_peak) or pd.isna(pre_peak_min_ret):
        return "未分类"
    if pre_peak_min_ret <= -0.12:
        return "深蹲洗盘型(先砸>12%再起大牛)"
    if days_to_peak <= 20 and pre_peak_min_ret > -0.05 and (
        pd.isna(pre_peak_max_pullback) or pre_peak_max_pullback > -0.15
    ):
        return "直冲连板型(不回头快速达峰)"
    return "浅洗蓄势型(小回踩起二波)"


def extract_90d_anatomy_for_event(
    df_zt: pd.DataFrame,
    t: int,
    limit_ratio: float,
    *,
    horizon: int = 90,
) -> dict[str, Any]:
    """在单只股票已完成涨停标注的 DataFrame 上，提取触发日 t 之后 90 个交易日的完整路径解剖。"""
    n = len(df_zt)
    fwd_days = n - 1 - t
    if fwd_days < 1:
        return {}

    adj_c = df_zt["adj_close"].to_numpy(dtype=float)
    adj_h = df_zt["adj_high"].to_numpy(dtype=float)
    adj_l = df_zt["adj_low"].to_numpy(dtype=float)
    raw_c = df_zt["close"].to_numpy(dtype=float)
    raw_h = df_zt["high"].to_numpy(dtype=float)
    pre_c = df_zt["adj_pre_close"].to_numpy(dtype=float)
    vols = df_zt["volume"].to_numpy(dtype=float)
    turns = df_zt["turnover_pct"].to_numpy(dtype=float)
    dates = df_zt["date"].astype(str).to_numpy()
    is_zt = df_zt["is_limit_up"].to_numpy(dtype=bool)

    ma5 = pd.Series(adj_c).rolling(5, min_periods=3).mean().to_numpy(dtype=float)
    ma10 = pd.Series(adj_c).rolling(10, min_periods=5).mean().to_numpy(dtype=float)
    ma20 = pd.Series(adj_c).rolling(20, min_periods=10).mean().to_numpy(dtype=float)

    c_t = adj_c[t]
    end_idx = min(n - 1, t + horizon)
    seg_h = adj_h[t + 1 : end_idx + 1]
    seg_l = adj_l[t + 1 : end_idx + 1]

    rel_peak_offset = int(np.argmax(seg_h))  # 0-based within t+1..end_idx
    peak_idx = t + 1 + rel_peak_offset
    peak_high = adj_h[peak_idx]
    max_gain_90d = float(peak_high / c_t - 1.0)
    max_dd_90d = float(np.nanmin(seg_l) / c_t - 1.0)
    close_ret_90d = float(adj_c[t + horizon] / c_t - 1.0) if t + horizon < n else np.nan
    days_to_peak_90d = int(peak_idx - t)
    zt_count_90d = int(is_zt[t + 1 : end_idx + 1].sum())

    # ------------------------------------------------------------------
    # 1. 达峰前洗盘路径解剖 (t+1 .. peak_idx)
    # ------------------------------------------------------------------
    pre_seg_l = adj_l[t + 1 : peak_idx + 1]
    trough_rel = int(np.argmin(pre_seg_l))
    trough_idx = t + 1 + trough_rel
    pre_peak_min_ret = float(adj_l[trough_idx] / c_t - 1.0)
    pre_peak_trough_day = int(trough_idx - t)
    rebound_from_trough_gain = (
        float(peak_high / adj_l[trough_idx] - 1.0) if adj_l[trough_idx] > 0 else np.nan
    )

    # 达峰前“先涨后砸”的最大回撤（相对于 [t .. k] 区间内已出现的高点）
    running_hi = c_t
    worst_intra_pb = 0.0
    for k in range(t + 1, peak_idx + 1):
        pb = adj_l[k] / running_hi - 1.0
        if pb < worst_intra_pb:
            worst_intra_pb = float(pb)
        if adj_h[k] > running_hi:
            running_hi = adj_h[k]

    # 达峰前（严格不含峰顶当天）是否回踩 MA10 / MA20
    if peak_idx > t + 1:
        sl = slice(t + 1, peak_idx)
        touched_ma10 = bool(np.any(adj_l[sl] <= ma10[sl]))
        touched_ma20 = bool(np.any(adj_l[sl] <= ma20[sl]))
        broke_ma20_close = bool(np.any(adj_c[sl] < ma20[sl]))
    else:
        touched_ma10 = False
        touched_ma20 = False
        broke_ma20_close = False

    # 洗盘低点附近缩量程度（低点近3日均量 / 触发近5日均量）
    trig_vol_5d = float(np.mean(vols[max(0, t - 4) : t + 1]))
    trough_vol = float(np.mean(vols[max(t + 1, trough_idx - 2) : trough_idx + 1]))
    shakeout_vol_ratio = (
        float(trough_vol / trig_vol_5d) if trig_vol_5d > 0 else np.nan
    )

    # ------------------------------------------------------------------
    # 2. 峰顶当天特征 & 见顶后回吐与均线止盈保利润测试
    # ------------------------------------------------------------------
    peak_turnover = float(turns[peak_idx]) if np.isfinite(turns[peak_idx]) else np.nan
    pre_peak_vol_20 = (
        float(np.mean(vols[max(0, peak_idx - 20) : peak_idx]))
        if peak_idx > 0
        else np.nan
    )
    peak_vol_ratio = (
        float(vols[peak_idx] / pre_peak_vol_20)
        if np.isfinite(pre_peak_vol_20) and pre_peak_vol_20 > 0
        else np.nan
    )
    peak_upper_shadow_pct = (
        float((raw_h[peak_idx] - raw_c[peak_idx]) / raw_h[peak_idx] * 100.0)
        if raw_h[peak_idx] > 0
        else np.nan
    )
    peak_is_zt = bool(is_zt[peak_idx])
    peak_limit_px = (
        float(np.floor(pre_c[peak_idx] * (1.0 + limit_ratio) * 100.0 + 0.5) / 100.0)
        if np.isfinite(pre_c[peak_idx]) and pre_c[peak_idx] > 0
        else np.nan
    )
    peak_is_zhaban = bool(
        np.isfinite(peak_limit_px)
        and raw_h[peak_idx] >= peak_limit_px - 0.01
        and not peak_is_zt
    )

    def _post_peak_dd(k_days: int) -> float:
        if peak_idx + k_days >= n:
            return np.nan
        return float(adj_c[peak_idx + k_days] / peak_high - 1.0)

    def _first_break_gain(ma_arr: np.ndarray) -> tuple[float, float]:
        """见顶后首次收盘跌破指定均线时，相对触发价的收益及延迟天数。"""
        for j in range(peak_idx, min(n, peak_idx + 60)):
            if np.isfinite(ma_arr[j]) and adj_c[j] < ma_arr[j]:
                return float(adj_c[j] / c_t - 1.0), float(j - peak_idx)
        return np.nan, np.nan

    gain_break_ma5, days_break_ma5 = _first_break_gain(ma5)
    gain_break_ma10, days_break_ma10 = _first_break_gain(ma10)
    gain_break_ma20, days_break_ma20 = _first_break_gain(ma20)

    # 见顶后首次收盘从峰顶回撤 >= 15% 时离场保留收益
    gain_trail15 = np.nan
    for j in range(peak_idx, min(n, peak_idx + 60)):
        if adj_c[j] <= peak_high * 0.85:
            gain_trail15 = float(adj_c[j] / c_t - 1.0)
            break

    archetype = (
        classify_big_run_archetype(days_to_peak_90d, pre_peak_min_ret, worst_intra_pb)
        if max_gain_90d >= 0.50
        else "非大行情"
    )

    return {
        "max_gain_90d": max_gain_90d,
        "close_ret_90d": close_ret_90d,
        "max_dd_90d": max_dd_90d,
        "peak_date_90d": dates[peak_idx],
        "days_to_peak_90d": days_to_peak_90d,
        "zt_count_90d": zt_count_90d,
        "outcome_tier_90d": classify_90d_tier(max_gain_90d),
        "is_big50_90d": int(max_gain_90d >= 0.50),
        "is_2x_90d": int(max_gain_90d >= 1.00),
        "is_3x_90d": int(max_gain_90d >= 2.00),
        "is_5x_90d": int(max_gain_90d >= 4.00),
        "no_followup_90d": int(max_gain_90d < 0.15),
        "path_archetype_90d": archetype,
        "pre_peak_min_ret": pre_peak_min_ret,
        "pre_peak_trough_day": pre_peak_trough_day,
        "pre_peak_max_pullback": worst_intra_pb,
        "rebound_from_trough_gain": rebound_from_trough_gain,
        "touched_ma10_pre_peak": int(touched_ma10),
        "touched_ma20_pre_peak": int(touched_ma20),
        "broke_ma20_close_pre_peak": int(broke_ma20_close),
        "shakeout_vol_ratio": shakeout_vol_ratio,
        "peak_day_turnover": peak_turnover,
        "peak_day_vol_ratio": peak_vol_ratio,
        "peak_day_upper_shadow_pct": peak_upper_shadow_pct,
        "peak_day_is_zt": int(peak_is_zt),
        "peak_day_is_zhaban": int(peak_is_zhaban),
        "post_peak_dd_5d": _post_peak_dd(5),
        "post_peak_dd_10d": _post_peak_dd(10),
        "post_peak_dd_20d": _post_peak_dd(20),
        "post_peak_dd_60d": _post_peak_dd(60),
        "gain_break_ma5_after_peak": gain_break_ma5,
        "days_break_ma5_after_peak": days_break_ma5,
        "gain_break_ma10_after_peak": gain_break_ma10,
        "days_break_ma10_after_peak": days_break_ma10,
        "gain_break_ma20_after_peak": gain_break_ma20,
        "days_break_ma20_after_peak": days_break_ma20,
        "gain_trail15_after_peak": gain_trail15,
    }


def collect_90d_anatomy(
    events_csv: Path,
    *,
    output_anatomy_csv: Path,
    case_trajectories_json: Path,
    max_workers: int = 32,
) -> pd.DataFrame:
    """并发拉取所有触发过 5日两板 的股票日线，补齐精确 90 日大行情与洗盘/见顶解剖字段。"""
    base_df = pd.read_csv(events_csv, dtype={"code": str})
    if base_df.empty:
        raise ValueError("事件表为空")

    min_date = pd.to_datetime(base_df["trigger_date"]).min().date() - timedelta(days=90)
    end_dt = datetime.now(tz=SHANGHAI_TZ).date()

    grouped = {
        sym: grp[["trigger_date"]].to_dict("records")
        for sym, grp in base_df.groupby("symbol")
    }
    symbols = sorted(grouped.keys())
    scanner = TencentMarketScanner(max_workers=max_workers)
    print(
        f"开始采集 {len(symbols)} 只触发股票的 90 交易日大行情与路径解剖 "
        f"(共 {len(base_df)} 条事件，{max_workers} 线程)..."
    )

    t0 = time.time()
    anatomy_map: dict[tuple[str, str], dict[str, Any]] = {}
    # 同时缓存高倍率典型案例的 0..100 日归一化轨迹用于画真实走势图
    saved_curves: dict[str, dict[str, Any]] = {}

    def _work_one(sym: str) -> tuple[list[tuple[str, str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
        _, limit_ratio = classify_board(sym)
        df = scanner.fetch_raw_kline(sym, min_date, end_dt)
        if df.empty or len(df) < 10:
            return [], []
        df_zt = detect_limit_ups(df, limit_ratio)
        date_to_idx = {str(d): i for i, d in enumerate(df_zt["date"].astype(str))}
        adj_c = df_zt["adj_close"].to_numpy(dtype=float)
        ma10 = pd.Series(adj_c).rolling(10, min_periods=5).mean().to_numpy(dtype=float)
        ma20 = pd.Series(adj_c).rolling(20, min_periods=10).mean().to_numpy(dtype=float)

        out_rows: list[tuple[str, str, dict[str, Any]]] = []
        curves: list[tuple[str, dict[str, Any]]] = []
        for rec in grouped[sym]:
            tdt = str(rec["trigger_date"])
            idx = date_to_idx.get(tdt)
            if idx is None:
                continue
            ana = extract_90d_anatomy_for_event(df_zt, idx, limit_ratio, horizon=90)
            if ana:
                out_rows.append((sym, tdt, ana))
                # 仅保留 90 日翻倍股且具备 >=95 日轨迹的曲线供绘图挑选
                if ana["max_gain_90d"] >= 1.20 and len(df_zt) - 1 - idx >= 95:
                    base_p = adj_c[idx]
                    sl = slice(idx, min(len(df_zt), idx + 111))
                    curves.append(
                        (
                            f"{sym}_{tdt}",
                            {
                                "symbol": sym,
                                "trigger_date": tdt,
                                "archetype": ana["path_archetype_90d"],
                                "max_gain_90d": ana["max_gain_90d"],
                                "days_to_peak_90d": ana["days_to_peak_90d"],
                                "pre_peak_min_ret": ana["pre_peak_min_ret"],
                                "pre_peak_trough_day": ana["pre_peak_trough_day"],
                                "rel_close": [round(float(x / base_p - 1.0), 4) for x in adj_c[sl]],
                                "rel_ma10": [
                                    round(float(x / base_p - 1.0), 4) if np.isfinite(x) else None
                                    for x in ma10[sl]
                                ],
                                "rel_ma20": [
                                    round(float(x / base_p - 1.0), 4) if np.isfinite(x) else None
                                    for x in ma20[sl]
                                ],
                            },
                        )
                    )
        return out_rows, curves

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_work_one, sym) for sym in symbols]
        for fut in as_completed(futs):
            done += 1
            rows, curves = fut.result()
            for sym, tdt, ana in rows:
                anatomy_map[(sym, tdt)] = ana
            for key, c_obj in curves:
                saved_curves[key] = c_obj
            if done % 500 == 0 or done == len(symbols):
                print(
                    f"  进度: {done}/{len(symbols)} ({done/len(symbols)*100:.1f}%), "
                    f"已剖析 {len(anatomy_map)} 条事件, 耗时 {time.time()-t0:.1f}s",
                    flush=True,
                )

    ana_records = []
    for _, row in base_df.iterrows():
        key = (str(row["symbol"]), str(row["trigger_date"]))
        ana_records.append(anatomy_map.get(key, {}))
    ana_df = pd.DataFrame(ana_records)
    merged = pd.concat([base_df.reset_index(drop=True), ana_df.reset_index(drop=True)], axis=1)

    output_anatomy_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_anatomy_csv, index=False)

    # 精选每种原型 4 只代表性高倍率标的曲线保存为轻量 JSON
    name_lookup = dict(zip(merged["symbol"], merged["name"]))
    selected_curves: list[dict[str, Any]] = []
    for arch in ARCHETYPE_ORDER:
        cands = [v for v in saved_curves.values() if v["archetype"] == arch]
        cands.sort(key=lambda x: x["max_gain_90d"], reverse=True)
        seen_syms: set[str] = set()
        picked = 0
        for item in cands:
            if item["symbol"] in seen_syms:
                continue
            seen_syms.add(item["symbol"])
            item["name"] = name_lookup.get(item["symbol"], item["symbol"])
            selected_curves.append(item)
            picked += 1
            if picked >= 4:
                break

    case_trajectories_json.write_text(
        json.dumps(selected_curves, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return merged


def _plot_90d_distribution(df90: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    colors = ["#6B7280", "#3B82F6", "#059669", "#F59E0B", "#EA580C", "#DC2626"]
    total = len(df90)
    counts = [int((df90["outcome_tier_90d"] == t).sum()) for t in TIER_90D_ORDER]
    pcts = [c / total * 100.0 for c in counts]

    x = np.arange(len(TIER_90D_ORDER))
    bars = ax1.bar(x, pcts, color=colors, alpha=0.9)
    for bar, p, c in zip(bars, pcts, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, p + 0.7, f"{p:.1f}%\n({c})", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(TIER_90D_ORDER, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("占比 (%)")
    ax1.set_title(f"5日两板触发后 90 交易日最大涨幅分布 (n={total})", fontsize=12, pad=10)
    ax1.set_ylim(0, max(pcts) * 1.25)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 右图：按两板间隔天数 (gap=1 连续二板 vs gap=2/3/4 5日内非连续两板) 对比
    gaps = [1, 2, 3, 4]
    gap_labels = ["间隔1日\n(连续二板)", "间隔2日\n(3日2板)", "间隔3日\n(4日2板)", "间隔4日\n(5日2板)"]
    r50 = [float((df90[df90["gap_days"] == g]["max_gain_90d"] >= 0.50).mean()) * 100 for g in gaps]
    r100 = [float((df90[df90["gap_days"] == g]["max_gain_90d"] >= 1.00).mean()) * 100 for g in gaps]
    rno = [float((df90[df90["gap_days"] == g]["max_gain_90d"] < 0.15).mean()) * 100 for g in gaps]

    xg = np.arange(len(gaps))
    w = 0.25
    for offset, vals, col, lab in [
        (-w, rno, "#6B7280", "90日无后续(<15%)"),
        (0, r50, "#059669", "90日大行情(>=50%)"),
        (w, r100, "#DC2626", "90日翻倍(>=100%)"),
    ]:
        bs = ax2.bar(xg + offset, vals, width=w, color=col, alpha=0.88, label=lab)
        for b in bs:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(gap_labels, fontsize=9)
    ax2.set_ylabel("占比 (%)")
    ax2.set_title("5日内2次涨停：连续二板 vs 间隔2~4日两板对比", fontsize=12, pad=10)
    ax2.set_ylim(0, max(rno + r50) * 1.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_90d_archetypes(big100: pd.DataFrame, out_path: Path) -> None:
    if big100.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # 左图：90日翻倍股三类起爆路径原型占比
    total = len(big100)
    counts = [int((big100["path_archetype_90d"] == a).sum()) for a in ARCHETYPE_ORDER]
    pcts = [c / total * 100.0 for c in counts]
    colors = ["#DC2626", "#F59E0B", "#2563EB"]
    x = np.arange(len(ARCHETYPE_ORDER))
    bars = ax1.bar(x, pcts, color=colors, alpha=0.9, width=0.52)
    for bar, p, c in zip(bars, pcts, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, p + 0.8, f"{p:.1f}%\n({c}只)", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["直冲连板型\n(不回头快达峰)", "浅洗蓄势型\n(小回踩起二波)", "深蹲洗盘型\n(先砸>12%再翻倍)"], fontsize=9)
    ax1.set_ylabel("占 90 日翻倍股比例 (%)")
    ax1.set_title(f"90日翻倍股(n={total})达峰前的洗盘路径原型", fontsize=12, pad=10)
    ax1.set_ylim(0, max(pcts) * 1.25)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 右图：达峰天数 vs 达峰前最大回撤（相对触发收盘价）散点图
    for arch, col, short in zip(
        ARCHETYPE_ORDER, colors, ["直冲连板型", "浅洗蓄势型", "深蹲洗盘型"]
    ):
        sub = big100[big100["path_archetype_90d"] == arch]
        ax2.scatter(
            sub["days_to_peak_90d"],
            sub["pre_peak_min_ret"] * 100.0,
            s=np.clip(sub["max_gain_90d"] * 22, 20, 180),
            alpha=0.68,
            color=col,
            edgecolors="white",
            linewidth=0.5,
            label=f"{short} (n={len(sub)})",
        )
    ax2.axhline(-12, color="#2563EB", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axhline(0, color="#374151", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("触发日至 90 日最高点所需交易日数")
    ax2.set_ylabel("达峰前最低价相对触发收盘价偏离 (%)")
    ax2.set_title("90日翻倍股：达峰耗时 vs 起爆前洗盘深度（点越大涨幅越高）", fontsize=11.5, pad=10)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_case_trajectories(curves: list[dict[str, Any]], out_path: Path) -> None:
    if not curves:
        return
    # 每种原型挑 2 只最具代表性的画出真实 0~105 日走势
    chosen: list[dict[str, Any]] = []
    for arch in ARCHETYPE_ORDER:
        cands = [c for c in curves if c["archetype"] == arch]
        chosen.extend(cands[:2])
    if not chosen:
        return

    n_plots = len(chosen)
    ncols = 2
    nrows = (n_plots + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, item in zip(axes_flat, chosen):
        y = np.array(item["rel_close"], dtype=float) * 100.0
        ma10 = np.array([np.nan if v is None else v * 100.0 for v in item["rel_ma10"]], dtype=float)
        ma20 = np.array([np.nan if v is None else v * 100.0 for v in item["rel_ma20"]], dtype=float)
        xs = np.arange(len(y))
        ax.plot(xs, y, color="#111827", linewidth=1.8, label="复权收盘涨幅%")
        ax.plot(xs, ma10, color="#F59E0B", linewidth=1.1, linestyle="--", label="MA10")
        ax.plot(xs, ma20, color="#2563EB", linewidth=1.1, linestyle=":", label="MA20")
        ax.axvline(90, color="#6B7280", linestyle="-.", linewidth=0.9, alpha=0.7)
        ax.axhline(0, color="#9CA3AF", linewidth=0.8)

        ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
        span = max(ymax - ymin, 20.0)
        ax.set_ylim(ymin - 0.16 * span, ymax + 0.14 * span)

        # 标出洗盘低点与 90 日最高点（避免与图例和边界碰撞）
        tr_d = int(item["pre_peak_trough_day"])
        pk_d = int(item["days_to_peak_90d"])
        if 0 < tr_d < len(y):
            ax.scatter([tr_d], [y[tr_d]], color="#2563EB", s=55, zorder=5)
            ax.annotate(
                f"洗盘低点 D{tr_d} ({item['pre_peak_min_ret']*100:+.0f}%)",
                (tr_d, y[tr_d]),
                xytext=(8, -14),
                textcoords="offset points",
                fontsize=7.8,
                color="#1D4ED8",
            )
        if 0 < pk_d < len(y):
            ax.scatter([pk_d], [y[pk_d]], color="#DC2626", s=65, zorder=5)
            pk_dx = 10 if pk_d < 35 else -76
            ax.annotate(
                f"90日峰顶 D{pk_d} (+{item['max_gain_90d']*100:.0f}%)",
                (pk_d, y[pk_d]),
                xytext=(pk_dx, -8),
                textcoords="offset points",
                fontsize=7.8,
                color="#B91C1C",
            )

        short_arch = item["archetype"].split("(")[0]
        ax.set_title(
            f"[{short_arch}] {item['name']}({item['symbol'][2:]}) 触发:{item['trigger_date']} | 90日最高+{item['max_gain_90d']*100:.0f}%",
            fontsize=10,
            pad=6,
        )
        ax.set_xlabel("触发后交易日数 (竖线=第90日)", fontsize=8.5)
        ax.set_ylabel("相对触发日收盘涨幅 (%)", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right" if pk_d < 40 else "upper left", fontsize=7.5, frameon=True)

    for ax in axes_flat[len(chosen) :]:
        ax.axis("off")

    fig.suptitle("90日翻倍大牛股真实路径案例：直冲连板 vs 浅洗二波 vs 深蹲洗盘二波", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_peak_and_exit_anatomy(big100: pd.DataFrame, out_path: Path) -> None:
    if big100.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # 左图：不同离场规则下，90日翻倍股能“保住”的中位涨幅对比
    med_peak = float(big100["max_gain_90d"].median()) * 100.0
    med_ma5 = float(big100["gain_break_ma5_after_peak"].dropna().median()) * 100.0
    med_ma10 = float(big100["gain_break_ma10_after_peak"].dropna().median()) * 100.0
    med_ma20 = float(big100["gain_break_ma20_after_peak"].dropna().median()) * 100.0
    med_tr15 = float(big100["gain_trail15_after_peak"].dropna().median()) * 100.0
    med_d90 = float(big100["close_ret_90d"].dropna().median()) * 100.0

    labels = ["理论最高点\n(上帝视角)", "见顶破MA5卖", "见顶破MA10卖", "峰顶回撤15%卖", "见顶破MA20卖", "死拿到第90天"]
    vals = [med_peak, med_ma5, med_ma10, med_tr15, med_ma20, med_d90]
    cols = ["#DC2626", "#EA580C", "#F59E0B", "#059669", "#2563EB", "#6B7280"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, color=cols, alpha=0.9, width=0.58)
    for b, v in zip(bars, vals):
        ratio = v / med_peak * 100.0 if med_peak > 0 else 0
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"+{v:.1f}%\n(保{ratio:.0f}%)", ha="center", va="bottom", fontsize=8.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("相对触发日收盘中位涨幅 (%)")
    ax1.set_title("卖法解剖：90日翻倍股在不同离场方式下的利润保留率", fontsize=11.5, pad=10)
    ax1.set_ylim(0, med_peak * 1.25)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # 右图：见顶后 5 / 10 / 20 / 60 交易日的利润回吐（从峰顶下跌幅度中位数）
    dd_labels = ["见顶后5日", "见顶后10日", "见顶后20日", "见顶后60日"]
    dd_meds = [
        float(big100["post_peak_dd_5d"].dropna().median()) * 100.0,
        float(big100["post_peak_dd_10d"].dropna().median()) * 100.0,
        float(big100["post_peak_dd_20d"].dropna().median()) * 100.0,
        float(big100["post_peak_dd_60d"].dropna().median()) * 100.0,
    ]
    x2 = np.arange(len(dd_labels))
    bars2 = ax2.bar(x2, dd_meds, color=["#F59E0B", "#EA580C", "#DC2626", "#7F1D1D"], alpha=0.9, width=0.5)
    for b, v in zip(bars2, dd_meds):
        ax2.text(b.get_x() + b.get_width() / 2, v - 1.5, f"{v:.1f}%", ha="center", va="top", fontsize=9, color="#111827")
    ax2.axhline(0, color="#374151", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dd_labels, fontsize=9)
    ax2.set_ylabel("相对 90 日最高点回撤中位数 (%)")
    ax2.set_title("见顶后不卖有多痛？90日翻倍股见顶后利润回吐节奏", fontsize=11.5, pad=10)
    ax2.set_ylim(min(dd_meds) * 1.25, 5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_90d_big_run_report(
    anatomy_df: pd.DataFrame,
    curves: list[dict[str, Any]],
    *,
    output_dir: str | Path = "outputs",
) -> Path:
    """生成 90 交易日大行情完整名单、路径解剖图表与 Markdown 深度报告。"""
    out_root = Path(output_dir)
    charts_dir = out_root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    configure_chinese_font()

    # 成熟 90 日队列（确保每条样本都走完完整 90 个交易日）
    df90 = anatomy_df[(anatomy_df["fwd_days"] >= 90) & anatomy_df["max_gain_90d"].notna()].copy()
    big50 = df90[df90["max_gain_90d"] >= 0.50].sort_values("max_gain_90d", ascending=False).copy()
    big100 = df90[df90["max_gain_90d"] >= 1.00].sort_values("max_gain_90d", ascending=False).copy()
    duds = df90[df90["max_gain_90d"] < 0.15].copy()

    # 1. 导出完整 90 日大行情股票清单 CSV（供用户逐一复盘！）
    export_cols = [
        "code",
        "name",
        "board",
        "trigger_date",
        "first_zt_date",
        "gap_days",
        "pattern",
        "est_float_cap_yi_t",
        "ret_pre_60d",
        "turnover_t",
        "max_gain_90d",
        "close_ret_90d",
        "peak_date_90d",
        "days_to_peak_90d",
        "zt_count_90d",
        "path_archetype_90d",
        "pre_peak_min_ret",
        "pre_peak_trough_day",
        "pre_peak_max_pullback",
        "touched_ma10_pre_peak",
        "touched_ma20_pre_peak",
        "shakeout_vol_ratio",
        "peak_day_turnover",
        "peak_day_vol_ratio",
        "peak_day_upper_shadow_pct",
        "peak_day_is_zhaban",
        "post_peak_dd_10d",
        "post_peak_dd_20d",
        "gain_break_ma5_after_peak",
        "gain_break_ma10_after_peak",
        "gain_break_ma20_after_peak",
    ]
    big100[[c for c in export_cols if c in big100.columns]].to_csv(
        out_root / "big_runs_90d_ge100.csv", index=False
    )
    big50[[c for c in export_cols if c in big50.columns]].to_csv(
        out_root / "big_runs_90d_ge50.csv", index=False
    )

    # 2. 渲染 4 张专题图表
    _plot_90d_distribution(df90, charts_dir / "big_run_90d_distribution.png")
    _plot_90d_archetypes(big100, charts_dir / "big_run_90d_archetypes.png")
    _plot_case_trajectories(curves, charts_dir / "big_run_90d_case_trajectories.png")
    _plot_peak_and_exit_anatomy(big100, charts_dir / "big_run_90d_peak_exit_anatomy.png")

    # 3. 构造核心统计表
    tier_rows = []
    tot90 = len(df90)
    for tier in TIER_90D_ORDER:
        sub = df90[df90["outcome_tier_90d"] == tier]
        tier_rows.append(
            {
                "90日走势层级": tier,
                "事件数": len(sub),
                "占比%": round(len(sub) / tot90 * 100, 2) if tot90 else 0.0,
                "达峰天数中位数": round(float(sub["days_to_peak_90d"].median()), 1) if len(sub) else np.nan,
                "90日内再涨停次数均值": round(float(sub["zt_count_90d"].mean()), 2) if len(sub) else np.nan,
                "第90日收盘中位收益%": round(float(sub["close_ret_90d"].median()) * 100, 2) if len(sub) else np.nan,
            }
        )
    tier_tbl = pd.DataFrame(tier_rows)

    # 按两板间隔天数对比（回应：5日内2次，不限连续二板）
    gap_rows = []
    for g, label in [
        (1, "间隔1日 (连续二板)"),
        (2, "间隔2日 (3日2板)"),
        (3, "间隔3日 (4日2板)"),
        (4, "间隔4日 (5日2板)"),
    ]:
        sub = df90[df90["gap_days"] == g]
        gap_rows.append(
            {
                "两板间隔": label,
                "样本数": len(sub),
                "90日无后续(<15%)%": round(float((sub["max_gain_90d"] < 0.15).mean()) * 100, 2),
                "90日大行情(>=50%)%": round(float((sub["max_gain_90d"] >= 0.50).mean()) * 100, 2),
                "90日翻倍(>=100%)%": round(float((sub["max_gain_90d"] >= 1.00).mean()) * 100, 2),
                "90日3倍(>=200%)%": round(float((sub["max_gain_90d"] >= 2.00).mean()) * 100, 2),
                "中位最高涨幅%": round(float(sub["max_gain_90d"].median()) * 100, 2),
            }
        )
    gap_tbl = pd.DataFrame(gap_rows)

    # 三类起爆路径原型统计（90日翻倍股 vs 90日>=50%大行情）
    arch_rows = []
    for arch in ARCHETYPE_ORDER:
        sub = big100[big100["path_archetype_90d"] == arch]
        arch_rows.append(
            {
                "90日翻倍股起爆路径原型": arch,
                "数量": len(sub),
                "占比%": round(len(sub) / len(big100) * 100, 2) if len(big100) else 0.0,
                "中位最高涨幅%": round(float(sub["max_gain_90d"].median()) * 100, 1) if len(sub) else np.nan,
                "洗盘低点相对触发价%": round(float(sub["pre_peak_min_ret"].median()) * 100, 1) if len(sub) else np.nan,
                "洗盘低点出现日(D)": round(float(sub["pre_peak_trough_day"].median()), 1) if len(sub) else np.nan,
                "达峰交易日(D)": round(float(sub["days_to_peak_90d"].median()), 1) if len(sub) else np.nan,
                "洗盘缩量比": round(float(sub["shakeout_vol_ratio"].dropna().median()), 2) if len(sub) else np.nan,
                "达峰前踩MA10%": round(float(sub["touched_ma10_pre_peak"].mean()) * 100, 1) if len(sub) else np.nan,
                "达峰前踩MA20%": round(float(sub["touched_ma20_pre_peak"].mean()) * 100, 1) if len(sub) else np.nan,
            }
        )
    arch_tbl = pd.DataFrame(arch_rows)

    # 翻倍股 vs 无后续股 触发特征直接对照表
    cmp_rows = []
    for col, label, mult in [
        ("est_float_cap_yi_t", "触发日流通市值中位数(亿)", 1.0),
        ("ret_pre_60d", "启动前60日涨幅中位数(%)", 100.0),
        ("turnover_t", "触发日换手率中位数(%)", 1.0),
        ("board_20pct", "20cm双创板占比(%)", 100.0),
        ("is_yiziban_t", "触发日一字板占比(%)", 100.0),
        ("pre_peak_min_ret", "达峰前最低价相对触发收盘偏离中位数(%)", 100.0),
        ("pre_peak_max_pullback", "达峰前中途相对早期高点最大回撤中位数(%)", 100.0),
        ("touched_ma10_pre_peak", "达峰前曾回踩 MA10 占比(%)", 100.0),
        ("touched_ma20_pre_peak", "达峰前曾回踩 MA20 占比(%)", 100.0),
        ("broke_ma20_close_pre_peak", "达峰前曾收盘跌破 MA20 占比(%)", 100.0),
        ("shakeout_vol_ratio", "低点洗盘缩量比中位数", 1.0),
        ("peak_day_turnover", "峰顶日换手率中位数(%)", 1.0),
        ("peak_day_vol_ratio", "峰顶日相对20日放量倍数", 1.0),
        ("peak_day_upper_shadow_pct", "峰顶日上影线/冲高回落(%)", 1.0),
        ("peak_day_is_zhaban", "峰顶日炸板占比(%)", 100.0),
    ]:
        v100 = float(big100[col].dropna().median() if "占比" not in label else big100[col].dropna().mean()) * mult
        v50 = float(big50[col].dropna().median() if "占比" not in label else big50[col].dropna().mean()) * mult
        vdud = float(duds[col].dropna().median() if "占比" not in label else duds[col].dropna().mean()) * mult
        cmp_rows.append(
            {
                "核心指标": label,
                f"90日翻倍股 (n={len(big100)})": round(v100, 2),
                f"90日大行情>=50% (n={len(big50)})": round(v50, 2),
                f"90日无后续<15% (n={len(duds)})": round(vdud, 2),
            }
        )
    cmp_tbl = pd.DataFrame(cmp_rows)

    # 90日翻倍股离场卖法对比表
    med_pk = float(big100["max_gain_90d"].median())
    exit_rows = []
    for label, col, d_col in [
        ("理论最高点（上帝视角）", "max_gain_90d", None),
        ("见顶后首次收盘破 MA5 卖出", "gain_break_ma5_after_peak", "days_break_ma5_after_peak"),
        ("见顶后首次收盘破 MA10 卖出", "gain_break_ma10_after_peak", "days_break_ma10_after_peak"),
        ("见顶后收盘回撤 15% 移动止盈", "gain_trail15_after_peak", None),
        ("见顶后首次收盘破 MA20 卖出", "gain_break_ma20_after_peak", "days_break_ma20_after_peak"),
        ("不卖死拿到第 90 交易日收盘", "close_ret_90d", None),
    ]:
        s = big100[col].dropna()
        med_g = float(s.median())
        avg_g = float(s.mean())
        ret_pct = med_g / med_pk * 100.0 if med_pk > 0 else np.nan
        delay = round(float(big100[d_col].dropna().median()), 1) if d_col else "-"
        exit_rows.append(
            {
                "离场方式": label,
                "中位保留涨幅%": round(med_g * 100, 1),
                "平均保留涨幅%": round(avg_g * 100, 1),
                "利润保留率(相对中位峰顶)%": round(ret_pct, 1),
                "距峰顶延迟交易日": delay,
            }
        )
    exit_tbl = pd.DataFrame(exit_rows)

    # Top 30 90日大牛股实录表
    top30 = big100.head(30).copy()
    top30_disp = pd.DataFrame(
        {
            "代码": top30["code"],
            "名称": top30["name"],
            "板块": top30["board"].map({"main": "主板", "chinext": "创业", "star": "科创"}),
            "触发日": top30["trigger_date"],
            "两板间隔": top30["gap_days"].map(lambda g: "连板" if g == 1 else f"隔{g}日"),
            "触发市值": top30["est_float_cap_yi_t"].map(lambda v: f"{v:.0f}亿" if pd.notna(v) else "-"),
            "起爆路径": top30["path_archetype_90d"].map(lambda s: s.split("(")[0]),
            "达峰前低点": top30["pre_peak_min_ret"].map(lambda v: f"{v*100:+.0f}%"),
            "90日最高涨幅": top30["max_gain_90d"].map(lambda v: f"+{v*100:.0f}%"),
            "达峰日": top30["days_to_peak_90d"].map(lambda v: f"D{int(v)}"),
            "90日内涨停数": top30["zt_count_90d"].astype(int),
            "第90日收盘": top30["close_ret_90d"].map(lambda v: f"{v*100:+.0f}%"),
        }
    )

    # 汇总文字洞察
    n_ge50 = len(big50)
    n_ge100 = len(big100)
    n_ge200 = int((df90["max_gain_90d"] >= 2.0).sum())
    n_ge400 = int((df90["max_gain_90d"] >= 4.0).sum())
    n_duds = len(duds)

    lines = [
        "# “5 个交易日内 2 次涨停”后续 90 交易日大行情股票挖掘与买卖路径解剖报告",
        "",
        "## 口径澄清与数据范围",
        "- **筛选条件**：全量非 ST 沪深 A 股（`5,098` 只）近 3 年出现过**任意“5 个交易日内 ≥ 2 次封死涨停”**（包含间隔 1 日的连续二板，以及间隔 2、3、4 日的非连续 5 日两板）。",
        f"- **完整 90 交易日观察样本**：共 **`{tot90}`** 次独立热点启动事件（均具备完整 90 个后续交易日，剔除近期未满 90 日的右删失事件；全量 6,221 条及完整名单见 [`data/events_90d_anatomy.csv`](../data/events_90d_anatomy.csv)、[`outputs/big_runs_90d_ge100.csv`](big_runs_90d_ge100.csv) 和 [`outputs/big_runs_90d_ge50.csv`](big_runs_90d_ge50.csv)）。",
        "",
        "## 一、90 个交易日内大行情产出全景",
        f"- **90日大行情 (`≥ +50%`)**：**`{n_ge50}`** 次（占比 **`{n_ge50/tot90*100:.2f}%`**）",
        f"- **90日翻倍股 (`≥ +100%`)**：**`{n_ge100}`** 次（占比 **`{n_ge100/tot90*100:.2f}%`**）",
        f"- **90日 3 倍股 (`≥ +200%`)**：**`{n_ge200}`** 次（占比 **`{n_ge200/tot90*100:.2f}%`**）",
        f"- **90日 5 倍股 (`≥ +400%`)**：**`{n_ge400}`** 次（占比 **`{n_ge400/tot90*100:.2f}%`**）",
        f"- **90日完全无后续行情 (`< +15%`)**：**`{n_duds}`** 次（占比 **`{n_duds/tot90*100:.2f}%`**）",
        "",
        _df_to_md(tier_tbl),
        "",
        "### 连续二板 vs 5 日内非连续两板（间隔 2~4 日）对比",
        "",
        _df_to_md(gap_tbl),
        "",
        "![90日最大涨幅分布与间隔对比](charts/big_run_90d_distribution.png)",
        "",
        "## 二、回过头看“怎么买”：90 日翻倍股起爆前都经历了什么洗盘？",
        "",
        _df_to_md(arch_tbl),
        "",
        "![90日翻倍股三类起爆路径原型](charts/big_run_90d_archetypes.png)",
        "",
        "### 翻倍大牛 vs 无后续行情：关键特征对照",
        "",
        _df_to_md(cmp_tbl),
        "",
        "### 真实 90 日翻倍股路径案例（含洗盘低点、MA10/MA20 与 90 日峰顶）",
        "",
        "![90日翻倍股真实轨迹案例](charts/big_run_90d_case_trajectories.png)",
        "",
        "## 三、回过头看“怎么卖”：见顶信号与利润保留测试",
        "",
        _df_to_md(exit_tbl),
        "",
        "![见顶后利润回吐与均线止盈保留率](charts/big_run_90d_peak_exit_anatomy.png)",
        "",
        "## 四、90 交易日内翻倍大牛股 Top 30 名单（完整名单见 `big_runs_90d_ge100.csv`）",
        "",
        _df_to_md(top30_disp),
        "",
        "> **免责声明**：本报告为历史行情量化实证解剖，不构成任何投资建议。",
    ]

    report_path = out_root / "report_90d_big_runs.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
