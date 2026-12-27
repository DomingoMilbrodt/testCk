"""A股热点股票走势模型命令行入口 (`hot-stock`)。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from hot_stock.client import StockMeta, TencentMarketScanner
from hot_stock.detector import detect_limit_ups, extract_double_limit_up_events
from hot_stock.features import build_event_feature_row, compute_market_regime_map
from hot_stock.model import run_hot_stock_analysis
from hot_stock.report import generate_hot_stock_report

SHANGHAI_TZ = timezone(timedelta(hours=8))


def _scan_market(
    *,
    years: int = 3,
    cooldown_days: int = 60,
    max_workers: int = 24,
    data_dir: Path = Path("data"),
    limit_stocks: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    end_dt = datetime.now(tz=SHANGHAI_TZ).date()
    try:
        scan_start_dt = end_dt.replace(year=end_dt.year - years)
    except ValueError:
        scan_start_dt = end_dt.replace(year=end_dt.year - years, day=28)
    # 额外往前多拉 9 个月作为启动前 120~250 日位置与均线预热期
    fetch_start_dt = scan_start_dt - timedelta(days=270)

    scanner = TencentMarketScanner(max_workers=max_workers)
    t0 = time.time()
    print("步骤 1/3: 并发探测全量活跃沪深 A 股列表（排除 ST/*ST/退市）...")
    stocks = scanner.discover_a_shares(exclude_st=True)
    if limit_stocks:
        stocks = stocks[:limit_stocks]
    print(f"共发现 {len(stocks)} 只活跃非 ST 沪深 A 股（耗时 {time.time()-t0:.1f}s）。")

    print("步骤 2/3: 拉取沪深 300 指数用于构建每日大盘环境特征...")
    hs300_df = scanner.fetch_raw_kline("sh000300", fetch_start_dt, end_dt)
    market_regime = compute_market_regime_map(hs300_df)

    print(
        f"步骤 3/3: {max_workers} 线程扫描近 {years} 年（{scan_start_dt} ~ {end_dt}）"
        f"“5个交易日内2次涨停”事件并提取特征与后续路径..."
    )
    scan_start_str = scan_start_dt.isoformat()
    scan_end_str = end_dt.isoformat()

    def _process_one(meta: StockMeta) -> list[dict[str, Any]]:
        df = scanner.fetch_raw_kline(meta.symbol, fetch_start_dt, end_dt)
        if df.empty or len(df) < 15:
            return []
        df_zt = detect_limit_ups(df, meta.limit_ratio)
        events = extract_double_limit_up_events(
            df_zt,
            meta,
            scan_start_date=scan_start_str,
            scan_end_date=scan_end_str,
            window_days=5,
            min_limit_ups=2,
            cooldown_days=cooldown_days,
        )
        if not events:
            return []
        return [
            build_event_feature_row(df_zt, meta, ev, market_regime=market_regime)
            for ev in events
        ]

    all_rows: list[dict[str, Any]] = []
    done = 0
    t_scan = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_process_one, st) for st in stocks]
        for fut in as_completed(futs):
            done += 1
            rows = fut.result()
            if rows:
                all_rows.extend(rows)
            if done % 500 == 0 or done == len(stocks):
                elapsed = time.time() - t_scan
                print(
                    f"  进度: {done}/{len(stocks)} ({done/len(stocks)*100:.1f}%), "
                    f"已捕获事件 {len(all_rows)} 条, 耗时 {elapsed:.1f}s",
                    flush=True,
                )

    events_df = (
        pd.DataFrame(all_rows)
        .sort_values(["trigger_date", "code"])
        .reset_index(drop=True)
        if all_rows
        else pd.DataFrame()
    )

    meta_info = {
        "scanned_stocks": len(stocks),
        "scan_start": scan_start_str,
        "scan_end": scan_end_str,
        "fetch_start": fetch_start_dt.isoformat(),
        "cooldown_days": cooldown_days,
        "event_count": len(events_df),
        "unique_stocks": int(events_df["code"].nunique()) if not events_df.empty else 0,
        "scanned_at": datetime.now(tz=SHANGHAI_TZ).isoformat(timespec="seconds"),
    }
    events_df.to_csv(data_dir / "double_zt_events.csv", index=False)
    (data_dir / "scan_meta.json").write_text(
        json.dumps(meta_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return events_df, meta_info


def _cmd_scan(args: argparse.Namespace) -> int:
    events_df, meta_info = _scan_market(
        years=args.years,
        cooldown_days=args.cooldown,
        max_workers=args.workers,
        data_dir=Path(args.data_dir),
        limit_stocks=args.limit_stocks,
    )
    print(
        f"扫描完成！共采集 {len(events_df)} 条独立事件（涉及 {meta_info['unique_stocks']} 只股票），"
        f"已保存至 {Path(args.data_dir).resolve()}"
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    events_path = data_dir / "double_zt_events.csv"
    meta_path = data_dir / "scan_meta.json"
    if not events_path.exists():
        print(f"未找到缓存事件文件 {events_path}，请先运行 `hot-stock scan`。", file=sys.stderr)
        return 1
    events_df = pd.read_csv(events_path, dtype={"code": str})
    scan_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    res = run_hot_stock_analysis(events_df, data_end=scan_meta.get("scan_end"))
    report_path = generate_hot_stock_report(res, scan_meta=scan_meta, output_dir=args.output_dir)
    print(f"分析与建模完成！报告路径: {report_path.resolve()}")
    print("\n=== 核心队列汇总 ===")
    print(res.cohort_summary.to_string(index=False))
    if res.model_double is not None:
        print(
            f"\n=== 翻倍预测模型样本外表现 (LR AUC={res.model_double.lr_auc:.3f}, "
            f"HGB AUC={res.model_double.hgb_auc:.3f}) ==="
        )
        print(res.model_double.quintile_table.to_string(index=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    events_path = data_dir / "double_zt_events.csv"
    if args.refresh or not events_path.exists():
        _scan_market(
            years=args.years,
            cooldown_days=args.cooldown,
            max_workers=args.workers,
            data_dir=data_dir,
            limit_stocks=args.limit_stocks,
        )
    return _cmd_analyze(args)


def _cmd_big_run_90d(args: argparse.Namespace) -> int:
    from hot_stock.big_run_90d import collect_90d_anatomy, generate_90d_big_run_report

    data_dir = Path(args.data_dir)
    events_csv = data_dir / "double_zt_events.csv"
    anatomy_csv = data_dir / "events_90d_anatomy.csv"
    curves_json = data_dir / "big_run_90d_case_curves.json"

    if not events_csv.exists():
        print(f"未找到基础事件表 {events_csv}，请先运行 `hot-stock scan`。", file=sys.stderr)
        return 1

    if args.refresh or not anatomy_csv.exists() or not curves_json.exists():
        anatomy_df = collect_90d_anatomy(
            events_csv,
            output_anatomy_csv=anatomy_csv,
            case_trajectories_json=curves_json,
            max_workers=args.workers,
        )
    else:
        anatomy_df = pd.read_csv(anatomy_csv, dtype={"code": str})

    curves = json.loads(curves_json.read_text(encoding="utf-8")) if curves_json.exists() else []
    report_path = generate_90d_big_run_report(
        anatomy_df, curves, output_dir=args.output_dir
    )
    print(f"90日大行情挖掘与买卖路径解剖完成！报告路径: {report_path.resolve()}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from hot_stock.strategy_backtest import (
        cache_triggered_klines,
        run_wave2_backtest_suite,
    )

    data_dir = Path(args.data_dir)
    events_csv = data_dir / "double_zt_events.csv"
    klines_gz = data_dir / "triggered_klines.csv.gz"
    hs300_csv = data_dir / "hs300_benchmark.csv"

    if not events_csv.exists():
        print(f"未找到基础事件表 {events_csv}，请先运行 `hot-stock scan`。", file=sys.stderr)
        return 1

    if args.refresh or not klines_gz.exists() or not hs300_csv.exists():
        cache_triggered_klines(
            events_csv,
            klines_gz_path=klines_gz,
            hs300_csv_path=hs300_csv,
            max_workers=args.workers,
        )

    report_path = run_wave2_backtest_suite(
        events_csv,
        klines_gz,
        hs300_csv,
        output_dir=args.output_dir,
        max_positions=args.max_positions,
    )
    print(f"二波低吸+两段止盈模拟回测完成！报告路径: {report_path.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hot-stock",
        description="A股热点股票走势模型（5日两板全市场采集、90日大行情解剖与二波买卖策略回测）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text, handler in [
        ("scan", "扫描全市场近3年“5日内2次涨停”事件并落盘缓存", _cmd_scan),
        ("analyze", "基于缓存事件执行统计分析、样本外建模并生成报告与图表", _cmd_analyze),
        ("run", "一键执行扫描（自动复用缓存）+ 分析 + 建模 + 出报告", _cmd_run),
        ("big-run-90d", "挖掘后续90交易日大行情股票并解剖达峰前洗盘与见顶买卖规律", _cmd_big_run_90d),
        ("backtest", "回测二波低吸/回踩转强买法 + 两段式/分批止盈卖法及模拟账户资金曲线", _cmd_backtest),
    ]:
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("--years", type=int, default=3, help="扫描近 N 年（默认 3）")
        p.add_argument("--cooldown", type=int, default=60, help="同股去重冷却交易日数（默认 60）")
        p.add_argument("--workers", type=int, default=24, help="并发拉取线程数（默认 24）")
        p.add_argument("--max-positions", type=int, default=5, help="组合最大并发持仓只数（默认 5）")
        p.add_argument("--data-dir", default="data", help="数据缓存目录")
        p.add_argument("--output-dir", default="outputs", help="报告与图表输出目录")
        p.add_argument("--refresh", action="store_true", help="强制重新拉取数据")
        p.add_argument("--limit-stocks", type=int, default=None, help="调试用：仅扫描前 N 只股票")
        p.set_defaults(func=handler)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
