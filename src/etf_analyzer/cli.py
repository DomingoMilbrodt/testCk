"""A股宽基 ETF 与红利 ETF 分析及回测命令行入口 (`etf-lab`，基于免费开源 AKShare)。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Sequence

from etf_analyzer.analysis import analyze_universe
from etf_analyzer.backtest import run_default_backtests
from etf_analyzer.client import FreeMarketClient, MarketDataError
from etf_analyzer.data import DataRepository, default_date_window
from etf_analyzer.report import generate_report
from etf_analyzer.returns import prepare_returns
from etf_analyzer.universe import get_universe


def _parse_date_window(
    start: str | None, end: str | None, years: int
) -> tuple[date, date]:
    if start or end:
        default_start, default_end = default_date_window(years=years, today=date.fromisoformat(end) if end else None)
        s = date.fromisoformat(start) if start else default_start
        e = date.fromisoformat(end) if end else default_end
        return s, e
    return default_date_window(years=years)


def _cmd_search(args: argparse.Namespace) -> int:
    client = FreeMarketClient()
    items = client.search_etfs(args.query, limit=args.limit)
    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2, default=str))
        return 0
    if not items:
        print(f"未检索到与 {args.query!r} 匹配的场内 ETF。")
        return 0
    print(f"{'thscode':<12} {'name':<24} {'last_price':>10} {'turnover(亿)':>14}")
    print("-" * 64)
    for it in items:
        px = it.get("last_price")
        to = it.get("turnover")
        px_str = f"{float(px):.3f}" if px == px and px is not None else "-"
        to_str = f"{float(to)/1e8:.2f}" if to == to and to is not None else "-"
        print(
            f"{str(it.get('thscode', '')):<12} "
            f"{str(it.get('name', '')):<24} "
            f"{px_str:>10} {to_str:>14}"
        )
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    etfs = get_universe(
        category=args.category,
        codes=args.codes.split(",") if args.codes else None,
    )
    start_dt, end_dt = _parse_date_window(args.start, args.end, args.years)
    repo = DataRepository(args.data_dir)
    client = FreeMarketClient(provider=args.provider, adjust=args.adjust)

    print(
        f"正在通过免费开源 AKShare ({args.provider}/{args.adjust or 'none'}) 拉取 {len(etfs)} 只 ETF 历史日线 "
        f"({start_dt.isoformat()} ~ {end_dt.isoformat()})..."
    )
    dataset = repo.fetch_and_cache(
        client,
        etfs,
        start_date=start_dt,
        end_date=end_dt,
        include_dividends=not args.skip_dividends,
    )
    print(
        f"数据已缓存至 {Path(args.data_dir).resolve()}："
        f"共 {len(dataset.close.columns)} 只有效标的，{len(dataset.close)} 个交易日。"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    etfs = get_universe(
        category=args.category,
        codes=args.codes.split(",") if args.codes else None,
    )
    repo = DataRepository(args.data_dir)

    if args.fee_bps < 0 or args.fee_bps >= 5000 or args.dca_amount <= 0:
        raise ValueError("请检查交易费率和定投金额")
    if args.adjust != "qfq" or args.provider not in ("auto", "tx") or args.skip_dividends:
        raise ValueError("回测需要 tx/qfq 和完整分红数据，其他口径可用 fetch 单独下载")
    start_dt, end_dt = _parse_date_window(args.start, args.end, args.years)
    if start_dt >= end_dt:
        raise ValueError("起始日期必须早于结束日期")
    if args.refresh or not repo.has_cached_prices(etfs):
        client = FreeMarketClient(provider="tx", adjust=args.adjust)
        print(
            f"正在通过免费开源 AKShare ({args.provider}/{args.adjust or 'none'}) 拉取 {len(etfs)} 只 ETF 历史日线 "
            f"({start_dt.isoformat()} ~ {end_dt.isoformat()})..."
        )
        dataset = repo.fetch_and_cache(
            client,
            etfs,
            start_date=start_dt,
            end_date=end_dt,
            include_dividends=not args.skip_dividends,
        )
    else:
        print(f"使用本地缓存数据: {Path(args.data_dir).resolve()}")
        dataset = repo.load_cached(etfs)

    if start_dt.isoformat() < dataset.start_date or end_dt.isoformat() > dataset.end_date:
        raise ValueError(f"请求超出缓存范围 {dataset.start_date} 至 {dataset.end_date}，请指定日期或 --refresh")
    dataset = prepare_returns(dataset, str(start_dt), str(end_dt))
    if dataset.close.empty:
        print("错误：未获取到任何有效历史行情数据。", file=sys.stderr)
        return 1

    analysis = analyze_universe(dataset, risk_free_rate=args.rf)
    bt_results, strategy_summary, dca_summary = run_default_backtests(
        dataset,
        fee_rate=args.fee_bps / 10000.0,
        risk_free_rate=args.rf,
        dca_amount=args.dca_amount,
    )
    report_path = generate_report(
        dataset,
        analysis,
        bt_results,
        strategy_summary,
        dca_summary,
        output_dir=args.output_dir, fee_bps=args.fee_bps, dca_amount=args.dca_amount,
    )
    print(f"分析与回测完成！报告路径: {report_path.resolve()}")
    print("\n=== 类别等权概览 ===")
    for _, row in analysis.category_metrics.iterrows():
        print(
            f"  {row['basket']}: 累计={row['total_return']*100:.2f}%, "
            f"年化={row['cagr']*100:.2f}%, 波动={row['ann_volatility']*100:.2f}%, "
            f"夏普={row['sharpe']:.2f}, 最大回撤={row['max_drawdown']*100:.2f}%"
        )
    print("\n=== 策略回测概览 ===")
    for _, row in strategy_summary.iterrows():
        print(
            f"  {row['strategy']}: 累计={row['total_return']*100:.2f}%, "
            f"年化={row['cagr']*100:.2f}%, 夏普={row['sharpe']:.2f}, "
            f"最大回撤={row['max_drawdown']*100:.2f}%"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etf-lab",
        description="A股宽基 ETF 与红利 ETF 历史行情获取、统计分析与策略回测工具（零 API Key）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # search
    p_search = sub.add_parser("search", help="通过免费 ETF 目录检索代码与最新行情")
    p_search.add_argument("query", help="关键词、代码或名称，如 510300 或 红利低波")
    p_search.add_argument("--limit", type=int, default=20, help="最大返回条数")
    p_search.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    p_search.set_defaults(func=_cmd_search)

    # fetch
    p_fetch = sub.add_parser("fetch", help="拉取并缓存 ETF 历史行情与分红记录")
    p_fetch.add_argument("--category", choices=["all", "broad", "dividend", "global", "full"], default="full")
    p_fetch.add_argument("--codes", help="逗号分隔自定义代码，如 510300.SH,512890.SH")
    p_fetch.add_argument("--years", type=int, default=5, help="回溯自然年数（默认 5）")
    p_fetch.add_argument("--start", help="起始日期 yyyy-MM-dd")
    p_fetch.add_argument("--end", help="结束日期 yyyy-MM-dd")
    p_fetch.add_argument("--provider", choices=["auto", "tx", "em", "sina"], default="auto", help="免费数据源选择")
    p_fetch.add_argument("--adjust", choices=["qfq", "hfq", ""], default="qfq", help="复权口径，默认前复权 qfq")
    p_fetch.add_argument("--data-dir", default="data", help="本地缓存目录")
    p_fetch.add_argument("--skip-dividends", action="store_true", help="跳过分红明细查询")
    p_fetch.set_defaults(func=_cmd_fetch)

    # run
    p_run = sub.add_parser("run", help="执行完整流程：取数/读缓存 -> 分析 -> 回测 -> 输出图表与报告")
    p_run.add_argument("--category", choices=["all", "broad", "dividend", "global", "full"], default="full")
    p_run.add_argument("--codes", help="逗号分隔自定义代码，如 510300.SH,512890.SH")
    p_run.add_argument("--years", type=int, default=5, help="回溯自然年数（默认 5）")
    p_run.add_argument("--start", help="起始日期 yyyy-MM-dd")
    p_run.add_argument("--end", help="结束日期 yyyy-MM-dd")
    p_run.add_argument("--provider", choices=["auto", "tx", "em", "sina"], default="auto", help="免费数据源选择")
    p_run.add_argument("--adjust", choices=["qfq", "hfq", ""], default="qfq", help="复权口径，默认前复权 qfq")
    p_run.add_argument("--refresh", action="store_true", help="强制重新从免费接口拉取最新数据")
    p_run.add_argument("--skip-dividends", action="store_true", help="跳过分红明细查询")
    p_run.add_argument("--data-dir", default="data", help="本地缓存目录")
    p_run.add_argument("--output-dir", default="outputs", help="报告与图表输出目录")
    p_run.add_argument("--fee-bps", type=float, default=5.0, help="单边交易成本 (bps，默认 5.0)")
    p_run.add_argument("--rf", type=float, default=0.02, help="无风险利率（默认 0.02）")
    p_run.add_argument("--dca-amount", type=float, default=1000.0, help="月定投每期金额（默认 1000）")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (MarketDataError, RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"执行失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
