"""可复现的 A/B/C 场内执行比较。仅使用没有分红、拆并份额的共同窗口。"""
import argparse
from pathlib import Path

import pandas as pd

from etf_analyzer.backtest import PLANS
from etf_analyzer.data import DataRepository
from etf_analyzer.execution import Costs, execute
from etf_analyzer.universe import get_universe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=float, default=100000)
    parser.add_argument("--monthly", type=float, default=3000)
    parser.add_argument("--minimum", type=float, default=5.)
    parser.add_argument("--band", type=float, default=.05)
    parser.add_argument("--premium-csv", type=Path)
    parser.add_argument("--premium-limit", type=float)
    parser.add_argument("--rolling", action="store_true", help="方案 B 每月起点持有 24 个自然月，窗口重叠")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    codes = sorted(set().union(*PLANS.values()))
    ds = DataRepository().load_cached(get_universe(codes=codes))
    p = ds.close.dropna()
    dates = p.index[61:]
    if len(dates) < 2:
        raise ValueError("缓存不足")
    for code in codes:
        b = ds.bars[code].loc[dates]
        info = ds.dividends.get(code)
        if not info or info.get("error") or any(pd.Timestamp(e["ex_dividend_date"]) >= dates[0] for e in info["item"]):
            raise ValueError(f"{code} 需先处理现金分红或补齐分红信息")
        avg = b.turnover / b.volume
        if not avg.between(b.low-.001,b.high+.001).all():
            raise ValueError(f"{code} 复权价格不能用于整手交易，需核对实际成交口径")
    prem = None
    if args.premium_csv:
        prem = pd.read_csv(args.premium_csv, index_col="date", parse_dates=True)
        if args.premium_limit is None:
            parser.error("请设置 --premium-limit（小数）")
    records = []
    logs = []
    for label, weights in PLANS.items():
        for window, frame in [("full",p), ("early",p.loc[:"2024-12-31"]),
                              ("late",p.iloc[max(0,p.index.searchsorted("2025-01-01")-61):])]:
            if len(frame) < 63:
                continue
            for mode in ["full","hybrid","12m"] + (["inverse"] if label.startswith("B") else []):
                for stress in [False,True] if window=="full" else [False]:
                    costs = Costs(minimum=args.minimum, slippage=.002 if stress else .0002)
                    stats, trades = execute(frame, weights, mode=mode, costs=costs, initial=args.initial,
                                            monthly=args.monthly, band=args.band, premium=prem,
                                            premium_limit=args.premium_limit)
                    records.append(dict(plan=label[0], mode=mode, window=window,
                                        slippage=costs.slippage, band=args.band, minimum=args.minimum,
                                        premium_limit=args.premium_limit, **stats))
                    if not stress and window=="full":
                        logs.append(trades.assign(plan=label[0], mode=mode))
    out = pd.DataFrame(records)
    args.out.mkdir(parents=True, exist_ok=True)
    b_codes = next(list(w) for k,w in PLANS.items() if k.startswith("B"))
    daily = p[b_codes].pct_change(fill_method=None)
    inverse = 1 / daily.rolling(60).std().clip(lower=1e-8)
    # 这是收盘后的参考权重。实际调仓只在下一季度首个交易日使用前日值。
    inverse.div(inverse.sum(axis=1),axis=0).dropna().to_csv(
        args.out/"inverse_weights.csv", index_label="signal_date", float_format="%.8f")
    out.to_csv(args.out/"practical.csv",index=False,float_format="%.8f")
    pd.concat(logs).to_csv(args.out/"orders.csv",index=False,float_format="%.6f")
    print(out.round(4).to_string(index=False))
    if args.rolling:
        rows = []
        weights = next(w for label,w in PLANS.items() if label.startswith("B"))
        starts = dates[~dates.to_period("M").duplicated()]
        for start in starts:
            stop = start.to_period("M") + 24
            if stop > dates[-1].to_period("M"):
                break
            frame = p.iloc[p.index.get_loc(start)-61:p.index.searchsorted(stop.start_time)]
            for mode in ["full","hybrid","12m","inverse"]:
                stats, _ = execute(frame, weights, mode=mode, costs=Costs(minimum=args.minimum),
                                   initial=args.initial, monthly=args.monthly, band=args.band,
                                   premium=prem, premium_limit=args.premium_limit)
                rows.append(dict(mode=mode, **stats))
        if not rows:
            raise ValueError("不足以构造完整 24 个月窗口")
        rolling = pd.DataFrame(rows)
        rolling.to_csv(args.out/"rolling_B.csv",index=False,float_format="%.8f")
        print("窗口重叠，不能视为独立样本")
        print(rolling.groupby("mode")[["xirr","mdd"]].median())


if __name__ == "__main__":
    main()
