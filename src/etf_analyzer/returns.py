"""把腾讯加法前复权收盘价转成除息日再投资的总收益指数。"""

import pandas as pd

from etf_analyzer.data import MarketDataset


def total_return_index(close: pd.Series, events: list[dict]) -> pd.Series:
    """已按份额变动对齐的价格，现金分红也须以同一份额为单位。"""
    if close.empty or not close.index.is_monotonic_increasing or not close.index.is_unique:
        raise ValueError("行情须非空，日期严格递增")
    div = pd.Series(0., index=close.index)
    for event in events:
        ex = pd.Timestamp(event["ex_dividend_date"])
        if ex <= close.index[0] or ex > close.index[-1]:
            continue
        amount = event["per_ten_cash"]
        if ex not in div.index or pd.isna(amount) or amount < 0 or div.at[ex]:
            raise ValueError(f"请核对除息日、重复记录和派息金额 {ex}")
        div.at[ex] = amount / 10
    # 先撤销数据商对历史价格扣减的未来派息，再按除息日逐日链接。
    price = close + (div.sum() - div.cumsum())
    if price.isna().any() or (price <= 0).any():
        raise ValueError("还原价格缺失或非正")
    return ((price + div) / price.shift()).fillna(1.).cumprod()


def prepare_returns(dataset: MarketDataset, start=None, end=None) -> MarketDataset:
    """在完整缓存上还原后再截取窗口。保留原行情字段，close 面板仅供收益研究。"""
    from dataclasses import replace

    if dataset.adjust != "qfq":
        raise ValueError("总收益估算要求腾讯 qfq 数据和分红明细")
    columns = {}
    for etf in dataset.etfs:
        code = etf.thscode
        info = dataset.dividends.get(code)
        if dataset.sources.get(code) != "tx" or not info or info.get("error"):
            raise ValueError(f"{code} 缺腾讯前复权行情或分红查询失败，请核实数据源并刷新")
        b = dataset.bars[code]
        events = info["item"]
        if len(events) != info.get("dividend_count"):
            raise ValueError(f"{code} 分红条数不符")
        # 拆并份额前后现金单位可能变化。若派息早于明显的份额变化，拒绝猜测换算系数。
        ratio = (b.turnover / b.volume) / b.close
        jumps = ratio.pct_change(fill_method=None).abs() > .12
        if jumps.any() and any(b.index[0] < pd.Timestamp(e["ex_dividend_date"]) < b.index[jumps][-1]
                               for e in events):
            raise ValueError(f"{code} 分红后疑似份额变化，须另核派息单位")
        # 对照未复权成交均价，拦截行情基准日晚于请求末日等情况导致的未还原派息。
        avg = b.turnover / b.volume
        if pd.notna(avg.iloc[-1]) and not b.low.iloc[-1]-.001 <= avg.iloc[-1] <= b.high.iloc[-1]+.001:
            raise ValueError(f"{code} 末日成交均价与复权基准不符，请获取完整最新缓存后再切片")
        columns[code] = total_return_index(b.close, events)
    panel = pd.DataFrame(columns).sort_index().loc[start:end]
    if len(panel.dropna()) < 2:
        raise ValueError("区间内共同交易日不足两天")
    panel = panel.apply(lambda x: x / x.dropna().iloc[0])
    return replace(dataset, close=panel, open=dataset.open.loc[start:end],
                   volume=dataset.volume.loc[start:end], turnover=dataset.turnover.loc[start:end],
                   bars={k: v.loc[start:end] for k, v in dataset.bars.items()},
                   start_date=str(panel.index[0].date()), end_date=str(panel.index[-1].date()),
                   adjust="estimated_tr")


def fetch_index(client, code, start, end):
    """在线专题复用同一总收益处理，不覆盖本地快照。"""
    from etf_analyzer.data import build_dataset
    from etf_analyzer.universe import get_universe

    bars, provider = client.get_etf_history(code, start, end)
    ds = build_dataset(get_universe(codes=[code]), {code: bars},
                       dividends={code: client.get_etf_dividends(code)},
                       sources={code: provider}, adjust=client.adjust)
    return prepare_returns(ds).close.rename(columns={code:"close"}), provider
