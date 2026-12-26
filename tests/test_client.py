"""免费开源 AKShare 多数据源客户端与本地缓存的单元测试。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from etf_analyzer.client import (
    FreeMarketClient,
    MarketDataError,
    normalize_etf_code,
    to_plain_ticker,
    to_sina_tx_symbol,
)
from etf_analyzer.data import DataRepository
from etf_analyzer.universe import ETFInfo


class _FakeAkShare:
    def __init__(self, *, fail_tx: bool = False, fail_em: bool = False) -> None:
        self.fail_tx = fail_tx
        self.fail_em = fail_em
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def stock_zh_a_hist_tx(self, **kwargs: Any) -> pd.DataFrame:
        self.calls.append(("tx", kwargs))
        if self.fail_tx:
            raise ConnectionError("tx down")
        return pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-03"],
                "open": [4.0, 4.05],
                "close": [4.05, 4.10],
                "high": [4.1, 4.15],
                "low": [3.95, 4.0],
                "volume": [1e6, 1.2e6],
                "turnover": [0.01, 0.012],
                "amount": [4.05e6, 4.92e6],
            }
        )

    def fund_etf_hist_em(self, **kwargs: Any) -> pd.DataFrame:
        self.calls.append(("em", kwargs))
        if self.fail_em:
            raise RuntimeError("em rate limited")
        return pd.DataFrame(
            {
                "日期": ["2025-01-02", "2025-01-03"],
                "开盘": [1.10, 1.11],
                "收盘": [1.11, 1.12],
                "最高": [1.12, 1.13],
                "最低": [1.09, 1.10],
                "成交量": [5e5, 6e5],
                "成交额": [5.5e5, 6.7e5],
            }
        )

    def fund_etf_hist_sina(self, **kwargs: Any) -> pd.DataFrame:
        self.calls.append(("sina", kwargs))
        return pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-03"],
                "open": [2.0, 2.02],
                "high": [2.05, 2.06],
                "low": [1.98, 2.0],
                "close": [2.02, 2.04],
                "volume": [2e6, 2.1e6],
                "amount": [4.04e6, 4.28e6],
            }
        )

    def fund_etf_category_sina(self, **kwargs: Any) -> pd.DataFrame:
        self.calls.append(("cat_sina", kwargs))
        return pd.DataFrame(
            {
                "代码": ["sh510300", "sh512890", "sz159915"],
                "名称": ["沪深300ETF华泰柏瑞", "红利低波ETF华泰柏瑞", "创业板ETF易方达"],
                "最新价": [3.978, 1.250, 2.206],
                "涨跌幅": [-0.5, 0.4, -0.8],
                "成交额": [3.74e9, 4.91e8, 9.14e9],
            }
        )

    def fund_open_fund_info_em(self, **kwargs: Any) -> pd.DataFrame:
        self.calls.append(("div_em", kwargs))
        return pd.DataFrame(
            {
                "年份": ["2025年", "2024年"],
                "权益登记日": ["2025-01-14", "2024-01-15"],
                "除息日": ["2025-01-15", "2024-01-16"],
                "每10份分红": ["每10份派现金0.5500元", "每10份派现金0.4500元"],
                "分红发放日": ["2025-01-21", "2024-01-22"],
            }
        )


def test_code_normalization() -> None:
    assert normalize_etf_code(" 510300.sh ") == "510300.SH"
    assert normalize_etf_code("sz159915") == "159915.SZ"
    assert normalize_etf_code("512890") == "512890.SH"
    assert normalize_etf_code("159905") == "159905.SZ"
    assert to_sina_tx_symbol("510300.SH") == "sh510300"
    assert to_plain_ticker("159915.SZ") == "159915"
    with pytest.raises(ValueError):
        normalize_etf_code("INVALID")


def test_multi_source_fallback() -> None:
    # 主源 TX 成功时，turnover 应取自腾讯的 amount（成交额），而不是换手率
    ak_ok = _FakeAkShare()
    client_ok = FreeMarketClient(min_interval_seconds=0.0, ak_module=ak_ok)
    df, src = client_ok.get_etf_history("510300.SH", "2025-01-01", "2025-01-10")
    assert src == "tx"
    assert len(df) == 2
    assert df["turnover"].iloc[0] == pytest.approx(4.05e6)

    # TX 和 EM 失败时自动回退到 Sina
    ak_fb = _FakeAkShare(fail_tx=True, fail_em=True)
    client_fb = FreeMarketClient(min_interval_seconds=0.0, ak_module=ak_fb)
    df2, src2 = client_fb.get_etf_history("510300.SH", "2025-01-01", "2025-01-10")
    assert src2 == "sina"
    assert len(df2) == 2
    assert [c[0] for c in ak_fb.calls] == ["tx", "em", "sina"]

    # 强制单源失败抛出 MarketDataError
    client_tx_only = FreeMarketClient(
        provider="tx", min_interval_seconds=0.0, ak_module=_FakeAkShare(fail_tx=True)
    )
    with pytest.raises(MarketDataError):
        client_tx_only.get_etf_history("510300.SH", "2025-01-01", "2025-01-10")


def test_search_and_dividends_parsing() -> None:
    client = FreeMarketClient(min_interval_seconds=0.0, ak_module=_FakeAkShare())
    hits = client.search_etfs("红利")
    assert len(hits) == 1
    assert hits[0]["thscode"] == "512890.SH"

    div = client.get_etf_dividends("512890.SH")
    assert div["dividend_count"] == 2
    assert div["dividend_total_per_10"] == pytest.approx(1.0)
    assert div["item"][0]["ex_dividend_date"] == "2025-01-15"
    assert div["item"][0]["per_ten_cash"] == pytest.approx(0.55)


def test_data_repository_fetch_and_reload(tmp_path: Path) -> None:
    etfs = [
        ETFInfo("510300.SH", "华泰柏瑞沪深300ETF", "沪深300ETF", "broad", "沪深300", "大盘"),
        ETFInfo("512890.SH", "华泰柏瑞红利低波ETF", "红利低波ETF", "dividend", "中证红利低波", "红利"),
    ]
    client = FreeMarketClient(min_interval_seconds=0.0, ak_module=_FakeAkShare())
    repo = DataRepository(tmp_path / "data")
    ds = repo.fetch_and_cache(
        client,
        etfs,
        start_date=date(2025, 1, 2),
        end_date=date(2025, 1, 3),
        include_dividends=True,
    )
    assert list(ds.close.columns) == ["510300.SH", "512890.SH"]
    assert ds.sources["510300.SH"] == "tx"
    assert ds.dividends["512890.SH"]["dividend_count"] == 2

    reloaded = repo.load_cached(etfs)
    assert reloaded.close.equals(ds.close)
    assert reloaded.dividends["512890.SH"]["dividend_count"] == 2
