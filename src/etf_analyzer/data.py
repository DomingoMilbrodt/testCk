"""ETF 历史行情与分红数据的拉取、本地缓存与面板构建。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from etf_analyzer.client import SHANGHAI_TZ, FreeMarketClient, MarketDataError
from etf_analyzer.universe import ETFInfo


@dataclass
class MarketDataset:
    """对齐后的 ETF 历史行情与分红元数据数据集。"""

    etfs: list[ETFInfo]
    bars: dict[str, pd.DataFrame]
    close: pd.DataFrame
    open: pd.DataFrame
    volume: pd.DataFrame
    turnover: pd.DataFrame
    dividends: dict[str, dict[str, Any]]
    start_date: str
    end_date: str
    fetched_at: str
    sources: dict[str, str] = field(default_factory=dict)
    adjust: str = "qfq"


def default_date_window(years: int = 5, *, today: date | None = None) -> tuple[date, date]:
    """生成近 N 年的历史查询起止日期。"""
    if not 1 <= years <= 15:
        raise ValueError("years 需在 1 到 15 之间")
    end_dt = today or datetime.now(tz=SHANGHAI_TZ).date()
    try:
        start_dt = end_dt.replace(year=end_dt.year - years)
    except ValueError:
        start_dt = end_dt.replace(year=end_dt.year - years, day=28) + timedelta(days=1)
    return start_dt, end_dt


def _safe_filename(thscode: str) -> str:
    return thscode.replace(".", "_")


class DataRepository:
    """管理本地 CSV/JSON 行情缓存，离线复现与反复回测无需重复联网。"""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.prices_dir = self.data_dir / "prices"
        self.meta_dir = self.data_dir / "meta"

    def _price_path(self, thscode: str) -> Path:
        return self.prices_dir / f"{_safe_filename(thscode)}.csv"

    def _dividends_path(self) -> Path:
        return self.meta_dir / "dividends.json"

    def _manifest_path(self) -> Path:
        return self.meta_dir / "manifest.json"

    def has_cached_prices(self, etfs: Sequence[ETFInfo]) -> bool:
        return all(self._price_path(etf.thscode).exists() for etf in etfs)

    def fetch_and_cache(
        self,
        client: FreeMarketClient,
        etfs: Sequence[ETFInfo],
        *,
        start_date: date,
        end_date: date,
        include_dividends: bool = True,
    ) -> MarketDataset:
        """从免费开源 AKShare 多数据源拉取 ETF 历史日线与分红记录并落盘缓存。"""
        self.prices_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        bars: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        dividends: dict[str, dict[str, Any]] = {}

        for etf in etfs:
            try:
                df, src = client.get_etf_history(etf.thscode, start_date, end_date)
                bars[etf.thscode] = df
                sources[etf.thscode] = src

            except MarketDataError as exc:
                raise MarketDataError(f"{etf.thscode} 刷新失败，保留旧缓存") from exc

            if include_dividends:
                dividends[etf.thscode] = client.get_etf_dividends(etf.thscode)

        if any(item.get("error") for item in dividends.values()):
            raise MarketDataError("分红数据查询失败，保留旧缓存")
        if client.adjust and "sina" in sources.values():
            raise MarketDataError("新浪兜底仅提供不复权行情，不能混入复权缓存")
        for code, frame in bars.items():
            frame.to_csv(self._price_path(code))
        if not include_dividends:
            self._dividends_path().write_text("{}", encoding="utf-8")
        if include_dividends:
            self._dividends_path().write_text(
                json.dumps(dividends, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        fetched_at = datetime.now(tz=SHANGHAI_TZ).isoformat(timespec="seconds")
        manifest = {
            "source": "AKShare 免费开源行情接口 (github.com/akfamily/akshare: 腾讯前复权日线 / 天天基金分红)",
            "adjust": client.adjust or "none",
            "interval": "1d",
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "fetched_at": fetched_at,
            "sources": sources,
            "etfs": [etf.thscode for etf in etfs],
        }
        self._manifest_path().write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return build_dataset(
            list(etfs),
            bars,
            dividends=dividends,
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
            fetched_at=fetched_at,
            sources=sources,
            adjust=client.adjust or "none",
        )

    def load_cached(self, etfs: Sequence[ETFInfo]) -> MarketDataset:
        """从本地缓存读取历史行情与分红数据。"""
        bars: dict[str, pd.DataFrame] = {}
        for etf in etfs:
            path = self._price_path(etf.thscode)
            if not path.exists():
                raise FileNotFoundError(
                    f"未找到缓存文件 {path}，请先运行 `etf-lab fetch` 拉取行情数据。"
                )
            df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
            bars[etf.thscode] = df

        dividends: dict[str, dict[str, Any]] = {}
        if self._dividends_path().exists():
            dividends = json.loads(self._dividends_path().read_text(encoding="utf-8"))

        manifest: dict[str, Any] = {}
        if self._manifest_path().exists():
            manifest = json.loads(self._manifest_path().read_text(encoding="utf-8"))

        if not {e.thscode for e in etfs}.issubset(manifest.get("etfs", [])):
            raise ValueError("缓存清单未覆盖所选标的，请用 --refresh 重新获取")
        return build_dataset(
            list(etfs),
            bars,
            dividends=dividends,
            start_date=manifest.get("start_date", ""),
            end_date=manifest.get("end_date", ""),
            fetched_at=manifest.get("fetched_at", ""),
            sources=manifest.get("sources", {}),
            adjust=manifest.get("adjust", "qfq"),
        )


def build_dataset(
    etfs: list[ETFInfo],
    bars: dict[str, pd.DataFrame],
    *,
    dividends: dict[str, dict[str, Any]] | None = None,
    start_date: str = "",
    end_date: str = "",
    fetched_at: str = "",
    sources: dict[str, str] | None = None,
    adjust: str = "qfq",
) -> MarketDataset:
    """将各 ETF 的日线表拼装为按交易日对齐的宽表（保留缺失值，不自动补零）。"""
    valid_codes = [
        etf.thscode
        for etf in etfs
        if etf.thscode in bars and not bars[etf.thscode].empty
    ]
    if not valid_codes:
        empty = pd.DataFrame()
        return MarketDataset(
            etfs=etfs,
            bars=bars,
            close=empty,
            open=empty,
            volume=empty,
            turnover=empty,
            dividends=dividends or {},
            start_date=start_date,
            end_date=end_date,
            fetched_at=fetched_at,
            sources=sources or {},
            adjust=adjust,
        )

    close_df = pd.concat(
        {code: bars[code]["close"] for code in valid_codes}, axis=1
    ).sort_index()
    open_df = pd.concat(
        {code: bars[code]["open"] for code in valid_codes}, axis=1
    ).sort_index()
    volume_df = pd.concat(
        {code: bars[code]["volume"] for code in valid_codes}, axis=1
    ).sort_index()
    turnover_df = pd.concat(
        {code: bars[code]["turnover"] for code in valid_codes}, axis=1
    ).sort_index()

    actual_start = start_date or close_df.index.min().strftime("%Y-%m-%d")
    actual_end = end_date or close_df.index.max().strftime("%Y-%m-%d")

    return MarketDataset(
        etfs=etfs,
        bars=bars,
        close=close_df,
        open=open_df,
        volume=volume_df,
        turnover=turnover_df,
        dividends=dividends or {},
        start_date=actual_start,
        end_date=actual_end,
        fetched_at=fetched_at,
        sources=sources or {},
        adjust=adjust,
    )
