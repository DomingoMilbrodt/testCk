"""免费开源 A 股 ETF 数据客户端（基于 GitHub 开源库 akfamily/akshare，零 API Key）。

多数据源自动容错策略：
1. 历史日线（前复权 qfq）：
   - 主源：AKShare 腾讯财经接口 `ak.stock_zh_a_hist_tx(..., adjust="qfq")`（含前复权 OHLC、成交量与成交额，稳定无 IP 限流）
   - 备源 1：AKShare 东方财富接口 `ak.fund_etf_hist_em(..., adjust="qfq")`
   - 备源 2：AKShare 新浪财经接口 `ak.fund_etf_hist_sina(...)`（不复权兜底并标记口径）
2. 标的搜索与全市场 ETF 目录：AKShare 新浪接口 `ak.fund_etf_category_sina(symbol="ETF基金")`
3. 历史分红记录：AKShare 天天基金接口 `ak.fund_open_fund_info_em(symbol=..., indicator="分红送配详情")`
"""

from __future__ import annotations

import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Literal

import akshare as ak
import pandas as pd

SHANGHAI_TZ = timezone(timedelta(hours=8))
ETF_CODE_RE = re.compile(r"^[0-9]{6}\.(SH|SZ)$")
DIVIDEND_CASH_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")

AdjustMode = Literal["qfq", "hfq", ""]
ProviderMode = Literal["auto", "tx", "em", "sina"]


class MarketDataError(RuntimeError):
    """免费行情数据源拉取失败错误。"""


def normalize_etf_code(code: str) -> str:
    """将各种常见代码格式规范化为 `510300.SH` / `159915.SZ`。"""
    raw = code.strip().upper()
    if ETF_CODE_RE.fullmatch(raw):
        return raw
    if re.fullmatch(r"(SH|SZ)[0-9]{6}", raw):
        return f"{raw[2:]}.{raw[:2]}"
    if re.fullmatch(r"[0-9]{6}", raw):
        # 上交所场内基金通常以 5 开头，深交所通常以 1 开头
        suffix = "SH" if raw.startswith(("5", "6")) else "SZ"
        return f"{raw}.{suffix}"
    raise ValueError(
        f"无效的场内 ETF 代码: {code!r}，支持如 510300.SH、sh510300 或 510300"
    )


def to_sina_tx_symbol(thscode: str) -> str:
    """`510300.SH` -> `sh510300`（腾讯/新浪接口代码格式）。"""
    norm = normalize_etf_code(thscode)
    ticker, market = norm.split(".")
    return f"{market.lower()}{ticker}"


def to_plain_ticker(thscode: str) -> str:
    """`510300.SH` -> `510300`（东财/天天基金 6 位纯代码格式）。"""
    return normalize_etf_code(thscode).split(".")[0]


def _fmt_ymd(value: str | date | datetime) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y%m%d")
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    return date.fromisoformat(value.strip()).strftime("%Y%m%d")


def _parse_date_obj(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value.strip())


def _standardize_ohlcv(
    df: pd.DataFrame,
    *,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """标准化任意数据源返回的日线 DataFrame。"""
    cols = ["open", "high", "low", "close", "volume", "turnover"]
    if df is None or df.empty:
        empty = pd.DataFrame(columns=cols)
        empty.index = pd.DatetimeIndex([], name="date")
        return empty

    out = df.copy()
    rename_map = {
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "turnover",
        "amount": "turnover",
    }
    # 腾讯接口同时存在 turnover（换手率）和 amount（成交额），优先把 amount 映射为成交额
    if "amount" in out.columns and "turnover" in out.columns:
        out = out.rename(columns={"turnover": "turnover_rate", "amount": "turnover"})
    else:
        out = out.rename(columns=rename_map)

    if "date" not in out.columns:
        raise MarketDataError(f"行情数据缺少 date 列，实际列: {list(out.columns)}")

    out["date"] = pd.to_datetime(out["date"])
    for col in cols:
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["date", "close"])
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    mask = (out["date"] >= pd.Timestamp(start_date)) & (
        out["date"] <= pd.Timestamp(end_date)
    )
    out = out.loc[mask, ["date", *cols]].set_index("date")
    return out


def _parse_per_ten_cash(text: Any) -> float | None:
    """从 '每10份派现金0.2000元' 提取数值 0.2。"""
    if text is None or pd.isna(text):
        return None
    s = str(text)
    # 优先匹配 '派现金X元' 或 '分红X元' 避免误抓前面的 '10'
    m = re.search(r"(?:派现金|派|分红)[^\d]*([0-9]+(?:\.[0-9]+)?)", s)
    if m:
        return float(m.group(1))
    nums = DIVIDEND_CASH_RE.findall(s)
    if nums:
        return float(nums[-1])
    return None


class FreeMarketClient:
    """基于开源 AKShare 的零 Key A 股 ETF 免费行情客户端。"""

    def __init__(
        self,
        *,
        provider: ProviderMode = "auto",
        adjust: AdjustMode = "qfq",
        min_interval_seconds: float = 0.2,
        ak_module: Any = None,
    ) -> None:
        self.provider = provider
        self.adjust = adjust
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._ak = ak_module or ak
        self._last_call_ts = 0.0

    def _throttle(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call_ts
        if self._last_call_ts > 0 and elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)
        self._last_call_ts = time.monotonic()

    def _fetch_tx(
        self, thscode: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        self._throttle()
        sym = to_sina_tx_symbol(thscode)
        raw = self._ak.stock_zh_a_hist_tx(
            symbol=sym,
            start_date=_fmt_ymd(start_date),
            end_date=_fmt_ymd(end_date),
            adjust=self.adjust,
        )
        return _standardize_ohlcv(raw, start_date=start_date, end_date=end_date)

    def _fetch_em(
        self, thscode: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        self._throttle()
        ticker = to_plain_ticker(thscode)
        raw = self._ak.fund_etf_hist_em(
            symbol=ticker,
            period="daily",
            start_date=_fmt_ymd(start_date),
            end_date=_fmt_ymd(end_date),
            adjust=self.adjust,
        )
        return _standardize_ohlcv(raw, start_date=start_date, end_date=end_date)

    def _fetch_sina(
        self, thscode: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        self._throttle()
        sym = to_sina_tx_symbol(thscode)
        raw = self._ak.fund_etf_hist_sina(symbol=sym)
        return _standardize_ohlcv(raw, start_date=start_date, end_date=end_date)

    def get_etf_history(
        self,
        thscode: str,
        start: str | date | datetime,
        end: str | date | datetime,
    ) -> tuple[pd.DataFrame, str]:
        """拉取单只 ETF 历史日线，返回 `(DataFrame, 实际命中源名称)`。"""
        code = normalize_etf_code(thscode)
        start_dt = _parse_date_obj(start)
        end_dt = _parse_date_obj(end)
        if end_dt < start_dt:
            raise ValueError("end 必须不早于 start")

        if self.provider == "tx":
            order = [("tx", self._fetch_tx)]
        elif self.provider == "em":
            order = [("em", self._fetch_em)]
        elif self.provider == "sina":
            order = [("sina", self._fetch_sina)]
        else:
            order = [
                ("tx", self._fetch_tx),
                ("em", self._fetch_em),
                ("sina", self._fetch_sina),
            ]

        errors: list[str] = []
        for source_name, fetcher in order:
            try:
                df = fetcher(code, start_dt, end_dt)
                if not df.empty:
                    return df, source_name
                errors.append(f"{source_name}: empty dataframe")
            except Exception as exc:  # noqa: BLE001 - 多源容错需捕获任意网络/限流异常
                errors.append(f"{source_name}: {type(exc).__name__}({exc})")

        raise MarketDataError(
            f"所有免费数据源均未能获取 {code} 历史行情: {'; '.join(errors)}"
        )

    def search_etfs(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """通过新浪免费 ETF 列表按代码或名称关键词检索全市场 ETF。"""
        q = query.strip().lower()
        if not q:
            raise ValueError("query 不能为空")
        self._throttle()
        df = self._ak.fund_etf_category_sina(symbol="ETF基金")
        if df is None or df.empty:
            return []

        mask = df["代码"].astype(str).str.lower().str.contains(q, regex=False) | df[
            "名称"
        ].astype(str).str.lower().str.contains(q, regex=False)
        matched = df.loc[mask].head(limit)

        results: list[dict[str, Any]] = []
        for _, row in matched.iterrows():
            raw_code = str(row.get("代码", ""))
            try:
                thscode = normalize_etf_code(raw_code)
            except ValueError:
                thscode = raw_code
            results.append(
                {
                    "thscode": thscode,
                    "name": str(row.get("名称", "")),
                    "last_price": pd.to_numeric(row.get("最新价"), errors="coerce"),
                    "pct_change": pd.to_numeric(row.get("涨跌幅"), errors="coerce"),
                    "turnover": pd.to_numeric(row.get("成交额"), errors="coerce"),
                }
            )
        return results

    def get_etf_dividends(self, thscode: str) -> dict[str, Any]:
        """通过天天基金免费接口获取 ETF 历史分红明细。"""
        code = normalize_etf_code(thscode)
        ticker = to_plain_ticker(code)
        self._throttle()
        try:
            df = self._ak.fund_open_fund_info_em(symbol=ticker, indicator="分红送配详情")
        except Exception as exc:  # noqa: BLE001
            return {
                "dividend_count": 0,
                "dividend_total": 0.0,
                "item": [],
                "error": f"{type(exc).__name__}: {exc}",
            }

        if df is None or df.empty:
            return {"dividend_count": 0, "dividend_total": 0.0, "item": []}

        items: list[dict[str, Any]] = []
        total_per_ten = 0.0
        for _, row in df.iterrows():
            ex_date = str(row.get("除息日", "")).strip()
            if not ex_date or ex_date in ("---", "nan", "None"):
                continue
            per_ten = _parse_per_ten_cash(row.get("每10份分红"))
            if per_ten is not None:
                total_per_ten += per_ten
            items.append(
                {
                    "year": str(row.get("年份", "")).strip(),
                    "ex_dividend_date": ex_date,
                    "registration_date": str(row.get("权益登记日", "")).strip(),
                    "payment_date": str(row.get("分红发放日", "")).strip(),
                    "per_ten_cash": per_ten,
                    "raw_text": str(row.get("每10份分红", "")).strip(),
                }
            )

        return {
            "dividend_count": len(items),
            "dividend_total_per_10": round(total_per_ten, 6),
            "item": items,
        }
