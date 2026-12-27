"""免费零 Key 腾讯行情高速客户端：全 A 股代码发现 + 800 日原始 OHLCV/换手/成交额/除权除息 + 严格乘法复权。"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import requests

QT_BATCH_URL = "https://qt.gtimg.cn/q="
NEWFQKLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"

DIV_CASH_RE = re.compile(r"10派([0-9]+(?:\.[0-9]+)?)")
BONUS_SONG_RE = re.compile(r"送([0-9]+(?:\.[0-9]+)?)")
BONUS_ZHUAN_RE = re.compile(r"转(?:增)?([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class StockMeta:
    """股票基础元数据（来自腾讯实时快照 qt 字段）。"""

    symbol: str          # 如 sh600519 / sz002101
    code: str            # 如 600519
    name: str
    board: str           # main / chinext / star
    limit_ratio: float   # 0.10 or 0.20
    is_st: bool
    float_cap_yi: float | None = None
    total_cap_yi: float | None = None
    pe_ttm: float | None = None
    pb: float | None = None


def classify_board(symbol: str) -> tuple[str, float]:
    """根据代码前缀区分主板 (10%)、创业板 (20%)、科创板 (20%)。"""
    s = symbol.lower()
    if s.startswith("sz30"):
        return "chinext", 0.20
    if s.startswith(("sh688", "sh689")):
        return "star", 0.20
    return "main", 0.10


def _to_float(val: Any) -> float | None:
    try:
        if val is None or val == "":
            return None
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse_corporate_action(ca_obj: Any) -> tuple[float, float]:
    """解析腾讯 K 线第 7 列除权除息字典，返回 `(每股派现元, 每股送转股数)`。"""
    if not isinstance(ca_obj, dict) or not ca_obj:
        return 0.0, 0.0

    cash_per_share = 0.0
    bonus_per_share = 0.0

    fh_sh = _to_float(ca_obj.get("fh_sh"))
    content = str(ca_obj.get("FHcontent") or "")
    if fh_sh is not None and fh_sh > 0:
        cash_per_share = fh_sh / 10.0
    else:
        m_cash = DIV_CASH_RE.search(content)
        if m_cash:
            cash_per_share = float(m_cash.group(1)) / 10.0

    # 送股 / 转增股（可能同时存在，例如 10送2转3）
    for key in ("sg_sh", "zz_sh"):
        val = _to_float(ca_obj.get(key))
        if val is not None and val > 0:
            bonus_per_share += val / 10.0
    if bonus_per_share == 0.0 and content:
        m_song = BONUS_SONG_RE.search(content)
        if m_song:
            bonus_per_share += float(m_song.group(1)) / 10.0
        m_zhuan = BONUS_ZHUAN_RE.search(content)
        if m_zhuan:
            bonus_per_share += float(m_zhuan.group(1)) / 10.0

    return cash_per_share, bonus_per_share


def build_candidate_a_share_symbols() -> list[str]:
    """构造沪深 A 股（主板 + 创业板 + 科创板）全量候选代码空间用于极速批量探测。"""
    syms: list[str] = []
    # 沪市主板
    syms.extend(f"sh{c:06d}" for c in range(600000, 602000))
    syms.extend(f"sh{c:06d}" for c in range(603000, 604000))
    syms.extend(f"sh{c:06d}" for c in range(605000, 605600))
    # 科创板
    syms.extend(f"sh{c:06d}" for c in range(688001, 689015))
    # 深市主板（原主板 + 原中小板）
    syms.extend(f"sz{c:06d}" for c in range(1, 1400))
    syms.extend(f"sz{c:06d}" for c in range(2001, 3100))
    # 创业板
    syms.extend(f"sz{c:06d}" for c in range(300001, 301700))
    syms.extend(f"sz{c:06d}" for c in range(302100, 302300))
    return syms


def parse_kline_rows_to_dataframe(rows: list[list[Any]]) -> pd.DataFrame:
    """将腾讯 raw K 线数组转为标准化 DataFrame，并计算精确除权昨收与乘法复权价。"""
    cols = [
        "date",
        "open",
        "close",
        "high",
        "low",
        "volume",
        "turnover_pct",
        "amount_wan",
        "cash_div",
        "bonus_share",
        "adj_pre_close",
        "adj_factor",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for row in rows:
        if len(row) < 6:
            continue
        dt_str = str(row[0])
        o = _to_float(row[1])
        c = _to_float(row[2])
        h = _to_float(row[3])
        lo = _to_float(row[4])
        vol = _to_float(row[5]) or 0.0
        if o is None or c is None or h is None or lo is None or c <= 0:
            continue
        ca = row[6] if len(row) > 6 else {}
        cash_div, bonus_share = parse_corporate_action(ca)
        turnover_pct = _to_float(row[7]) if len(row) > 7 else None
        amount_wan = _to_float(row[8]) if len(row) > 8 else None
        records.append(
            {
                "date": dt_str,
                "open": o,
                "close": c,
                "high": h,
                "low": lo,
                "volume": vol,
                "turnover_pct": turnover_pct,
                "amount_wan": amount_wan,
                "cash_div": cash_div,
                "bonus_share": bonus_share,
            }
        )

    if not records:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(records).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    # 计算精确除权除息昨收 adj_pre_close 及严格乘法后复权因子 adj_factor（保证翻倍/3倍/5倍计算绝不被拆股或分红扭曲）
    n = len(df)
    closes = df["close"].to_numpy(dtype=float)
    cash_divs = df["cash_div"].to_numpy(dtype=float)
    bonuses = df["bonus_share"].to_numpy(dtype=float)

    adj_pre = np.full(n, np.nan, dtype=float)
    adj_factor = np.ones(n, dtype=float)

    for i in range(1, n):
        denom = 1.0 + bonuses[i]
        ex_prev = (closes[i - 1] - cash_divs[i]) / denom
        if ex_prev <= 0:
            ex_prev = closes[i - 1]
        adj_pre[i] = ex_prev
        # 复权系数：当发生分红或送转股时，将复权因子按 closes[i-1] / ex_prev 累乘
        if cash_divs[i] > 0 or bonuses[i] > 0:
            adj_factor[i] = adj_factor[i - 1] * (closes[i - 1] / ex_prev)
        else:
            adj_factor[i] = adj_factor[i - 1]

    df["adj_pre_close"] = adj_pre
    df["adj_factor"] = adj_factor
    df["adj_open"] = df["open"] * df["adj_factor"]
    df["adj_high"] = df["high"] * df["adj_factor"]
    df["adj_low"] = df["low"] * df["adj_factor"]
    df["adj_close"] = df["close"] * df["adj_factor"]
    return df


class TencentMarketScanner:
    """高并发免费腾讯行情扫描客户端（无需 API Key）。"""

    def __init__(self, *, max_workers: int = 24, timeout: float = 10.0) -> None:
        self.max_workers = max_workers
        self.timeout = timeout
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=max_workers * 2,
            pool_maxsize=max_workers * 2,
            max_retries=2,
        )
        self._session.mount("https://", adapter)
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            }
        )

    def _probe_batch(self, batch: list[str]) -> list[StockMeta]:
        url = QT_BATCH_URL + ",".join(batch)
        found: list[StockMeta] = []
        for attempt in range(3):
            try:
                resp = self._session.get(url, timeout=self.timeout)
                resp.encoding = "gbk"
                text = resp.text
                break
            except requests.RequestException:
                if attempt == 2:
                    return []
                time.sleep(0.3 * (attempt + 1))
        else:
            return []

        for line in text.splitlines():
            if "~" not in line or '=""' in line:
                continue
            eq = line.find("=")
            if eq <= 2:
                continue
            var_part = line[:eq]
            sym = var_part.split("_")[-1].strip().lower()
            parts = line[eq + 2 :].rstrip('";').split("~")
            if len(parts) < 47:
                continue
            name = parts[1].strip()
            code = parts[2].strip()
            price = _to_float(parts[3])
            if not name or not code or price is None or price <= 0:
                continue
            board, limit_ratio = classify_board(sym)
            upper_name = name.upper()
            is_st = ("ST" in upper_name) or ("退" in name)
            found.append(
                StockMeta(
                    symbol=sym,
                    code=code,
                    name=name,
                    board=board,
                    limit_ratio=limit_ratio,
                    is_st=is_st,
                    float_cap_yi=_to_float(parts[44]),
                    total_cap_yi=_to_float(parts[45]),
                    pe_ttm=_to_float(parts[39]),
                    pb=_to_float(parts[46]),
                )
            )
        return found

    def discover_a_shares(self, *, exclude_st: bool = True) -> list[StockMeta]:
        """并发探测全部活跃沪深 A 股列表（约 3~5 秒完成）。"""
        candidates = build_candidate_a_share_symbols()
        batch_size = 80
        batches = [
            candidates[i : i + batch_size]
            for i in range(0, len(candidates), batch_size)
        ]
        all_stocks: list[StockMeta] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(self._probe_batch, b) for b in batches]
            for fut in as_completed(futures):
                all_stocks.extend(fut.result())

        # 去重排序
        unique = {s.symbol: s for s in all_stocks}
        result = sorted(unique.values(), key=lambda s: s.symbol)
        if exclude_st:
            result = [s for s in result if not s.is_st]
        return result

    def fetch_raw_kline(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        *,
        limit: int = 900,
    ) -> pd.DataFrame:
        """单次请求获取标的完整原始日线 + 换手/成交额 + 除权除息 + 乘法复权价。"""
        # 腾讯 newfqkline 单次上限约 800~1000 条；若超过 2.8 年分两段请求以保 100% 不截断
        total_days = (end_date - start_date).days
        if total_days > 950:
            mid = start_date + (end_date - start_date) // 2
            chunks = [(start_date, mid), (mid, end_date)]
        else:
            chunks = [(start_date, end_date)]

        all_rows: list[list[Any]] = []
        for s_d, e_d in chunks:
            params = {
                "_var": "kline_day",
                "param": f"{symbol},day,{s_d.isoformat()},{e_d.isoformat()},{limit},",
            }
            for attempt in range(3):
                try:
                    resp = self._session.get(
                        NEWFQKLINE_URL, params=params, timeout=self.timeout
                    )
                    txt = resp.text
                    idx = txt.find("={")
                    if idx < 0:
                        raise ValueError("empty payload")
                    payload = json.loads(txt[idx + 1 :])
                    data_node = (payload.get("data") or {}).get(symbol)
                    if not isinstance(data_node, dict):
                        break
                    rows = data_node.get("day") or []
                    all_rows.extend(rows)
                    break
                except (requests.RequestException, ValueError, KeyError):
                    if attempt == 2:
                        break
                    time.sleep(0.25 * (attempt + 1))

        return parse_kline_rows_to_dataframe(all_rows)
