"""A股宽基 ETF、红利 ETF 与跨市场 QDII/黄金 ETF 标的池定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Category = Literal["broad", "dividend", "global"]

CATEGORY_LABELS: dict[Category, str] = {
    "broad": "宽基ETF",
    "dividend": "红利ETF",
    "global": "跨境/黄金ETF",
}


@dataclass(frozen=True)
class ETFInfo:
    """ETF 基础元数据定义。"""

    thscode: str
    name: str
    short_name: str
    category: Category
    benchmark: str
    style_note: str


# 代表性 A 股宽基 ETF（覆盖大盘、超大盘、中盘、小盘及成长科技）
BROAD_ETFS: tuple[ETFInfo, ...] = (
    ETFInfo(
        thscode="510300.SH",
        name="华泰柏瑞沪深300ETF",
        short_name="沪深300ETF",
        category="broad",
        benchmark="沪深300",
        style_note="A股核心大盘宽基",
    ),
    ETFInfo(
        thscode="510050.SH",
        name="华夏上证50ETF",
        short_name="上证50ETF",
        category="broad",
        benchmark="上证50",
        style_note="超大盘蓝筹",
    ),
    ETFInfo(
        thscode="510500.SH",
        name="南方中证500ETF",
        short_name="中证500ETF",
        category="broad",
        benchmark="中证500",
        style_note="中盘成长宽基",
    ),
    ETFInfo(
        thscode="512100.SH",
        name="南方中证1000ETF",
        short_name="中证1000ETF",
        category="broad",
        benchmark="中证1000",
        style_note="小盘宽基",
    ),
    ETFInfo(
        thscode="159915.SZ",
        name="易方达创业板ETF",
        short_name="创业板ETF",
        category="broad",
        benchmark="创业板指",
        style_note="成长科技宽基",
    ),
    ETFInfo(
        thscode="588000.SH",
        name="华夏科创50ETF",
        short_name="科创50ETF",
        category="broad",
        benchmark="科创50",
        style_note="硬科技宽基",
    ),
)

# 代表性 A 股红利 ETF（覆盖上证红利、中证红利、红利低波、深证红利、标普红利低波）
DIVIDEND_ETFS: tuple[ETFInfo, ...] = (
    ETFInfo(
        thscode="510880.SH",
        name="华泰柏瑞上证红利ETF",
        short_name="上证红利ETF",
        category="dividend",
        benchmark="上证红利",
        style_note="经典沪市红利代表",
    ),
    ETFInfo(
        thscode="512890.SH",
        name="华泰柏瑞红利低波ETF",
        short_name="红利低波ETF",
        category="dividend",
        benchmark="中证红利低波",
        style_note="红利+低波动双因子",
    ),
    ETFInfo(
        thscode="515080.SH",
        name="招商中证红利ETF",
        short_name="中证红利ETF",
        category="dividend",
        benchmark="中证红利",
        style_note="全市场高股息代表",
    ),
    ETFInfo(
        thscode="515180.SH",
        name="易方达中证红利ETF",
        short_name="红利ETF易方达",
        category="dividend",
        benchmark="中证红利",
        style_note="中证红利头部规模",
    ),
    ETFInfo(
        thscode="159905.SZ",
        name="工银瑞信深证红利ETF",
        short_name="深红利ETF",
        category="dividend",
        benchmark="深证红利",
        style_note="深市消费+红利特征",
    ),
    ETFInfo(
        thscode="515450.SH",
        name="南方标普中国A股大盘红利低波50ETF",
        short_name="红利低波50ETF",
        category="dividend",
        benchmark="标普A股大盘红利低波50",
        style_note="大盘红利低波精选",
    ),
)

# 代表性跨境美股 QDII 与黄金 ETF（用于跨市场低相关资产配置与风险平价）
GLOBAL_ETFS: tuple[ETFInfo, ...] = (
    ETFInfo(
        thscode="513100.SH",
        name="国泰纳斯达克100ETF",
        short_name="纳指ETF",
        category="global",
        benchmark="纳斯达克100",
        style_note="美股科技成长QDII",
    ),
    ETFInfo(
        thscode="159941.SZ",
        name="广发纳斯达克100ETF",
        short_name="广发纳指ETF",
        category="global",
        benchmark="纳斯达克100",
        style_note="美股科技成长QDII",
    ),
    ETFInfo(
        thscode="513500.SH",
        name="博时标普500ETF",
        short_name="标普500ETF",
        category="global",
        benchmark="标普500",
        style_note="美股核心大盘QDII",
    ),
    ETFInfo(
        thscode="518880.SH",
        name="华安黄金ETF",
        short_name="黄金ETF",
        category="global",
        benchmark="上海金Au99.99",
        style_note="避险大宗商品资产",
    ),
)

DEFAULT_ETFS: tuple[ETFInfo, ...] = BROAD_ETFS + DIVIDEND_ETFS
FULL_ETFS: tuple[ETFInfo, ...] = BROAD_ETFS + DIVIDEND_ETFS + GLOBAL_ETFS
ETF_BY_CODE: dict[str, ETFInfo] = {etf.thscode: etf for etf in FULL_ETFS}


def get_universe(
    category: Literal["all", "broad", "dividend", "global", "full"] = "all",
    codes: list[str] | None = None,
) -> list[ETFInfo]:
    """按类别或自定义代码列表返回 ETF 标的池。"""
    if codes:
        result: list[ETFInfo] = []
        seen: set[str] = set()
        for raw in codes:
            code = raw.strip().upper()
            if not code or code in seen:
                continue
            seen.add(code)
            if code in ETF_BY_CODE:
                result.append(ETF_BY_CODE[code])
            else:
                fallback_cat: Category = (
                    category if category in ("broad", "dividend", "global") else "broad"
                )
                result.append(
                    ETFInfo(
                        thscode=code,
                        name=code,
                        short_name=code,
                        category=fallback_cat,
                        benchmark="自定义",
                        style_note="自定义标的",
                    )
                )
        return result

    if category == "broad":
        return list(BROAD_ETFS)
    if category == "dividend":
        return list(DIVIDEND_ETFS)
    if category == "global":
        return list(GLOBAL_ETFS)
    if category == "full":
        return list(FULL_ETFS)
    return list(DEFAULT_ETFS)
