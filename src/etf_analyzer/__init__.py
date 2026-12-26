"""A股宽基 ETF、红利 ETF 与跨市场 QDII/黄金 ETF 分析与回测工具包。"""

from etf_analyzer.universe import (
    BROAD_ETFS,
    DEFAULT_ETFS,
    DIVIDEND_ETFS,
    FULL_ETFS,
    GLOBAL_ETFS,
    ETFInfo,
)

__all__ = [
    "BROAD_ETFS",
    "DIVIDEND_ETFS",
    "GLOBAL_ETFS",
    "DEFAULT_ETFS",
    "FULL_ETFS",
    "ETFInfo",
]
__version__ = "0.4.0"
