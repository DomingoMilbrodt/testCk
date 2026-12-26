# A股宽基、红利与跨市场 ETF 分析与回测实验室 (`a-share-etf-lab`)

基于 GitHub 免费开源财经数据接口库 **[akfamily/akshare](https://github.com/akfamily/akshare)**（零 API Key、开箱即用）构建的 A 股宽基 ETF、红利 ETF 与跨市场 QDII/黄金 ETF 历史行情获取、估值分析、策略回测与可视化报告项目。

## 项目特性

- **完全免费、零 API Key 的多源容错客户端** ([`client.py`](src/etf_analyzer/client.py))
  - 基于开源 `akshare` 封装自动降级链路：主源腾讯财经前复权日线 (`stock_zh_a_hist_tx`, `adjust="qfq"`) → 备源东方财富 (`fund_etf_hist_em`) → 备源新浪财经 (`fund_etf_hist_sina`)。
  - 同时集成新浪全市场 1,700+ ETF 目录检索 (`fund_etf_category_sina`) 与天天基金历史分红明细 (`fund_open_fund_info_em`)。
- **完整标的池与已缓存历史数据** ([`universe.py`](src/etf_analyzer/universe.py) & `data/`)
  - **宽基 ETF (6 只)**：沪深300 (`510300.SH`)、上证50 (`510050.SH`)、中证500 (`510500.SH`)、中证1000 (`512100.SH`)、创业板 (`159915.SZ`)、科创50 (`588000.SH`)。
  - **红利 ETF (6 只)**：上证红利 (`510880.SH`)、红利低波 (`512890.SH`)、中证红利 (`515080.SH`)、红利ETF易方达 (`515180.SH`)、深红利 (`159905.SZ`)、红利低波50 (`515450.SH`)。
  - **跨境/黄金 ETF (4 只)**：国泰纳指 (`513100.SH`)、广发纳指 (`159941.SZ`)、博时标普500 (`513500.SH`)、华安黄金 (`518880.SH`)。
  - 仓库已内置最新缓存的日线 CSV、历史分红 JSON 与 20 年指数 PE/PB 估值数据（`data/`），以及完整回测报告与高清图表（`outputs/`）。
- **零未来函数回测引擎** ([`backtest.py`](src/etf_analyzer/backtest.py))
  - 买入持有 (`backtest_buy_and_hold`)
  - 固定比例再平衡组合 (`backtest_rebalanced_portfolio`)
  - 倒波动率风险平价 (`backtest_risk_parity`)
  - 折中分批建仓 + 回调/时间兜底 + 季度再平衡 (`backtest_hybrid_plan`)
  - 定期定额定投 & 精确现金流年化 XIRR (`backtest_dca`)
  - 动量轮动 (`backtest_momentum_rotation`) & 双均线趋势择时 (`backtest_ma_trend`)
- **专题量化研究脚本** (`research/`)
  - [`strategy_research.py`](research/strategy_research.py)：A 股宽基/红利多策略诊断与参数稳健性检验
  - [`us_qdii_comparison.py`](research/us_qdii_comparison.py)：纳指/标普500 QDII 与跨市场（美股+红利低波+黄金）5 年/8 年回测
  - [`dca_vs_wait_dip.py`](research/dca_vs_wait_dip.py)：10 年滚动 3 年期实测：立刻满仓 vs 12 月定投 vs 等回调抄底 vs 年线智能定投
  - [`hybrid_plan_backtest.py`](research/hybrid_plan_backtest.py)：折中建仓方案（存量 10 万 + 月定投 3,000）全周期与 53 滚动起点实测
  - [`pe_pb_valuation_backtest.py`](research/pe_pb_valuation_backtest.py)：20 年历史 PE/PB 分位建仓与“等低估 vs 中枢位立刻买”实证对比
  - [`quarter_timing_backtest.py`](research/quarter_timing_backtest.py)：每季度不同买入/再平衡时点与 1~12 月季节性规律回测

## 快速开始

### 1. 安装依赖（无需任何 API Key）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. 运行分析与回测

```bash
# 搜索全市场 ETF 代码与最新成交额
etf-lab search 红利低波

# 拉取全部 16 只标的（宽基+红利+纳指/标普/黄金）近 5 年行情并缓存
etf-lab fetch --category full --years 5

# 执行完整分析、回测并刷新 outputs/report.md 与图表（默认优先使用本地 data/ 缓存；加 --refresh 强制更新）
etf-lab run --category full --years 5

# 仅跑 A 股宽基 + 红利 12 只标的
etf-lab run --category all --years 5
```

### 3. 运行专题研究与单元测试

```bash
pytest
python research/hybrid_plan_backtest.py
python research/pe_pb_valuation_backtest.py
python research/quarter_timing_backtest.py
```

## 目录结构

```text
├── pyproject.toml
├── src/etf_analyzer/    # 核心包：标的池、AKShare客户端、缓存、统计分析、回测引擎、图表报告、CLI
├── tests/               # 单元测试与零未来函数验证
├── research/            # 6 份专题实证研究脚本（跨市场/定投/抄底/折中方案/PE-PB估值/季度时点）
├── data/                # 已拉取的 16 只 ETF 前复权日线 CSV、分红记录及 20 年 PE/PB 历史估值数据
└── outputs/             # 最新回测报告 (report.md)、指标 CSV 与 5 张高清中文可视化图表
```

> **风险提示**：本项目仅供量化研究与历史数据回测参考，不构成任何投资建议。
