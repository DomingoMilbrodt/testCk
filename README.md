# A股宽基 ETF 与红利 ETF 分析与回测实验室 (`a-share-etf-lab`)

基于 GitHub 热门免费开源财经数据接口库 **[akfamily/akshare](https://github.com/akfamily/akshare)**（零 API Key、开箱即用）构建的 A 股宽基 ETF 与红利 ETF 历史行情获取、统计分析、策略回测与可视化报告项目。

## 项目特性

- **完全免费、零 API Key 的多源容错客户端** ([`client.py`](src/etf_analyzer/client.py))
  - 基于开源 `akshare` 封装自动降级链路：主源腾讯财经前复权日线 (`stock_zh_a_hist_tx`, `adjust="qfq"`) → 备源东方财富 (`fund_etf_hist_em`) → 备源新浪财经 (`fund_etf_hist_sina`)。
  - 同时集成新浪全市场 1,700+ ETF 目录检索 (`fund_etf_category_sina`) 与天天基金历史分红明细 (`fund_open_fund_info_em`)。
- **本地行情缓存** ([`data.py`](src/etf_analyzer/data.py))
  - 自动将历史日线 CSV 与分红 JSON 缓存到 `data/`，反复回测与调参无需重复联网。
- **宽基 vs 红利多维分析** ([`analysis.py`](src/etf_analyzer/analysis.py))
  - 覆盖 6 只代表性宽基 ETF（沪深300、上证50、中证500、中证1000、创业板、科创50）与 6 只代表性红利 ETF（上证红利、红利低波、中证红利、红利ETF易方达、深红利、红利低波50）。
  - 计算累计收益、CAGR、年化波动率、夏普比率、索提诺比率、最大回撤及修复时间、卡玛比率、分自然年度收益、跨类别相关性矩阵及历史分红统计。
- **零未来函数回测引擎** ([`backtest.py`](src/etf_analyzer/backtest.py))
  - 买入持有 (Buy & Hold)
  - 宽基/红利等权与 50/50 杠铃季度再平衡组合
  - 每月定投 (DCA) 与精确现金流年化收益率 (XIRR)
  - 宽基-红利月度动量轮动（含可选 MA60 趋势风控滤波）
  - MA20/MA60 双均线趋势择时对比
- **一键输出研究报告与中文图表** ([`report.py`](src/etf_analyzer/report.py))
  - 自动生成 `outputs/report.md`、结构化 CSV 指标表及 5 张高清中文可视化图表。

## 快速开始

### 1. 安装依赖（无需任何 API Key）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. 运行分析与回测

```bash
# 搜索确认全市场 ETF 代码与最新成交额
etf-lab search 红利低波

# 拉取近 5 年前复权日线与历史分红并缓存到本地 data/
etf-lab fetch --years 5

# 执行全套统计分析、策略回测并生成报告与图表（优先复用缓存；加 --refresh 强制更新）
etf-lab run --years 5

# 自定义标的子集、回测年限与交易费率
etf-lab run --codes 510300.SH,159915.SZ,510880.SH,512890.SH --years 5 --fee-bps 5 --dca-amount 1000
```

生成产物默认位于 `outputs/`：
- `outputs/report.md`：完整 Markdown 研究报告
- `outputs/charts/`：净值回撤图、风险收益散点图、分年度收益柱状图、相关性热力图、策略回测对比图
- `outputs/*.csv`：各 ETF 指标、策略回测汇总、定投 XIRR、分年度收益与相关性矩阵

### 3. 运行单元测试

```bash
pytest
```

## 目录结构

```text
├── pyproject.toml
├── src/etf_analyzer/
│   ├── universe.py      # 宽基 ETF 与红利 ETF 标的池定义
│   ├── client.py        # 免费开源 AKShare 多数据源客户端
│   ├── data.py          # 本地 CSV/JSON 缓存与对齐宽表构建
│   ├── analysis.py      # 绩效指标、类别等权指数、相关性与分红统计
│   ├── backtest.py      # 五类零未来函数策略回测引擎
│   ├── report.py        # Matplotlib 中文图表与 Markdown 报告生成
│   └── cli.py           # etf-lab 命令行入口
└── tests/               # 单元测试与端到端合成行情验证
```

> **风险提示**：本项目仅供量化研究与历史数据回测参考，不构成任何投资建议。
