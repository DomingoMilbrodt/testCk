# ETF 分析与回测实验室

[主报告](outputs/report.md) · [策略调整与执行规则](STRATEGY.md) · [整手账户结果](outputs/practical.csv) · [逐笔订单](outputs/orders.csv) · [滚动检验](outputs/rolling_B.csv) · [倒波动率参考权重](outputs/inverse_weights.csv)

项目覆盖 6 只宽基、6 只红利、3 只美股 QDII 和 1 只黄金 ETF。v0.4 将研究用净值和可成交的场内价格分开。历史结果仅用于比较假设，不构成投资建议。

[专题研究 · 方案 B 用 A 股科技 ETF 替换纳指](research/tech/README.md)

[固定止盈与再平衡](research/sell_rules/README.md) · [估值与溢价卖点](research/exits/README.md) · [离线溢价计算器](research/exits/premium.html) · [黄金卖点研究](research/gold/README.md) · [减仓资金放哪里](research/idle/README.md) · [买点与分批加仓](research/entry/README.md) · [资产配比与回撤目标](research/weights/README.md) · [下载后离线筛选配比](research/weights/explore.html)

[动态配置、黄金卖点与组合回撤控制](research/dynamic/README.md) · [查看月末实际持仓](research/dynamic/holdings.csv)

[红利低波限仓与国债 ETF](research/bonds/README.md) · [查看 35 组回测](research/bonds/results.csv)

[调仓频率与偏离门槛](research/rebalance/README.md) · [下载离线对比页](research/rebalance/compare.html)

[动态现金仓位与纳指停买资金](research/cash/README.md) · [下载现金仓位试算页](research/cash/compare.html)

[回撤后加仓与预留现金成本](research/dips/README.md) · [下载加仓试算页](research/dips/compare.html)

[27 组参数逐季验证与风险压力测试](research/validation/README.md) · [参数与季度收益图](research/validation/stability.png)

[热点股二波交易复核](hot_stock_model/README.md) · [热点股仓位、退潮过滤与 ETF 联合回测](research/joint/README.md) · [卖点与收益集中度](research/hot_risk/README.md) · [选股排序、换手率与大盘环境](research/selection/README.md) · [二板量价、行业与早期行情复核](research/boards/README.md) · [弱市暂停与预算压力测试](research/pause/README.md)

## 复现仓库中的报告

在项目根目录使用 Python 3.11 或以上版本。安装后，以下计算直接读取随仓库提供的缓存。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
etf-lab run --category full --start 2021-12-26 --end 2026-12-26
python research/practical.py --rolling
python research/strategy_research.py
```

只分析 2025 年或使用不同券商费率时，指定独立输出路径即可保留原结果。

```bash
etf-lab run --start 2025-01-01 --end 2025-12-31 --fee-bps 5 --dca-amount 3000 --output-dir outputs/2025
python research/practical.py --initial 100000 --monthly 3000 --minimum 0 --band 0.05 --out outputs/no_minimum
```

## 数据及复权

- 默认 `run` 查近五年，日期会随运行日滚动。缓存范围不足时提示刷新。用上面的固定日期可复现快照。需要更新时运行 `etf-lab run --category full --years 5 --refresh --data-dir data-latest --output-dir outputs/latest`。单独抓取一组标的会更新该目录的缓存清单。
- `etf-lab search 红利低波` 可查代码。`fetch` 支持多行情源，主回测只接受腾讯 qfq 和完整的分红查询结果，拒绝新浪未复权兜底及混合口径。行情和分红通过 AKShare 获取。
- [收益模块](src/etf_analyzer/returns.py) 在完整缓存上先加回晚于各日的每份现金分红，再用（当日还原收盘价 + 当日每份派息）除以前日还原收盘价，逐日累乘后截取区间。假定腾讯采用加法前复权，拆并份额由行情源调整。除息日即可再投是简化假设。末日均价核查和份额变化检查只能发现部分异常。分红源返回空记录时按零次处理，仍可能漏报。未独立核对官方全收益指数。
- 使用 Python API 时，先 `prepare_returns(DataRepository().load_cached(FULL_ETFS))`，再将所得数据传给 `analyze_universe` 和 `run_default_backtests`。转换后的 `close` 是收益指数，原始行情保留在 `bars` 中。整手模拟需使用另行校验的场内价格。

## 回测约定

1. 主表按共同交易日对齐，满 63 日时留 61 日预热，随后同时建仓。更短区间只运行静态策略。定投和单品统计使用各自完整区间。类别等权为每日等权指数，不含交易成本。
2. 动量仅在宽基和红利中选取。均线、动量、逆波动率用前日及以前数据，旧持仓计入成交日涨跌，收盘按目标调仓。主表近似按单边费率乘以买卖权重变化之和计费，允许零碎份额。首次费用以建仓前本金为基准计入累计收益和回撤。期末不模拟清算。
3. CAGR 使用实际天数除以 365.2425。日波动率和夏普以 252 个交易日折算。XIRR 使用实际现金流日期和 365 天年基准。时间加权回撤剔除外部入金，保留交易损益和费用。
4. [整手模拟](src/etf_analyzer/execution.py) 引入现金利息、整手、最低佣金、滑点和可选溢价限制。参数和样本局限见 [执行规则](STRATEGY.md)。两张表使用不同本金流、再平衡和费用假设，不能混用。

## 其他研究

`research/` 中的分批建仓、等待回调、季度择时和跨市场长序列脚本需要在线行情。PE/PB 研究另用天天基金单位净值及分红和乐咕乐股估值，前月估值决定次月末的模拟成交。月度回撤不含月内低点，估值历史可能经过事后修订。遇到分红或份额口径无法确认时请核对源数据。参数筛选、事后分段和重叠窗口均不能替代未来独立样本验证。
