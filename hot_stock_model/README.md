# 热点股二波回测

[交易与卖点对照](outputs/report_wave2_backtest.md) · [模型复核](outputs/report.md) · [连板逐窗结果](outputs/wave2_stress.csv) · [复核说明](REVIEW.md) · [持股数量、退潮与 ETF 联合回测](../research/joint/README.md) · [卖点与收益集中度](../research/hot_risk/README.md) · [选股排序与换手率](../research/selection/README.md) · [二板量价、行业与早期行情复核](../research/boards/README.md) · [弱市暂停与预算压力测试](../research/pause/README.md)

先读交易报告中的成交与回撤，再看个股形态统计。原始事件使用扫描当时可获取的证券及状态，无法完整还原每个历史交易日的股票池。二波账户仅使用规则选股，机器学习模型单独评估。历史结果不能保证未来表现。

## 快速开始

```bash
# 在仓库虚拟环境中安装
pip install -e "./hot_stock_model[dev]"

# 扫描全市场近 3 年“5日两板”事件并执行完整分析、建模与图表生成
cd hot_stock_model
hot-stock run --years 3

# 仅使用已缓存的 data/double_zt_events.csv 重新分析与出图
hot-stock analyze

# 挖掘后续 90 交易日大行情股票（>=50% / 翻倍 / 3倍 / 5倍）并解剖达峰前洗盘与见顶买卖规律
hot-stock big-run-90d

# 运行“二波缩量低吸 + 大盘/情绪共振 + 分批/两段止盈”模拟回测（自动复用离线缓存日线）
hot-stock backtest --max-positions 5

# 运行单元测试
pytest
```

## 目录结构

```text
hot_stock_model/
├── pyproject.toml
├── src/hot_stock/
│   ├── client.py            # 免费零Key腾讯并发扫描客户端与乘法复权计算
│   ├── detector.py          # 严格涨停识别与“5日两板”事件提取（覆盖间隔1~4日）
│   ├── features.py          # 触发时点触发日特征工程与后续走势标签
│   ├── model.py             # 队列分层统计、单因子拆解与时间切分样本外ML模型
│   ├── big_run_90d.py       # 90交易日大行情股票名单、洗盘起爆原型与见顶买卖解剖
│   ├── strategy_backtest.py # 二波缩量低吸+大盘情绪共振+分批止盈模拟回测引擎
│   ├── report.py            # 高清中文图表渲染与 Markdown 报告生成
│   └── cli.py               # hot-stock 命令行入口
├── tests/                   # 涨停判定、除权复权、去重、90日解剖与二波回测盯市单元测试
├── data/                    # 全市场事件数据集、90日路径解剖明细及压缩回测窗口日线缓存
└── outputs/                 # 综合报告 (report.md / report_90d_big_runs.md / report_wave2_backtest.md)、CSV 与高清图表
```

> **风险提示**：本项目仅供历史数据量化统计与走势建模研究，不构成任何投资建议。
