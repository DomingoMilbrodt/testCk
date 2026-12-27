"""将 CSV 摘要和逐窗口差额嵌入单文件交互报告。"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT/"results.csv")
windows = pd.read_csv(ROOT/"windows.csv")
out = {}
for fund,part in data.groupby("防守"):
    w = windows[windows.防守==fund].pivot(index="开始",columns="规则",values="XIRR")
    group = {}
    for _,s in part.iterrows():
        rule = s.规则
        if rule not in w:
            continue
        record = s[["XIRR","最大回撤","笔数","交易日数","费用","卖出笔数","红利峰值","AI峰值","平均偏离","期末资产"]].to_dict()
        record["delta"] = ((w[rule]-w["原规则"])*100).round(6).tolist()
        group[rule] = record
    out[fund] = group
payload = json.dumps(dict(data=out,dates=w.index.tolist()),ensure_ascii=False,separators=(",",":"),allow_nan=False)
page = (ROOT/"template.html.in").read_text(encoding="utf-8").replace("/*DATA*/null",payload)
(ROOT/"compare.html").write_text(page,encoding="utf-8")
