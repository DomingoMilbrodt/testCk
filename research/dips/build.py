"""生成单文件对比页。"""
from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parent
columns = {
    "stress":"情景 来源 方式 XIRR 最大回撤 期末资产 相对同资金对照 相对原组合 笔数 实际现金均值",
    "rolling":"来源 方式 对照来源 年化胜 年化平 年化负 回撤胜 最深回撤",
    "synthetic":"情景 方式 期间收益 相比不买 期间买入额",
    "segments":"区间 来源 方式 相对原组合",
}
data = {}
for name,fields in columns.items():
    frame = pd.read_csv(root/(name+".csv"))
    if name=="stress":
        frame = frame[frame.情景.isin(["基准","额度5%","额度15%"])]
    data[name] = frame[fields.split()].to_dict("records")
payload = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
page = (root/"template.html.in").read_text(encoding="utf-8").replace("/*DATA*/null",payload)
(root/"compare.html").write_text(page,encoding="utf-8")
