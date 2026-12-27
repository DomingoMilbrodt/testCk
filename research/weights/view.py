"""生成无外部依赖的 HTML 配比筛选器。"""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent
cols = ["纳指","人工智能","红利低波","黄金","现金目标"]
full = pd.read_csv(ROOT/"grid.csv")
all_rows = pd.concat([full[full.区间=="全程"],pd.read_csv(ROOT/"cash_grid.csv")])
stress = pd.read_csv(ROOT/"stress_grid.csv")
joined = all_rows.merge(stress[cols+["最深回撤","最低年化"]],on=cols,how="left",validate="one_to_one")
assert len(joined)==1845
data = []
for _,row in joined.iterrows():
    item = [int(row[c]) for c in cols]
    item += [round(row.XIRR*100,6),round(-row.最大回撤*100,6),round(row.期末资产)]
    item += [round(-row.最深回撤*100,6),round(row.最低年化*100,6)] if pd.notna(row.最深回撤) else [None,None]
    data.append(item)
html = (ROOT/"template.html").read_text(encoding="utf-8")
(ROOT/"explore.html").write_text(html.replace("/*ROWS*/[]",json.dumps(data,separators=(",",":"))),encoding="utf-8")
