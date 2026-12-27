"""用离线回测表生成无需联网的现金目标比较页。"""
from pathlib import Path
import json
import pandas as pd
from cash import run

root = Path(__file__).resolve().parent
read = lambda name: pd.read_csv(root/(name+".csv"))
stress = read("stress")
cases = []
for suffix,scene in [("","基准"),("_slow","慢减仓")]:
    for record in read("rolling"+suffix).to_dict("records"):
        name,level = record["规则"],record["门槛"]
        r = stress[(stress.情景==scene)&(stress.规则==name)&(stress.门槛==level)].iloc[0]
        _,table,_ = run(name,level,fast=not suffix,detail=True)
        monthly = table.loc[~table.index.to_period("M").duplicated(keep="last")]
        cases.append(dict(name=name+f"{level:.0%}" if level else name,slow=bool(suffix),
                          irr=r.XIRR,dd=r.最大回撤,balance=r.期末资产,avg=r.实际现金均值,
                          count=int(r.笔数),win=record["年化胜"],risk=record["回撤胜"],
                          actual=monthly.实际现金.round(6).tolist(),goal=monthly.目标现金.round(6).tolist()))
payload = dict(cases=cases,dates=monthly.index.strftime("%Y-%m").tolist(),
               premium=read("premium").fillna(0).to_dict("records"))
page = (root/"template.html.in").read_text(encoding="utf-8")
(root/"compare.html").write_text(page.replace("/*DATA*/null",json.dumps(payload,ensure_ascii=False,
    separators=(",",":"),allow_nan=False)),encoding="utf-8")
