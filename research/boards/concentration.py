"""二板高开相对双换手的增益是否集中在个别股票？"""
import argparse
from pathlib import Path

import pandas as pd

from boards import BASE, baseline, build, s

GAP = "二板高开至少2%"


def run(out, capital, monthly):
    flags = pd.read_csv(out/"flags.csv")
    inp,pool = baseline()
    books = build(pool,flags)
    fills = pd.read_csv(out/"fills.csv")
    totals = fills[fills.方案.isin([BASE,GAP])].groupby(["代码","方案"]).损益.sum().unstack(fill_value=0)
    diff = (totals[GAP]-totals[BASE]).sort_values(ascending=False)
    # 只剔除已在至少一组实际成交的代码。未成交的候选在其他股票剔除后仍可递补。
    omit = [("原样",[])] + [("逐只",[symbol]) for symbol in diff.index]
    omit += [("前两只",list(diff.index[:2])),("前三只",list(diff.index[:3]))]
    groups = {(i,b):[t for t in books[b] if t.symbol not in codes]
              for i,(_,codes) in enumerate(omit) for b in [BASE,GAP]}
    replay,_,_ = s.j.accounts(inp,groups,capital,monthly)
    rows = []
    for i,(case,codes) in enumerate(omit):
        a,g = [replay(0,len(inp.dates),.30,.05,g=(i,b))[0] for b in (BASE,GAP)]
        rows.append(dict(处理=case,剔除=" ".join(codes),原贡献=diff.loc[codes].sum(),
                         原策略买入=a["买入"],高开买入=g["买入"],双换手资产=a["资产"],高开资产=g["资产"],
                         高开增益=g["资产"]-a["资产"]))
    if abs(rows[0]["高开增益"]-diff.sum())>.001:
        raise ValueError("请使用与成交记录一致的资金参数")
    data = s.save(out,rows,"concentration")
    print(data.groupby("处理").高开增益.agg(["count","min","max"]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    args = p.parse_args()
    run(args.out,args.capital,args.monthly)
