"""按窗口及随机顺序配对，同一费用和同一起点下比较卖出策略。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

BASE = "止盈25"


def pairs(w, rank):
    r = w[w.区间 == "滚动"].copy()
    idx = ["费用倍数", "开始", "结束"]
    old = r[r.方案 == BASE][idx+["资产", "旧价持仓"]]
    r = r.merge(old, on=idx, suffixes=("", "基准"), validate="many_to_one", how="left")
    if r.资产基准.isna().any():
        raise ValueError("缺少基准窗口")
    scores = rank.pivot(index="试验", columns="方案", values="对照差额")
    rows = []
    for (name, cost), d in r.groupby(["方案", "费用倍数"], sort=False):
        same = d.资产-d.资产基准
        fresh = d[(d.旧价持仓+d.旧价持仓基准) == 0]
        rows.append(dict(方案=name, 费用倍数=cost, 窗口数=len(d),
                         高于ETF=(d.对照差额>0).sum(), 高于原卖法=(same>0).sum(),
                         相对原卖法中位数=same.median(), 无旧价窗口=len(fresh),
                         无旧价高于ETF=(fresh.对照差额>0).sum(),
                         无旧价高于原卖法=(fresh.资产>fresh.资产基准).sum(),
                         随机次数=len(scores) if cost==1 else None,
                         随机高于ETF=(scores[name]>0).sum() if cost==1 else None,
                         随机高于原卖法=(scores[name]>scores[BASE]).sum() if cost==1 else None,
                         随机对照中位数=scores[name].median() if cost==1 else None))
    return pd.DataFrame(rows)


def run(out):
    w = pd.read_csv(out/"windows.csv")
    rank = pd.read_csv(out/"rank.csv")
    paired = pairs(w, rank)
    paired.to_csv(out/"paired.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "axes.unicode_minus":False,
                         "font.size":11, "text.color":"#142f42", "xtick.color":"#466475",
                         "ytick.color":"#466475"})
    names = ["止盈"+str(n) for n in (15,18,19,20,21,22,24,25,26,30,40,50)]
    selected = w[(w.区间=="全程") & (w.费用倍数==1)].set_index("方案").loc[names]
    rolls = paired[paired.费用倍数==1].set_index("方案").loc[names]
    fig, (ax,bx) = plt.subplots(2,1, figsize=(10.8,6.8), sharex=True)
    fig.subplots_adjust(left=.11,right=.96,top=.81,bottom=.16,hspace=.25)
    fig.text(.05,.91,"止盈点改变后，热点股能否持续跑赢等额 ETF？",fontsize=18, weight="bold")
    fig.text(.05,.85,"35% ETF + 10% 热点股   对比   45% ETF     /     止损固定为 10%     /     标准交易费用")
    x = np.arange(len(names))
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e1eaee")
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=6)
        a.set_xlim(-.55,len(x)-.45)
    ax.bar(x,selected.对照差额,color=np.where(selected.对照差额>0,"#178377","#c1684d"),width=.63)
    ax.axhline(0,color="#8196a0",lw=.8)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("全程期末资产差额（元）",loc="left",fontsize=11)
    bx.bar(x,rolls.高于ETF,color="#33648b",width=.63)
    bx.set_ylim(0,25)
    bx.set_yticks([0,5,10,15,20,25])
    bx.axhline(12.5,color="#67889a",lw=.9,ls="--")
    for k,v in enumerate(rolls.高于ETF):
        bx.text(k,v+.5,str(v),ha="center",fontsize=10)
    bx.set_title("25 个滚动窗口中领先的次数",loc="left",fontsize=11)
    bx.set_xticks(x,[s[2:]+"%" for s in names])
    fig.text(.05,.042,"横轴为止盈触发涨幅，各档等距排列。每个窗口从空仓开始，邻近窗口重叠 11 个月。样本截至 "+w.结束.max()+"。",fontsize=10)
    fig.savefig(out/"sell.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
