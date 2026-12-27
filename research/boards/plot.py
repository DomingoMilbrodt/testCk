"""展示两个独立时期的配对回测，金额按传入文件计算。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd


def plot(out):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                         "font.size":11,"text.color":"#173853","xtick.color":"#486479",
                         "ytick.color":"#486479"})
    table = pd.read_csv(out/"matched.csv").query("广度==4")
    fig,axes = plt.subplots(1,2,figsize=(12,5.6))
    fig.subplots_adjust(left=.05,right=.98,bottom=.24,top=.71,wspace=.2)
    fig.text(.05,.89,"把 5% 的 ETF 预算换成热点股，期末能多赚多少？",size=19,weight="bold")
    fig.text(.05,.81,"30% ETF + 5% 热点股  对比  35% ETF    /    同一组六个代码段，分期从空仓重启，金额单位为元",color="#486479")
    keys = ["双换手"]+[f"二板高开至少{n}%" for n in (2,3,4,5)]
    for ax,era,period in zip(axes, ["早期","近期"],["2022.04 – 2023.12","2024.01 – 2026.12"]):
        frame = table[table.样本==era].set_index("方案").loc[keys]
        bars = ax.bar(range(5),frame.对ETF,width=.63,color=["#13827f" if n>0 else "#bd5940" for n in frame.对ETF])
        ax.axhline(0,lw=1,color="#728496")
        ax.set_title(period+"   ·   领先窗口数 / 全部窗口数见下方",loc="left",fontsize=12,pad=10)
        labels = ["双换手","≥ 2%","≥ 3%","≥ 4%","≥ 5%"]
        ax.set_xticks(range(5),[f"{k}\n{r.胜ETF} / {r.窗口}" for k,r in zip(labels,frame.itertuples())])
        ax.bar_label(bars,labels=[f"{v:+,.0f}" for v in frame.对ETF],padding=4,size=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e2e9ee")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both",length=0,pad=6)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.margins(y=.19)
    fig.text(.05,.06,"百分比为额外要求的二板日高开幅度。两图纵轴不同，按月重启的 12 个月窗口彼此重叠，末月截至 12 月 25 日。",size=10,color="#486479")
    fig.savefig(out/"boards.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    plot(p.parse_args().out)
