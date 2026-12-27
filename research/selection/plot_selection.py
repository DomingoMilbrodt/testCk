"""对比不同换手组合与同日随机候选。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter
import pandas as pd


def plot(out):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                         "font.size":11, "text.color":"#153548", "xtick.color":"#375969",
                         "ytick.color":"#375969"})
    g = pd.read_csv(out/"grid.csv")
    t = g.pivot(index="启动", columns="回踩", values="领先")
    b = pd.read_csv(out/"budgets.csv")
    p = pd.read_csv(out/"placebo.csv")
    p = p[p.热点==.05]
    actual = b.loc[(b.费用倍数==1)&(b.区间=="全程")&(b.ETF==.30)&(b.热点==.05),"对ETF"].item()
    fig, (left,right) = plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={"width_ratios":[1,1.36]})
    fig.subplots_adjust(left=.08,right=.965,top=.71,bottom=.205,wspace=.28)
    fig.text(.045,.89,"换手筛选的效果能否经受两种检验？",fontsize=19,weight="bold")
    fig.text(.045,.795,"35% ETF + 10% 热点股",fontsize=13,weight="bold")
    fig.text(.045,.737,"不同换手上限下，25 个窗口中领先 ETF 的次数",fontsize=10.5)
    fig.text(.505,.795,"30% ETF + 5% 热点股",fontsize=13,weight="bold")
    fig.text(.505,.737,"500 次同日随机筛选，比较全程相对 ETF 的差额（元）",fontsize=10.5)
    cm = LinearSegmentedColormap.from_list("teals",["#eff5f5","#9dd6ca","#096b68"])
    left.imshow(t,cmap=cm,aspect="auto",vmin=16,vmax=25)
    left.set_xticks(range(5),[f"{v:g}%" for v in t.columns])
    left.set_yticks(range(5),[f"{v:g}%" for v in t.index])
    left.set_ylabel("二板日换手率上限")
    left.set_xlabel("回踩日换手率上限")
    for y in range(5):
        for x in range(5):
            val = t.iloc[y,x]
            left.text(x,y,str(val),color="white" if val>=22 else "#153548",ha="center",va="center")
    left.add_patch(plt.Rectangle((1.525,1.525),.95,.95,edgecolor="#e5a23f",lw=3,fill=False))
    right.grid(axis="y",color="#d9e5ec")
    right.set_axisbelow(True)
    right.hist(p.随机对ETF,bins=24,color="#49839f",edgecolor="white")
    right.axvline(0,ls="--",color="#23495a",lw=1)
    right.axvline(actual,color="#bf6025",lw=2.5)
    right.text(.97,.95,f"换手筛选  {actual:+,.0f} 元",transform=right.transAxes,
               ha="right",va="top",color="#984316",bbox=dict(facecolor="white",edgecolor="none",alpha=.93))
    right.set_xlabel("期末资产差额（元）")
    right.set_ylabel("次数")
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    right.locator_params(axis="x",nbins=5)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.045,.038,"金框为二板日 ≤ 10%、回踩日 ≤ 3%。对照账户按相同总预算投资 ETF。窗口重叠，随机抽样共用同一段历史。",fontsize=10.3)
    fig.savefig(out/"selection.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    plot(parser.parse_args().out)
