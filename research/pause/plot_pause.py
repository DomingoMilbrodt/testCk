"""暂停买入的收益差额及预算压力情景。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def plot(folder):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                         "font.size":11,"text.color":"#163550","xtick.color":"#39556d",
                         "ytick.color":"#39556d"})
    table = pd.read_csv(folder/"summary.csv")
    recent = table.query("样本=='近期原池' and 策略=='双换手'").set_index("规则")
    budget = pd.read_csv(folder/"budgets.csv")
    budget = budget.query("样本=='近期原池' and 区间=='全程' and 热点预算==5").sort_values("基金预算")
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.4),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.135,right=.96,top=.71,bottom=.20,wspace=.27)
    fig.text(.045,.885,"暂停买入会错过多少收益？降低预算能减少多少风险？",size=18,weight="bold")
    fig.text(.045,.80,"近期原股票池   /   2024.01.02 – 2026.12.25   /   双换手策略，热点预算 5%，其余未分配资金留现金",color="#49637b")
    a.set_title("暂停买入相对基准的期末差额（元）",loc="left",pad=14,fontsize=12)
    keys = ["双弱","涨跌停","连板率","双弱三日","普跌","普跌三日","均线下行","指数"]
    values = recent.loc[keys,"对基准"]
    bars = a.barh(np.arange(len(keys)), values,height=.57,
                  color=["#087e75" if x>=0 else "#bd573b" for x in values])
    a.invert_yaxis()
    a.set_yticks(range(len(keys)),keys[:-1]+["低于 MA60"])
    a.axvline(0,color="#a7bac6",lw=1)
    a.bar_label(bars,labels=[f"{x:+,.0f}" for x in values],padding=5,fontsize=10)
    a.set_xlim(values.min()*1.30,abs(values.min())*.32)
    a.set_xticks([])
    b.set_title("各档 ETF 预算的压力回撤",loc="left",fontsize=12,pad=14)
    for field,name,c in [("压力回撤","同跌 25%","#087e75"),("同跌35","同跌 35%","#385b9b")]:
        y = -100*budget[field]
        b.plot(budget.基金预算,y,label=name,marker="o",lw=2.5,color=c)
        for x,v in zip(budget.基金预算,y):
            b.annotate(f"{v:.2f}%",(x,v),xytext=(0,8),textcoords="offset points",
                       ha="center",size=9,color=c,bbox=dict(facecolor="white",edgecolor="none",pad=.5))
    b.set_xticks(budget.基金预算)
    b.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    b.set_ylim(4,19)
    b.set_xlim(13.5,31.5)
    b.set_yticks([5,10,15])
    b.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    for y in (10,15):
        b.axhline(y,ls="--",lw=1,color="#c1cdd5",zorder=0)
    b.legend(frameon=False,ncol=2,loc="lower right",fontsize=10)
    for axis in (a,b):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0,pad=6)
    fig.text(.045,.055,"左图固定 ETF 预算 30%，信号收盘确认，次日只暂停新买单。右图保留原买卖规则，按每日实际持仓施加单次冲击。",size=10,color="#49637b")
    fig.savefig(folder/"pause.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    plot(p.parse_args().out)
