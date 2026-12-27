"""查看红利低波集中度与国债实际建仓时间。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from bonds import ROOT, simulate

_,base,_ = simulate(detail=True)
_,pick,_ = simulate("超额",.35,0.,"10年",detail=True)
first = pick.index[pick.实际国债>0][0]
peak = pick.实际红利低波.idxmax()
navy, teal, orange, grey = "#122f42","#00776b","#c06914","#6c8194"
plt.rcParams.update({"font.family":"Noto Sans CJK JP","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                     "text.color":navy,"ytick.color":grey,"xtick.color":grey})
fig,(top,low) = plt.subplots(2,1,figsize=(11.5,7.6),sharex=True,gridspec_kw={"height_ratios":[1.35,1]})
fig.subplots_adjust(left=.08,right=.961,top=.773,bottom=.143,hspace=.42)
fig.text(.062,.932,"红利低波设 35% 目标上限后，国债何时买入？",fontsize=20,weight="bold")
fig.text(.063,.875,"2022.04 — 2026.12    /    只把红利低波超出的目标转给 10 年国债 ETF，按 100 份一手模拟成交",color=grey)
top.plot(base.index,base.实际红利低波,lw=1.65,color=grey,label="原组合实际仓位")
top.plot(pick.index,pick.实际红利低波,lw=1.7,color=teal,label="调整后实际仓位")
top.axhline(.35,ls="--",lw=1,color=orange,label="35% 目标上限")
top.set_ylim(.10,.61)
top.set_yticks([.1,.2,.3,.4,.5,.6])
top.scatter([peak],[pick.实际红利低波.max()],color=teal,s=28,zorder=4)
top.annotate(f"实际峰值 {pick.实际红利低波.max():.2%}",xy=(peak,pick.实际红利低波.max()),
             xytext=(-32,-42),textcoords="offset points",ha="center",color=teal,
             arrowprops={"arrowstyle":"->","color":teal})
low.fill_between(pick.index,0,pick.实际国债,color=teal,alpha=.85,label="实际仓位")
low.plot(pick.index,pick.目标国债,color=orange,lw=1.6,label="国债目标")
low.set_ylim(0,.18)
low.set_yticks([0,.05,.10,.15])
low.annotate("首次成交   "+first.strftime("%Y-%m-%d"),xy=(first,.098),xytext=(-60,10),
             textcoords="offset points",ha="right",color=teal,arrowprops={"arrowstyle":"->","color":teal})
for ax,title in [(top,"红利低波  512890"),(low,"10 年国债  511260")]:
    ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=12)
    ax.legend(loc="lower right",bbox_to_anchor=(1,1),ncols=3,frameon=False,fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e2e8ef")
    ax.tick_params(length=0,pad=6)
    ax.set_xlim(pick.index[0],pick.index[-1])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
low.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
low.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
fig.text(.062,.042,"2024 年已有国债目标，因不足一手暂留现金。到 2025 年 11 月才首次买入，持债 281 个交易日。",color=grey)
fig.savefig(ROOT/"allocation.png",dpi=140)
