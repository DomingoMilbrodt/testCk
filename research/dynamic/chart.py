"""根据回测输出重新生成图表。需要安装 Noto Sans CJK 字体。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
import pandas as pd

root = Path(__file__).resolve().parent
nav = pd.read_csv(root/"nav.csv",parse_dates=[0],index_col=0)
positions = pd.read_csv(root/"holdings.csv",parse_dates=["日期"])
w = positions[positions.规则=="风险平价"].set_index("日期")
plt.rcParams.update({"font.family":"Noto Sans CJK JP", "font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,
                     "text.color":"#142c3d","ytick.color":"#465969","xtick.color":"#465969"})
fig, (top, bottom) = plt.subplots(2,1,figsize=(11.3,7.1),sharex=True)
fig.subplots_adjust(left=.083,right=.965,top=.797,bottom=.135,hspace=.46)
fig.text(.065,.931,"风险平价如何调整四只 ETF 的仓位",fontsize=20,weight="bold")
fig.text(.066,.876,"2022.04 — 2026.12　/　每月按过去 60 个交易日计算风险贡献，叠加单品减仓规则",color="#506976")
for name,c in [("B2","#7a8694"),("风险平价","#007669"),("风险平价加降仓","#ca670a")]:
    top.plot(nav.index,nav[name],color=c,lw=1.7,label=name)
top.legend(ncols=3,loc="upper left",frameon=False,fontsize=10)
top.set_title("账户净值（已剔除追加资金）",loc="left",fontsize=12)
cols=["红利低波","黄金","纳指","人工智能","现金"]
bottom.stackplot(w.index,*[w[c] for c in cols],labels=cols,step="post",
                 colors=["#176b71","#e3af50","#496ca8","#9b80bf","#e0e7ed"])
bottom.set_title("风险平价实际仓位（月末）",loc="left",fontsize=12)
bottom.legend(ncols=5,loc="lower right",bbox_to_anchor=(1,1),frameon=False,fontsize=10)
bottom.set_ylim(0,1)
bottom.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
for ax in (top,bottom):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e3eaf0",lw=.7)
    ax.tick_params(length=0,pad=6)
    ax.set_xlim(nav.index[0],nav.index[-1])
bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
fig.text(.065,.028,"实际仓位含整手和停买影响。末月截至 12 月 25 日。净值不含新增本金的增长，资金年化另见报告。",color="#506976",fontsize=10)
fig.savefig(root/"dynamic.png",dpi=140)
