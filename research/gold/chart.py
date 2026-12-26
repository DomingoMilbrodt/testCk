"""在安装了 Noto Sans CJK 的环境中生成研究图。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from gold import ROOT, PRICE, RULES, BASE, study, account, factor, np

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "text.color": "#142c3d", "ytick.color": "#466270", "xtick.color": "#466270"})
dates = study.dates[61:]
p = PRICE.loc[dates]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.2, 6), sharex=True)
fig.subplots_adjust(left=.09, right=.97, top=.79, bottom=.15, hspace=.36)
fig.text(.065, .93, "黄金减仓的代价和保护作用", fontsize=19, weight="bold")
fig.text(.066, .865, "方案 B2   /   2022.04 — 2026.12   /   每日检查 120 日高点回撤，触发后黄金目标从 30% 降至 15%", color="#476577")
top.plot(dates, p, color="#aa6209", lw=1.65)
top.set_title("黄金 ETF 518880 收盘价（元）", loc="left", fontsize=12)
bottom.set_title("组合从前期高点的回撤", loc="left", fontsize=12)
for label, k, c in [("季度再平衡",BASE,"#798391"),("每日检查回撤","每日查120日高点回撤10%","#00736b")]:
    scale = factor(PRICE, *RULES[k])
    nav = account("B2", k, scale)[2]
    dd = nav/np.maximum.accumulate(np.maximum(nav,1))-1
    bottom.plot(dates, dd, label=label, color=c, lw=1.45)
for ax in (top, bottom):
    for day, end in zip(dates[scale.loc[dates].diff()<0],
                        list(dates[scale.loc[dates].diff()>0])+[dates[-1]]):
        ax.axvspan(day, end, color="#d9efec", alpha=.75, lw=0, zorder=-3)
    ax.grid(axis="y", color="#e2e8ec", lw=.7)
    ax.tick_params(length=0, pad=6)
    ax.set_xlim(dates[0], dates[-1])
bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
bottom.legend(loc="lower left", ncols=2, frameon=False, fontsize=10)
fig.text(.065, .025, "浅绿色为减仓期间。前三次恢复时金价均高于减仓日，第四次截至 2026 年 12 月 25 日仍未恢复。", color="#476577")
fig.savefig(ROOT / "gold.png", dpi=135)
