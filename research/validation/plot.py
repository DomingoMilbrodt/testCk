"""从已保存的参数及季度结果绘图。"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

ROOT = Path(__file__).resolve().parent
ink, muted, blue, orange = "#12314a", "#49637b", "#087e83", "#b14528"
mpl.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                                        "PingFang SC", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "text.color": ink, "font.size": 11,
                     "xtick.color": muted, "ytick.color": muted})


def draw():
    grid = pd.read_csv(ROOT / "grid.csv")
    quarter = pd.read_csv(ROOT / "quarters.csv")
    spread = quarter[quarter.方案 == "追收益"].set_index("季度").较原规则 * 100
    fig = plt.figure(figsize=(12, 8.6), facecolor="white")
    fig.text(.064, .932, "每季重选参数，有没有优势？", fontsize=24, weight="bold")
    fig.text(.065, .878, "固定参数的资金年化（XIRR）    |    行为红利目标上限，列为卖出门槛（百分点），方框标示原规则",
             fontsize=12, color=muted)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("teal", ["#eff4f7", "#8ed2c9", "#006265"])
    for i, (look, data) in enumerate(grid.groupby("窗口")):
        p = data.pivot(index="红利上限", columns="卖出门槛", values="XIRR")
        ax = fig.add_axes([.106+.312*i, .54, .24, .256])
        ax.imshow(p, cmap=cmap, vmin=grid.XIRR.min(), vmax=grid.XIRR.max(), aspect="auto")
        ax.set_title(f"回看 {look} 个交易日", weight="bold", color=ink, pad=11)
        ax.set_xticks(range(3), p.columns)
        ax.set_yticks(range(3), [f"{v}%" for v in p.index])
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        for j, cap in enumerate(p.index):
            for k, band in enumerate(p.columns):
                val = p.loc[cap, band]
                ax.text(k, j, f"{val:.2%}", ha="center", va="center", fontsize=13,
                        color="white" if val > .201 else ink)
                if (look,cap,band) == (60,35,5):
                    ax.add_patch(Rectangle((k-.48,j-.48),.96,.96,fill=False,edgecolor="#ffd876",lw=3))
    fig.text(.064,.416,"每季选过去两年年化最高的一组，下一季度比原规则多赚多少？", fontsize=16, weight="bold")
    fig.text(.065,.373,"连续持仓账户的季度净值收益差（百分点）", color=muted)
    ax = fig.add_axes([.086,.138,.86,.208])
    ax.axhline(0, color="#a0b1bc", lw=1)
    for i, x in enumerate(spread):
        col = blue if x > 0 else orange if x < 0 else muted
        ax.bar(i, x, color=col, width=.65)
        ax.text(i, x+(.34 if x >= 0 else -.34), f"{x:+.2f}" if x else "0",
                ha="center", va="center", color=col, weight="bold")
    ax.set_xticks(range(len(spread)), spread.index, fontsize=10)
    ax.set(xlim=(-.6, len(spread)-.4), ylim=(-3.75, 3))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks([-3,-2,-1,0,1,2,3])
    fig.text(.065,.045,"2024-04-01 至 2026-12-25    |    末季未结束    |    历史复盘，样本已用于策略研究", color=muted)
    fig.savefig(ROOT / "stability.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
