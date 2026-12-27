"""逐起点匹配相同总预算的 ETF 账户。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def paired(df):
    keys = ["区间", "开始", "结束", "费用倍数", "预算"]
    x = df.copy()
    x["预算"] = (100 * (x.ETF + x.热点)).round().astype(int)
    controls = x[x.热点 == 0][keys + ["资产", "最大回撤", "投入"]]
    m = x[x.热点 > 0].merge(controls, on=keys, how="left", validate="many_to_one",
                         suffixes=("", "对照"))
    if not (m.投入 == m.投入对照).all():
        raise ValueError("缺少等额对照账户")
    m["差额"] = m.资产 - m.资产对照
    m["回撤改善"] = m.最大回撤 - m.最大回撤对照
    return m


def compare(out):
    m = paired(pd.read_csv(out / "portfolios.csv"))
    rows = []
    for (e, h, cost), x in m.groupby(["ETF", "热点", "费用倍数"]):
        y = x[x.区间 == "滚动"]
        rows.append(dict(ETF=e, 热点=h, 对照ETF=e+h, 费用倍数=cost,
                         全程差额=x.loc[x.区间 == "全程", "差额"].item(),
                         后段差额=x.loc[x.区间 == "后段", "差额"].item(),
                         窗口=len(y), 领先=(y.差额 > 0).sum(),
                         中位差额=y.差额.median(), 最差差额=y.差额.min(),
                         最好差额=y.差额.max(), 回撤更小=(y.回撤改善 > 0).sum(),
                         最差回撤=x.最大回撤.min(), 最差混合冲击=x.股跌30基金跌20.min(),
                         最差同跌25=x.同跌25.min()))
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False, encoding="utf-8-sig",
                              float_format="%.8g")
    plot(m, out)


def plot(m, out):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    mpl.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                         "text.color": "#152e45", "xtick.color": "#455869",
                         "ytick.color": "#455869", "font.size": 11})
    x = m[(m.区间 == "滚动") & (m.ETF == .35) & (m.热点 == .10)]
    x = x.pivot(index="开始", columns="费用倍数", values="差额").sort_index()
    fig, ax = plt.subplots(figsize=(11, 5.3))
    fig.subplots_adjust(left=.10, right=.965, bottom=.22, top=.75)
    fig.text(.055, .89, "用 10% 热点股替换等额 ETF，换个起点会怎样？", size=19, weight="bold")
    fig.text(.055, .81, "35% ETF + 10% 热点股  减去  45% ETF    /    各自从空仓开始，比较 12 个月期末资产差额（元）", color="#455869")
    i = np.arange(len(x))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e9ec")
    ax.bar(i, x[1], color=np.where(x[1] > 0, "#0e857f", "#bd543c"), width=.68)
    ax.scatter(i, x[2], marker="D", s=15, zorder=4, color="#182e53")
    ax.axhline(0, color="#8799a4", lw=.9)
    ax.set_xticks(i[::3], x.index.str[:7][::3])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(-.75, len(x)-.25)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    fig.text(.055, .065, f"起始月   |   标准费用下领先 {(x[1] > 0).sum()}/{len(x)} 期    ◆ 双倍费用下领先 {(x[2] > 0).sum()}/{len(x)} 期    |   窗口重叠，末月截至 {m.结束.max()}，仅供历史比较。", color="#455869")
    fig.savefig(out / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    compare(parser.parse_args().out)
