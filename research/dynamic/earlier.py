"""连续份额对照，测试原区间外的历史，不使用估值、溢价或黄金减仓。"""
import numpy as np
import pandas as pd
from dynamic import ROOT, PRICE, CODES, schedule, apply_caps, save

pre = pd.read_csv(ROOT / "prehistory.csv",parse_dates=["date"],index_col="date")
overlap = pre.index.intersection(PRICE.index)
assert len(overlap)==5 and pre.loc[overlap].equals(PRICE.loc[overlap])
combined = pd.concat([pre.loc[pre.index < PRICE.index[0]],PRICE])
assert combined.index.is_unique and combined.index.is_monotonic_increasing
assert combined.pct_change().abs().max().max()<.15


def compare(start, end, method, freq):
    # 全部组合按相同频率再平衡，先结算原持仓当日收益，再按昨日信号调仓。
    price = combined.loc[:end]
    mode = "erc" if method=="cap" else method
    target = schedule(price,mode,60,freq).loc[start:]
    assert target.notna().all().all()
    returns = price.pct_change().loc[start:].to_numpy()
    assets = np.zeros(len(CODES))
    cash = 1.
    nav = []
    last = None
    for i,(dt,w) in enumerate(zip(target.index,target.to_numpy())):
        if i:
            cash *= 1.02**((dt-last).days/365.2425)
            assets *= 1+returns[i]
        if not i or last.to_period(freq)!=dt.to_period(freq):
            if method=="cap":
                w = apply_caps(w,[.50,.20,.50,.50])
            wealth = assets.sum()+cash
            goal = wealth*w
            # 卖出先扣费，现金不足时同比例缩小各项买入。
            sales = np.maximum(assets-goal,0)
            assets -= sales
            cash += .9995*sales.sum()
            buys = np.maximum(goal-assets,0)
            if buys.sum()>0:
                buys *= min(1.,cash/(1.0005*buys.sum()))
                assets += buys
                cash -= 1.0005*buys.sum()
        assert cash>=-1e-10
        nav.append(cash+assets.sum())
        last = dt
    arr = np.r_[1.,nav]
    return dict(开始=target.index[0],结束=last,累计收益=arr[-1]-1,
                复合年化=arr[-1]**(365.2425/(last-target.index[0]).days)-1,
                最大回撤=(arr/np.maximum.accumulate(arr)-1).min())


if __name__=="__main__":
    rows = []
    for label,start,end in [("早期","2021-01-01","2022-03-31"),
                          ("原区间","2022-04-01","2026-12-25"),
                          ("合并","2021-01-01","2026-12-25")]:
        for freq in ["M","Q"]:
            for method,name in [("B2","B2"),("均衡A","均衡A"),("inv","波动率倒数"),
                                ("erc","风险平价"),("cap","风险平价限仓"),
                                ("trend","趋势切换"),("breadth","仅切换B2比例")]:
                rows.append(dict(区间=label,更新=freq,规则=name,
                                 **compare(start,end,method,freq)))
    print(save(rows,"earlier").query('更新=="M"').round(5).to_string(index=False))
