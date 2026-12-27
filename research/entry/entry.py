"""复用 B2 减仓账户，比较四种重新投入资金的信号。"""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "idle"))
from idle import study, GOLD, EXITS, Reserve

N, A, D, G = CODES = list(study.weights["B2"])
DATES = study.dates
WEIGHTS = pd.Series(study.weights["B2"])
NAV = pd.read_csv(ROOT.parent / "tech/nav513100.csv", index_col=0, parse_dates=[0])["单位净值"]
NAV = NAV.loc["2020":].copy()
NAV.loc[NAV.index < "2022-01-13"] /= 5
assert NAV.index.is_monotonic_increasing and NAV.index.is_unique
assert NAV.pct_change().abs().max() < .2
RULES = {"原恢复": "", "纳指分批": "N", "黄金企稳": "G", "AI低估": "A",
         "组合回撤": "P", "四项合用": "NGAP"}


def indicators(frame, nav, gold, flags, *, lookback=252, trend=20, lag=3):
    """每行只包含执行日前可用的信息。"""
    out = pd.DataFrame(index=frame.index)
    nd = 1 - nav / nav.rolling(lookback).max()
    out["纳指回撤"] = nd.reindex(frame.index, method="ffill").shift(lag)
    p = frame[G].shift(1)
    ma = p.rolling(trend).mean()
    out["黄金企稳"] = ((p > ma).rolling(3).sum() == 3) & (ma > ma.shift(5))
    daily = frame[CODES].pct_change(fill_method=None).fillna(0) @ WEIGHTS
    ref = (1 + daily).cumprod().shift(1)
    out["组合回撤"] = 1 - ref / ref.rolling(120, min_periods=60).max()
    out["黄金减仓"] = gold.reindex(frame.index) < 1
    out[["溢价估计","纳指停买","AI分位","AI触发"]] = flags[["溢价估计","纳指停买","AI分位","AI触发"]]
    return out


@lru_cache(None)
def history(lookback=252, trend=20, lag=3):
    return indicators(study.data, NAV, GOLD, study.signals(**EXITS),
                      lookback=lookback, trend=trend, lag=lag).iloc[61:]


def allocate(sig, mode, *, step=.10, low=.20, dip=.08, size=.05, cap=.05):
    """信号冲突时先恢复黄金，再分配纳指和 AI，最后分配组合加仓。"""
    result = np.zeros((len(sig),4))
    free = np.zeros(len(sig))
    stage = 0
    early = cheap = contrarian = False
    eligible = np.zeros(4, dtype=bool)
    for i,r in enumerate(sig.itertuples()):
        free[i] = room = .10*r.黄金减仓 + .05*r.AI触发 + .125*r.纳指停买
        if room == 0:
            stage = 0
            early = cheap = contrarian = False
            continue
        if "G" in mode:
            early = r.黄金减仓 and (early or r.黄金企稳)
            if early:
                result[i,3] = min(size, .10)
                room -= result[i,3]
        if "N" in mode:
            if r.纳指停买 or r.纳指回撤 <= .05:
                stage = 0
            elif r.溢价估计 <= cap:
                stage = max(stage, sum(r.纳指回撤 >= round(step*n, 10) for n in (1,2,3)))
            amount = min(room, stage*size/2)
            # 已开档位可保留；高溢价时不因腾出新额度而提高额外目标。
            if r.溢价估计 > cap:
                amount = min(amount, result[i-1,0] if i else 0.)
            result[i,0] = amount
            room -= amount
        if "A" in mode:
            if r.AI触发 or r.AI分位 >= .50:
                cheap = False
            elif r.AI分位 <= low:
                cheap = True
            if cheap:
                result[i,1] = min(room, size)
                room -= result[i,1]
        if "P" in mode:
            if r.组合回撤 <= .03:
                contrarian = False
            elif not contrarian and r.组合回撤 >= dip:
                contrarian = True
                eligible = np.array([r.溢价估计 <= cap and not r.纳指停买,
                                     not r.AI触发, True, not r.黄金减仓])
            if contrarian:
                # 触发时按常规权重分配，风险信号新触发或溢价过高时取消对应份额。
                eligible &= [not r.纳指停买 and r.溢价估计 <= cap,
                             not r.AI触发, True, not r.黄金减仓]
                if room > 1e-9:
                    pool = WEIGHTS.to_numpy() * eligible
                    result[i] += min(room,size)*pool/pool.sum()
    assert (result >= -1e-10).all() and (result.sum(axis=1) <= free+1e-10).all()
    return pd.DataFrame(np.maximum(result,0).round(10), index=sig.index, columns=CODES)


def account(label, extra, start=61, stop=None, cash="现金2%"):
    rate = {"现金2%":.02, "现金1%":.01, "零息":0.}.get(cash)
    reserve = Reserve(cash,start) if rate is None else None
    row, orders, nav = study.run("B2",label,EXITS,start,stop,rate=rate or 0.,details=True,
                                 gold_factor=GOLD,reserve=reserve,extra_targets=extra)
    times = extra.loc[DATES[start:stop]]
    row["额外目标天数"] = int((times.sum(axis=1)>0).sum())
    row["最大额外目标"] = times.sum(axis=1).max()
    row["交易笔数"] = len(orders)
    row["闲资费用"] = reserve.fees if reserve else 0.
    return row, orders, nav


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / (name+".csv"),index=False,encoding="utf-8-sig")
    return df


def evaluate():
    sig = history()
    goals = {k:allocate(sig,m) for k,m in RULES.items()}
    full, changes, windows, cash_test = [], [], [], []
    dates = DATES[61:]
    spans = [("截至2025年底",61,DATES.searchsorted("2026-01-01")),
             ("2026年重开",DATES.searchsorted("2026-01-01"),None)]
    for d in dates[~dates.to_period("M").duplicated()]:
        end = d.to_period("M") + 24
        if end > dates[-1].to_period("M"):
            break
        spans.append(("滚动",DATES.get_loc(d),DATES.searchsorted(end.start_time)))
    for label, extra in goals.items():
        row, logs, nav = account(label,extra)
        if label == "原恢复":
            assert abs(row["期末资产"]-450061.603865)<.01
            assert abs(row["最大回撤"]+.10720335768333933)<1e-8
        full.append(row)
        # 这里展示信号日对应品种的实际净成交，可能包含同日例行调仓。
        trades = {(d,c):(u,p,f) for _,_,d,c,u,p,f in logs}
        diff = extra.diff().fillna(extra)
        for i,j in zip(*np.nonzero(diff.to_numpy())):
            d,c = extra.index[i], CODES[j]
            units,price,fee = trades.get((d,c),(0,study.data.at[d,c],0.))
            changes.append(dict(规则=label,执行日=d,代码=c,额外目标变化=diff.iat[i,j],
                                额外目标=extra.iat[i,j],净份额=units,价格=price,费用=fee,
                                **sig.loc[d].to_dict()))
        for period, start, stop in spans:
            windows.append(dict(区间=period,**account(label,extra,start,stop)[0]))
        for cash in ["零息","现金1%","现金2%","511880","159650","511260"]:
            cash_test.append(dict(闲资=cash,**account(label,extra,cash=cash)[0]))
    x = save(full,"results")
    print(x[["规则","期末资产","XIRR","最大回撤","交易笔数","额外目标天数","最大额外目标"]].round(6).to_string(index=False),flush=True)
    save(changes,"events")
    save(cash_test,"cash")
    w = save(windows,"windows")
    rows = []
    for metric in ["XIRR","最大回撤"]:
        matrix = w[w.区间=="滚动"].pivot(index="开始",columns="规则",values=metric)
        assert len(matrix)==33
        for k in goals:
            delta = matrix[k]-matrix["原恢复"]
            rows.append(dict(指标=metric,规则=k,改善=(delta>1e-8).sum(),持平=(delta.abs()<=1e-8).sum(),
                             变差=(delta< -1e-8).sum(),中位差=delta.median(),最差差额=delta.min(),最好差额=delta.max()))
    save(rows,"rolling")


def sensitivity():
    tests = {"N":("step",[.08,.10,.12]), "A":("low",[.10,.20,.30]),
             "P":("dip",[.06,.08,.10]), "G":("trend",[10,20,40])}
    rows = []
    for label,mode in RULES.items():
        if mode not in tests:
            continue
        name, options = tests[mode]
        for value in options:
            for size in [.025,.05]:
                for delay in [0,1,3]:
                    cfg = {name:value}
                    sig = history(trend=cfg.pop("trend",20))
                    # 延迟的是买入信号。原减仓、停买和恢复日期不变。
                    delayed = sig.copy()
                    cols = ["纳指回撤","黄金企稳","AI分位","组合回撤"]
                    delayed[cols] = sig[cols].shift(delay)
                    if delay:
                        delayed.loc[delayed.index[:delay],"黄金企稳"] = False
                    extra = allocate(delayed,mode,size=size,**cfg)
                    rows.append(dict(参数=name,取值=value,加仓规模=size,延迟=delay,
                                     **account(label,extra)[0]))
    save(rows,"sensitivity")


def attribution():
    """事后归因，保持其他信号不变，依次关闭一段额外仓位重跑全账户。"""
    sig = history()
    rows = []
    base = account("原恢复",allocate(sig,""))[0]["期末资产"]
    for label, mode in [*RULES.items(),("AI分位30","A")]:
        if not mode or len(mode)>1:
            continue
        extra = allocate(sig, mode, low=.30 if label=="AI分位30" else .20)
        active = extra.sum(axis=1)>0
        starts = active.index[active & ~active.shift(fill_value=False)]
        ends = active.index[~active & active.shift(fill_value=False)]
        full = account(label,extra)[0]["期末资产"]
        for i,start in enumerate(starts):
            stop = ends[i] if i<len(ends) else extra.index[-1]
            changed = extra.copy()
            changed.loc[start:stop] = 0
            without = account(label,changed)[0]["期末资产"]
            price = study.data.loc[stop,CODES]/study.data.loc[start,CODES]-1
            rows.append(dict(规则=label,开始=start,结束=stop,已结束=i<len(ends),
                             期末资产=full,去掉该段期末资产=without,去掉该段相对基准=without-base,
                             该段边际影响=full-without,**{c+"涨跌":price[c] for c in CODES}))
    save(rows,"episodes")


def checks():
    # 检验将资金提前分配到多个品种的代价，包含延后黄金恢复的独立对照。
    tests = []
    for wait in [0,10,20,40]:
        sig = history().copy()
        cut = sig.黄金减仓
        length = cut.groupby((~cut).cumsum()).cumsum()
        sig["黄金企稳"] &= length > wait
        for label, mode in [("黄金企稳","G"),("四项合用","NGAP")]:
            tests.append(dict(最少等待日=wait,**account(label,allocate(sig,mode))[0]))
    save(tests,"cooldown")
    trials = []
    for lookback in [120, 252]:
        for lag in [3, 4, 5]:
            for cap in [.03, .05, .08]:
                sig = history(lookback=lookback,lag=lag)
                extra = allocate(sig,"N",cap=cap)
                trials.append(dict(净值窗口=lookback,滞后日=lag,溢价上限=cap,
                                   **account("纳指分批",extra)[0]))
    save(trials,"nasdaq")


if __name__ == "__main__":
    evaluate()
    sensitivity()
    attribution()
    checks()
