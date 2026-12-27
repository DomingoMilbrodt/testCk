"""动态配置检验。根目录运行 python research/dynamic/dynamic.py。"""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "idle"))
from idle import study, GOLD, EXITS

CODES = list(study.weights["B2"])
DATES = study.dates
FIRST = 61
CUT = DATES.searchsorted("2025-01-01")
PRICE = study.data[CODES]
B2 = np.array([.25,.10,.35,.30])
BAL = np.array([.30,.05,.40,.25])
BULL = np.array([.50,.20,.10,.20])
DEF = np.array([.20,.05,.40,.15])
FIXED = {"B2":B2, "均衡A":BAL, "稳健B":DEF, "进取":BULL, "B2留10%":.9*B2}
MODES = {**{k:(k,False) for k in FIXED},
         "波动率倒数":("inv",False), "风险平价":("erc",False),
         "趋势切换":("trend",False), "B2回撤降仓":("B2",True),
         "风险平价加降仓":("erc",True), "风险平价限仓":("erc",False),
         "限仓季度更新":("erc",False), "限仓加降仓":("erc",True)}
COLS = ["纳指","人工智能","红利低波","黄金"]


def parity(cov):
    """对协方差矩阵做循环坐标下降，求 x_i (Σx)_i = 1，再归一化。"""
    cov = np.asarray(cov, dtype=float)
    diag = np.diag(cov)
    if not np.isfinite(cov).all() or (diag<=0).any():
        raise ValueError("波动率必须为正")
    x = 1/np.sqrt(diag)
    for _ in range(300):
        for j,a in enumerate(diag):
            b = cov[j]@x - a*x[j]
            x[j] = (np.sqrt(b*b+4*a)-b)/(2*a)
        if np.max(np.abs(x*(cov@x)-1)) < 1e-9:
            return x/x.sum()
    raise RuntimeError("风险平价未收敛")


def schedule(frame, method, look=60, freq="M", lag=0, shrink=0.):
    """组合权重按执行日存储。全部观测日期严格早于相应执行日。"""
    dates = frame.index
    if method in FIXED:
        return pd.DataFrame(np.tile(FIXED[method],(len(dates),1)),index=dates,columns=CODES)
    if method not in ("inv","erc","trend","breadth"):
        raise ValueError(method)
    updates = ~dates.to_period(freq).duplicated()
    prices = frame[CODES].to_numpy()
    returns = prices[1:]/prices[:-1]-1
    path = np.full(prices.shape,np.nan)
    for i in np.flatnonzero(updates):
        end = i-lag
        if end < look+1:
            continue
        if method in ("trend","breadth"):
            count = (prices[end-1] > prices[end-look:end].mean(axis=0)).sum()
            if method == "trend":
                path[i] = BULL if count>=3 else DEF if count<=1 else BAL
            else:
                path[i] = B2 * (1 if count>=3 else .7 if count<=1 else .85)
        else:
            r = returns[end-1-look:end-1]
            cov = np.cov(r,rowvar=False)
            if method=="inv":
                w = 1/np.sqrt(np.diag(cov))
                path[i] = w/w.sum()
            else:
                path[i] = parity((1-shrink)*cov+shrink*np.diag(np.diag(cov)))
    return pd.DataFrame(path,index=dates,columns=CODES).ffill()


@lru_cache(None)
def path(method,look=60,freq="M",lag=0,shrink=0.):
    return schedule(PRICE,method,look,freq,lag,shrink)


class Brake:
    """独立账户从零档开始，可一次跨档。按上一交易日的剔除入金回撤执行。"""
    def __init__(self, step=.20, offset=0.):
        self.level = 0
        self.step = step
        self.high = np.array([.05,.08,.10])+offset
        self.low = np.array([.03,.06,.08])+offset
        self.scales = []
        self.drawdowns = []

    def __call__(self, drawdown):
        while self.level and drawdown <= self.low[self.level-1]:
            self.level -= 1
        while self.level < 3 and drawdown >= self.high[self.level]:
            self.level += 1
        self.drawdowns.append(drawdown)
        self.scales.append(1-self.level*self.step)
        return self.scales[-1]


def apply_caps(weights, limits):
    """将超出上限的部分按剩余品种的原始权重分配。"""
    w = np.array(weights, dtype=float)
    caps = np.array(limits, dtype=float)
    if np.any(w<=0) or np.any(caps<=0) or caps.sum()<1:
        raise ValueError("不可行的上限")
    available = np.ones(len(w),bool)
    for _ in range(len(w)):
        excess = available & (w>caps)
        if not excess.any():
            break
        available[excess] = False
        w[excess] = caps[excess]
        if available.any():
            w[available] *= (1-w[~available].sum())/w[available].sum()
    return w


@lru_cache(None)
def capped(look, freq, lag, shrink, cap):
    base = path("erc",look,freq,lag,shrink)
    clean = base.dropna().drop_duplicates()
    mapping = {tuple(w):apply_caps(w,[cap,.20,cap,cap]) for w in clean.values}
    values = [mapping.get(tuple(w), w) for w in base.values]
    return pd.DataFrame(values, index=base.index, columns=CODES)


def run(name, start=FIRST, stop=None, *, look=60, freq="M", lag=0, shrink=0.,
        rate=.02, multiplier=1., exits=True, step=.20, offset=0., method=None,
        override=None, detail=False, cap=None, omit=None):
    default, use_brake = MODES[name]
    if name == "限仓季度更新":
        freq = "Q"
    base = path(method or default,look,freq,lag,shrink) if override is None else override
    if name in ("风险平价限仓","限仓季度更新","限仓加降仓") or cap is not None:
        base = capped(look,freq,lag,shrink,.50 if cap is None else cap)
    brake = Brake(step,offset) if use_brake else None
    rules = EXITS.copy() if exits else {}
    if omit is not None:
        rules.pop({"黄金":None,"纳指":"premium","AI":"assets"}[omit],None)
    gold = GOLD if exits and omit!="黄金" else None
    row,logs,nav = study.run("B2",name,rules,start,stop,rate=rate,
        details=True,gold_factor=gold,base_path=base,
        drawdown_rule=brake,fee_fn=lambda v:multiplier*study.charge(v))
    row.pop("方案")
    days = DATES[start:stop]
    dd = 1-nav/np.maximum.accumulate(np.maximum(1,nav))
    scale = np.array(brake.scales) if brake else np.ones(len(days))
    if brake:
        np.testing.assert_allclose(brake.drawdowns,np.r_[0.,dd[:-1]],atol=1e-10)
    row.update(交易笔数=len(logs),降仓天数=int((scale<1).sum()),
               降仓档位变化=int(np.count_nonzero(np.diff(scale))),
               年化波动率=np.std(nav[1:]/nav[:-1]-1,ddof=1)*np.sqrt(252),
               溢价归零后资产=row["期末资产"]-row["纳指份额"]*(
                   PRICE.at[days[-1],"513100"]-study.data.at[days[-1],"nav513100"]))
    if not detail:
        return row
    targets = base.loc[days].copy()
    if exits:
        s = study.signals(**rules).loc[days]
        targets[["513100","159819"]] *= s[["513100","159819"]]
        if gold is not None:
            targets["518880"] *= gold.loc[days]
    targets = targets.mul(scale,axis=0)
    targets.columns = COLS
    targets["现金目标"] = (1-targets.sum(axis=1)).clip(lower=0.)
    targets["风险倍数"] = scale
    targets["净值"] = nav
    targets["回撤"] = -dd
    row["平均现金目标"] = targets.现金目标.mean()
    return row, targets, logs


def save(data,filename):
    df = pd.DataFrame(data)
    df.to_csv(ROOT / (filename+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
    return df


def replay(logs, target):
    """独立按成交日志重建持仓、现金和剔除入金的净值，仅用于主情景核对。"""
    prices = PRICE.loc[target.index]
    units = pd.DataFrame(0,index=prices.index,columns=CODES)
    costs = pd.Series(0.,index=prices.index)
    for _,_,day,code,q,p,fee in logs:
        assert q % 100 == 0 and p == prices.at[day,code]
        units.at[day,code] += q
        costs.at[day] += fee
    positions = units.cumsum()
    assert (positions >= 0).all().all()
    flows = pd.Series(0.,index=prices.index)
    flows.loc[~prices.index.to_period("M").duplicated()] = 3000.
    flows.iloc[0] = 100000.
    increments = flows - costs - (units*prices).sum(axis=1)
    growth = 1.02**((prices.index-prices.index[0]).days.to_numpy()/365.2425)
    cash = (increments/growth).cumsum()*growth
    assert cash.min()>=-1e-6
    assets = (positions*prices).assign(现金=cash)
    wealth = assets.sum(axis=1)
    daily = (wealth-flows)/wealth.shift()
    daily.iloc[0] = wealth.iloc[0]/flows.iloc[0]
    np.testing.assert_allclose(daily.cumprod(),target.净值,rtol=1e-10)
    weights = assets.div(wealth,axis=0)
    weights.columns = COLS+["现金"]
    return weights


def full():
    results,changes,events,transactions = [],[],[],[]
    navs = {}
    holdings = []
    for name in MODES:
        row,target,logs = run(name,detail=True)
        actual = replay(logs,target)
        for dt,r in actual.loc[~actual.index.to_period("M").duplicated(keep="last")].iterrows():
            holdings.append(dict(规则=name,日期=dt,**r.to_dict()))
        results.append(row)
        navs[name] = target.净值
        changed = target[COLS].diff().ne(0).any(axis=1)
        for dt,r in target[changed].iterrows():
            changes.append(dict(规则=name,日期=dt,**r.to_dict()))
        for _,_,dt,code,units,p,fee in logs:
            transactions.append(dict(规则=name,日期=dt,代码=code,份额=units,价格=p,费用=fee))
        active = target.风险倍数 < 1
        starts = active.index[active & ~active.shift(fill_value=False)]
        ends = active.index[~active & active.shift(fill_value=False)]
        for i,d in enumerate(starts):
            end = ends[i] if i<len(ends) else target.index[-1]
            sub = target.loc[d:end]
            benchmark = {"B2回撤降仓":"B2","风险平价加降仓":"风险平价","限仓加降仓":"风险平价限仓"}[name]
            reference = navs[benchmark]
            events.append(dict(规则=name,对照=benchmark,降仓日=d,结束日=end,已恢复=i<len(ends),
                最低风险倍数=sub.风险倍数.min(),区间收益=sub.净值.iloc[-1]/sub.净值.iloc[0]-1,
                未降仓对照收益=reference.loc[end]/reference.loc[d]-1))
    out = save(results,"results")
    assert abs(out.iloc[0].期末资产-450061.603865)<.01
    assert abs(out.iloc[1].期末资产-445356.8814)<.01
    save(holdings,"holdings")
    save(changes,"targets")
    save(transactions,"orders")
    save(events,"episodes")
    save(pd.DataFrame(navs).rename_axis("日期").reset_index(),"nav")
    print(out[["规则","期末资产","XIRR","最大回撤","年化波动率","交易笔数","费用","降仓天数","平均现金目标"]].round(5).to_string(index=False),flush=True)
    return navs


def rolling():
    dates = DATES[FIRST:]
    periods = [("前段",FIRST,CUT),("后段",CUT,None),
               ("2026重开",DATES.searchsorted("2026-01-01"),None)]
    for d in dates[~dates.to_period("M").duplicated()]:
        until = d.to_period("M")+24
        if until>dates[-1].to_period("M"):
            break
        periods.append(("滚动",DATES.get_loc(d),DATES.searchsorted(until.start_time)))
    assert len(periods)==36
    x = save([dict(区间=label,**run(k,a,b)) for label,a,b in periods for k in MODES],"windows")
    rows = []
    subsets = {k:g.set_index("开始") for k,g in x[x.区间=="滚动"].groupby("规则")}
    for k,g in subsets.items():
        for ref in ("B2","均衡A","风险平价"):
            r = subsets[ref]
            delta = g.XIRR-r.XIRR
            dd = g.最大回撤-r.最大回撤
            rows.append(dict(对照=ref,规则=k,年化胜=(delta>1e-8).sum(),回撤胜=(dd>1e-8).sum(),
                             同时胜=((delta>1e-8)&(dd>1e-8)).sum(),年化差中位=delta.median(),
                             最低年化=g.XIRR.min(),最深回撤=g.最大回撤.min(),
                             回撤超10=(g.最大回撤<-.1).sum(),回撤超8=(g.最大回撤<-.08).sum()))
    save(rows,"rolling")
    # 同一窗口与同一配置只改变黄金减仓规则，正差代表加上卖点后有改善。
    gold_rows = []
    for name in ("B2","风险平价","风险平价限仓","限仓季度更新"):
        for label,a,b in periods:
            if label!="滚动":
                continue
            with_exit = subsets[name].loc[DATES[a]]
            without = run(name,a,b,omit="黄金")
            gold_rows.append(dict(规则=name,开始=DATES[a],结束=with_exit.结束,
                                  年化差=with_exit.XIRR-without["XIRR"],
                                  回撤差=with_exit.最大回撤-without["最大回撤"],
                                  资产差=with_exit.期末资产-without["期末资产"]))
    save(gold_rows,"gold_windows")


def variations():
    scenarios = {"主情景":{}, "去掉黄金卖点":{"omit":"黄金"},
                 "去掉溢价规则":{"omit":"纳指"}, "去掉AI估值":{"omit":"AI"}, "零息":{"rate":0.}, "双倍成本":{"multiplier":2.},
                 "不做单品减仓":{"exits":False}, "不做单品减仓且零息":{"exits":False,"rate":0.}}
    save([dict(情景=label,**run(k,**opts)) for k in MODES
          for label,opts in scenarios.items()],"stress")
    # 120 日窗口另加三日延迟时，首个可用的季度更新在 2022-10-10。
    start = DATES.searchsorted("2022-10-01")
    trials = []
    for k in ["波动率倒数","风险平价","趋势切换","风险平价加降仓","风险平价限仓"]:
        for look in (20,40,60,90,120):
            for freq in ("M","Q"):
                for lag in (0,1,3):
                    trials.append(dict(窗口=look,更新=freq,额外延迟=lag,
                                       **run(k,start,look=look,freq=freq,lag=lag)))
    for k in ("B2","均衡A","稳健B","进取"):
        trials.append(dict(窗口=0,更新="固定",额外延迟=0,**run(k,start)))
    save(trials,"sensitivity")
    variants = []
    for k in ("B2回撤降仓","风险平价加降仓"):
        for step in (.10,.20,.30):
            for offset in (-.01,0.,.01):
                variants.append(dict(每档减仓=step,阈值平移=offset,**run(k,step=step,offset=offset)))
    save(variants,"brake")
    rows = []
    for ceiling in (None,.4,.45,.5):
        for blend in (0.,.25,.5,1.):
            rows.append(dict(单品上限=ceiling,协方差收缩=blend,
                             **run("风险平价",cap=ceiling,shrink=blend)))
    save(rows,"caps")
    # 单独比较回看长度与频率，保留 2022 年二季度早期下跌。
    save([dict(窗口=look,更新=freq,**run(k,look=look,freq=freq))
          for k in ["波动率倒数","风险平价","趋势切换","风险平价加降仓","风险平价限仓"]
          for look in (20,40,60) for freq in ("M","Q")],"early")


def diagnostics(navs):
    rows, comparison = [], []
    for method, name in [("inv","波动率倒数"),("erc","风险平价"),("trend","趋势切换")]:
        raw = path(method).iloc[FIRST:]
        for year,part in raw.groupby(raw.index.year):
            rows.append(dict(规则=name,年份=year,**dict(zip(COLS,part.mean())),
                             最高单品权重=part.max().max()))
        anchor = raw.loc[raw.index<DATES[CUT]].mean()
        fixed = pd.DataFrame(np.tile(anchor,(len(DATES),1)),index=DATES,columns=CODES)
        for label,override in [("动态",None),("固定前段均值",fixed)]:
            comparison.append(dict(配置=label,**dict(zip(COLS,anchor)),**run(name,CUT,override=override)))
    save(rows,"base_weights")
    save(comparison,"frozen")
    # 以 B2 最大回撤谷底及 2022 年跌势为统一比较点，按当时净值计算后续 60 日涨幅。
    rows = []
    baseline = navs["B2"]
    dd = baseline/baseline.cummax().clip(lower=1.)-1
    for year in [2022,2023,2024,2025,2026]:
        bottom = dd.loc[str(year)].idxmin()
        idx = baseline.index.get_loc(bottom)
        end = baseline.index[min(idx+60,len(baseline)-1)]
        for k,v in navs.items():
            rows.append(dict(规则=k,基准年内最深日=bottom,结束日=end,交易日数=baseline.index.get_loc(end)-idx,
                             期间收益=v.loc[end]/v.loc[bottom]-1))
    save(rows,"rebounds")
    # 对照不使用上一轮筛选的攻守配置，仅调整原 B2 的投入比例。
    save([dict(区间=label,规则类型=kind,**run("趋势切换",a,b,method=method))
          for label,a,b in [("全程",FIRST,None),("前段",FIRST,CUT),("后段",CUT,None)]
          for kind,method in [("三套权重","trend"),("仅改变B2比例","breadth")]],"trend")


if __name__=="__main__":
    navs = full()
    rolling()
    variations()
    diagnostics(navs)
