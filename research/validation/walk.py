"""按时间滚动选择风险平价参数，测试账户全程连续。"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"dips"))
import dips
from bands import Policy

b = dips.b
D, FIRST = b.DATES, b.FIRST
TEST = int(D.searchsorted("2024-04-01"))
PRE = pd.read_csv(ROOT.parent/"dynamic/prehistory.csv",index_col=0,parse_dates=[0])
overlap = PRE.index.intersection(D)
assert len(overlap)==5 and PRE.loc[overlap].equals(b.dyn.PRICE.loc[overlap])
PRICES = pd.concat([PRE.loc[PRE.index<D[0]],b.dyn.PRICE])
assert PRICES.index.is_monotonic_increasing and PRICES.index.is_unique
AXES = ((40,60,80),(30,35,40),(3,5,8))
SWEEP = ("追收益","邻近中位")
NAMES = ("原规则","倒波动率","固定B2",*SWEEP)


@dataclass(frozen=True,order=True)
class Config:
    look: int = 60
    cap: int = 35
    band: int = 5
    method: str = "erc"

    @property
    def key(self):
        return f"{self.look}/{self.cap}/{self.band}"

    @property
    def position(self):
        return np.array([axis.index(v) for axis,v in zip(AXES,(self.look,self.cap,self.band))])


CORE = Config()
GRID = tuple(Config(*values) for values in product(*AXES))
BENCH = dict(zip(NAMES[:3],[CORE,Config(method="inv"),Config(method="B2")]))


def risk_weights(prices,method,look,lag=0):
    """原四只上限为 50/20/50/50%，随后单独截留红利超额。"""
    raw = b.dyn.schedule(prices,method,look=look,lag=lag)
    active = raw.dropna().drop_duplicates()
    lookup = {tuple(x):b.dyn.apply_caps(x,[.5,.2,.5,.5]) for x in active.to_numpy()}
    return pd.DataFrame([lookup.get(tuple(x),x) for x in raw.to_numpy()],
                        index=raw.index,columns=raw.columns)


@lru_cache(None)
def weights(method,look,lag):
    return risk_weights(PRICES,method,look,lag).loc[D].to_numpy()


@lru_cache(None)
def targets(cfg,lag=0):
    w = np.zeros((len(D),5))
    w[:,:4] = weights(cfg.method,cfg.look,lag)
    w[:,2] = np.minimum(w[:,2],cfg.cap/100.)
    w[:,:2] *= b.SIGNALS[b.dyn.CODES[:2]].to_numpy()
    assert np.isfinite(w[FIRST:]).all()
    return w


class Trading:
    freq = "M"

    def __init__(self,plan):
        self.starts = tuple(sorted(plan))
        self.rules = [(Policy(band=plan[k].band/100.,topup=True),
                       np.array([.50,.20,plan[k].cap/100.,.50])) for k in self.starts]

    def masks(self,k,first,month,quarter,delta,goal):
        pos = np.searchsorted(self.starts,k,side="right")-1
        if pos<0:
            raise ValueError("账户开始日缺少参数")
        rule,caps = self.rules[pos]
        sell,buy = rule.masks(k,first,month,quarter,delta,goal)
        if month:
            sell[:4] |= goal[:4]-delta[:4]>caps+1e-12
        return sell,buy


def account(choice,start=TEST,stop=None,*,lag=0,detail=False,**kwargs):
    """选择表键为执行日起始下标，参数更新不重置现金、持仓或高点。"""
    plan = {start:choice} if isinstance(choice,Config) else choice
    if not plan or min(plan)>start:
        raise ValueError("选择表未覆盖起点")
    path = np.full((len(D),5),np.nan)
    starts = sorted(plan)
    for k,z in zip(starts,starts[1:]+[len(D)]):
        path[k:z] = targets(plan[k],lag)[k:z]
    result = b.simulate("超额",.35,0.,"现金",start=start,stop=stop,policy=Trading(plan),
                        target_path=path,detail=detail,**kwargs)
    # 通用引擎的固定 35% 标签和超限计数不适用于按季变化的上限。
    stats = result[0] if detail else result
    end = stop or len(D)
    active = [k for k,z in zip(starts,starts[1:]+[len(D)]) if k<end and z>start]
    stats["方案"] = plan[active[0]].key if len(active)==1 else "按季切换"
    stats["红利上限"] = plan[active[0]].cap/100. if len(active)==1 else None
    stats.pop("超上限天数")
    return result


def folds(start=TEST,months=24,stride=3):
    dt = D[start].to_period("M")
    while dt<=D[-1].to_period("M"):
        a = int(D.searchsorted((dt-months).start_time))
        k = int(D.searchsorted(dt.start_time))
        z = int(D.searchsorted((dt+stride).start_time))
        if a<FIRST or not a<k<z:
            raise ValueError("训练期超出数据范围")
        yield a,k,z
        dt += stride


def select(training):
    """相邻参数仅改变一个维度一格。并列时优先靠近中心，再按数值排序。"""
    if set(training)!=set(GRID):
        raise ValueError("参数网格不完整")
    def distance(p,q):
        return int(np.abs(p.position-q.position).sum())
    returns = {p:training[p]["XIRR"] for p in GRID}
    adjusted = {p:returns[p]+training[p]["最大回撤"] for p in GRID}
    local = {p:float(np.median([adjusted[q] for q in GRID if distance(p,q)<=1])) for p in GRID}
    def best(scores):
        return min(GRID,key=lambda p:(-scores[p],distance(p,CORE),p))
    return {SWEEP[0]:best(returns),SWEEP[1]:best(local)},local


def fit(a,k,**kwargs):
    return {p:account(p,a,k,**kwargs) for p in GRID}


def walk(start=TEST,months=24,stride=3,**kwargs):
    plans = {name:{} for name in SWEEP}
    rows,candidates = [],[]
    for a,k,z in folds(start,months,stride):
        training = fit(a,k,**kwargs)
        selected,local = select(training)
        for name,p in selected.items():
            plans[name][k] = p
        period = dict(训练开始=D[a],训练结束=D[k-1],执行日=D[k],测试结束=D[z-1])
        rows.append(dict(**period,**{n:p.key for n,p in selected.items()}))
        for p,r in training.items():
            candidates.append(dict(**period,参数=p.key,训练年化=r["XIRR"],训练回撤=r["最大回撤"],
                                   邻近得分=local[p]))
    return plans,pd.DataFrame(rows),pd.DataFrame(candidates)


def save(rows,name):
    x = pd.DataFrame(rows)
    x.to_csv(ROOT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")
    return x


def summary(name,r):
    fields = ["开始","结束","投入","期末资产","XIRR","最大回撤","谷底","年化波动","费用",
              "笔数","红利实际峰值","现金均值"]
    return dict(方案=name,**{k:r[k] for k in fields})


def extras(name,start,stop,**opts):
    if name=="双信号现金":
        return dips.c.run("双信号",.20,fast=False,start=start,stop=stop,detail=True,**opts)[1:]
    return dips.run("红利余款","分时",start=start,stop=stop,detail=True,**opts)[1:]


def run_all(plans,start=TEST,stop=None,**options):
    rows,tables,logs = [],{},{}
    for name,choice in {**BENCH,**plans}.items():
        r,t,o = account(choice,start,stop,detail=True,**options)
        rows.append(summary(name,r))
        tables[name],logs[name] = t,o
    if not options.get("lag",0):
        for name in ("双信号现金","回撤分批"):
            t,o = extras(name,start,stop,**options)
            r = dict(开始=t.index[0],结束=t.index[-1],投入=t.入金元.sum(),期末资产=t.资产.iloc[-1],
                     XIRR=b.dyn.study.xirr(t.index,t.入金元.to_numpy(),t.资产.iloc[-1]),
                     最大回撤=t.回撤.min(),谷底=t.回撤.idxmin(),年化波动=t.净值.pct_change().std()*np.sqrt(252),
                     费用=o.费用.sum(),笔数=len(o),红利实际峰值=t.实际红利低波.max(),现金均值=t.实际现金.mean())
            rows.append(summary(name,r))
            tables[name],logs[name] = t,o
    return pd.DataFrame(rows),tables,logs


def quarterly(tables,plans):
    rows = []
    for name,t in tables.items():
        ret = t.净值.pct_change()
        ret.iloc[0] = t.净值.iloc[0]-1
        for q,s in ret.groupby(ret.index.to_period("Q")):
            start = D.get_loc(s.index[0])
            cfg = plans[name][start].key if name in plans else ""
            nav = np.r_[1.,(1+s).cumprod()]
            rows.append(dict(方案=name,季度=str(q),开始=s.index[0],结束=s.index[-1],
                             参数=cfg,期间收益=nav[-1]-1,期内最大回撤=(nav/np.maximum.accumulate(nav)-1).min()))
    frame = pd.DataFrame(rows)
    ref = frame[frame.方案=="原规则"].set_index("季度").期间收益
    frame["较原规则"] = frame.期间收益-frame.季度.map(ref)
    return frame


if __name__=="__main__":
    plans,decisions,scores = walk()
    save(decisions,"decisions")
    save(scores,"scores")
    print(decisions.to_string(index=False),flush=True)
    results,tables,logs = run_all(plans)
    print(save(results,"results").round(5).to_string(index=False),flush=True)
    save(quarterly(tables,plans),"quarters")
    save(pd.DataFrame({name:t.净值 for name,t in tables.items()}).rename_axis("日期").reset_index(),"nav")
    save(pd.concat([o.assign(方案=name) for name,o in logs.items()]),"orders")
