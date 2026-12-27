"""连续二板的量价、行业先后次序与同行持续性。"""
import argparse
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fetch import ROOT, industries
sys.path.insert(0,str(ROOT/"research/selection"))
import selection as s

BASE = "双换手"
RULES = {
    BASE:lambda x:True,
    "二板缩量":lambda x:x.二比一<1,
    "二板放量":lambda x:x.二比一>=1,
    "剔除一字二板":lambda x:not x.一字二板,
    "二板开盘非涨停":lambda x:not x.二板开盘涨停,
    **{f"二板高开至少{n}%":(lambda x,n=n:x.二板跳空>=n/100-1e-10) for n in (2,3,4,5)},
    "回踩守首板":lambda x:x.守首板,
}
SECTOR = {
    "同行同日":lambda x:x.同日同行>0,
    "行业先发":lambda x:x.此前同行==0,
    "回踩有同行":lambda x:x.近期同行>0,
    "回踩两日活跃":lambda x:x.近期活跃日>=2,
    "先发且延续":lambda x:x.此前同行==0 and x.近期同行>0,
}


def asof(history,code,date,lag=0):
    """当日变更不参与当日判断，额外滞后用于检查行业变更影响。"""
    limit = date if not lag else (pd.Timestamp(date)-pd.Timedelta(days=lag)).date().isoformat()
    records = [r for r in history.get(code,()) if r[0]<limit]
    if not records:
        return None
    last = max(r[0] for r in records)
    keys = {r[1][:3] for r in records if r[0]==last and r[1].startswith("S")}
    return next(iter(keys)) if len(keys)==1 else None


def sector_counts(t, dates, pos, events, history, lag=0):
    u, k = pos[t.trigger_date],pos[t.signal_date]
    # 先发用二板当时的行业，回踩延续用信号当时的行业，最近三日剔除触发日及更早事件。
    def count(start, stop, day):
        sector = asof(history,t.symbol,day,lag)
        if sector is None:
            return -1,-1,0
        missing = 0
        peers, active = set(),set()
        for d in dates[max(0,start):stop]:
            for sym in events.get(d,()):
                if sym==t.symbol:
                    continue
                sec = asof(history,sym,d,lag)
                missing += sec is None
                if sec==sector:
                    peers.add(sym)
                    active.add(d)
        return len(peers),len(active),missing
    prior,_,m1 = count(u-3,u,t.trigger_date)
    same,_,m2 = count(u,u+1,t.trigger_date)
    recent,n,m3 = count(max(u+1,k-2),k+1,t.signal_date)
    return dict(此前同行=prior,同日同行=same,近期同行=recent,近期活跃日=n,同行缺分类=m1+m2+m3)


def price_fields(t, a):
    u = a["date_to_idx"][t.trigger_date]
    k = a["date_to_idx"][t.signal_date]
    if u<1 or not a["is_zt_close"][u-1] or a["vol"][u-1]<=0:
        raise ValueError("首板或成交量缺失")
    return dict(首板日=a["dates"][u-1], 二比一=a["vol"][u]/a["vol"][u-1],
                二板跳空=a["raw_open"][u]/a["reference"][u]-1,
                一字二板=bool(np.isclose(a["ah"][u],a["al"][u],atol=1e-7,rtol=0)),
                二板开盘涨停=a["raw_open"][u]>=a["limit_up"][u]-1e-8,
                守首板=a["ac"][k]>=a["ac"][u-1]-1e-8)


def annotate(inp, pool, folder):
    history = {}
    for symbol in industries():
        path = folder/(symbol+".gz")
        if path.exists():
            history[symbol] = json.loads(gzip.decompress(path.read_bytes()))
    events = defaultdict(set)
    for ev,_,_ in inp.valid_events:
        if ev.gap_days==1:
            events[ev.trigger_date].add(ev.symbol)
    dates = inp.sessions
    pos = {d:i for i,d in enumerate(dates)}
    rows = []
    for t in pool:
        x = sector_counts(t, dates, pos, events, history)
        lagged = sector_counts(t, dates, pos, events, history,30)
        rows.append(dict(代码=t.symbol,二板日=t.trigger_date,回踩日=t.signal_date,
                         **price_fields(t,inp.arrays[t.symbol]),**x,
                         滞后此前=lagged["此前同行"],滞后近期=lagged["近期同行"]))
    return pd.DataFrame(rows)


def build(pool, data):
    if len(pool)!=len(data):
        raise ValueError("样本不一致")
    pairs = list(zip(pool,data.itertuples()))
    if any((t.symbol,t.trigger_date,t.signal_date)!=(x.代码,x.二板日,x.回踩日) for t,x in pairs):
        raise ValueError("样本顺序不一致")
    result = {key:[t for t,x in pairs if flag(x)] for key,flag in RULES.items()}
    # 行业资料缺失的目标股按基准放行，避免因数据覆盖恰好排除退市股。
    result.update({key:[t for t,x in pairs if min(x.此前同行,x.近期同行)<0 or flag(x)]
                   for key,flag in SECTOR.items()})
    result["缩量优先"] = [replace(t,rank_score=x.二比一) for t,x in pairs]
    result["同行优先"] = [replace(t,rank_score=t.rank_score-100*max(0,x.近期同行)) for t,x in pairs]
    result["先发且延续滞后30天"] = [t for t,x in pairs if min(x.滞后此前,x.滞后近期)<0 or (x.滞后此前==0 and x.滞后近期>0)]
    result["先发且延续完整记录"] = [t for t,x in pairs if x.此前同行==0 and x.近期同行>0 and x.同行缺分类==0]
    return result


def baseline():
    inp = s.j.load_inputs()
    raw = inp.candidates("连续二板",s.j.bt.signal_ma10_shrink_lowbuy,"fixed_tp30",
                         min_breadth=4,use_hs_ma20=True,sl=-.10,take_profit=.25,consecutive=True)
    f = s.features(inp,raw)
    pool = [t for t,x in zip(raw,f.itertuples()) if x.启动换手<=10 and x.回踩换手<=3]
    return inp,pool


def run(out,capital,monthly,source):
    out.mkdir(parents=True,exist_ok=True)
    inp,pool = baseline()
    if source:
        d = annotate(inp,pool,source)
    else:
        d = pd.read_csv(Path(__file__).parent/"results/flags.csv")
    d.to_csv(out/"flags.csv",index=False,encoding="utf-8-sig")
    books = build(pool,d)
    replay,hot,_ = s.j.accounts(inp,books,capital,monthly)
    rows, ledger = [], []
    for tag,i,z in [("前段",0,s.CUT),*s.j.windows()]:
        for cost in (1,2):
            ref,_ = replay(i,z,.35,0.,cost=cost)
            base,_ = replay(i,z,.30,.05,g=BASE,cost=cost)
            for name in books:
                r, daily = replay(i,z,.30,.05,g=name,cost=cost)
                account = hot(i,z,.05,5,.20,name,cost)
                trades = account["fills"]
                pnl = [s.trade_pnl(t,inp.arrays[t.symbol]) for t in trades]
                gain = daily.热点账户.iloc[-1]-.05*r["投入"]
                if abs(sum(pnl)-gain)>.001:
                    raise ArithmeticError("逐笔对账异常")
                if tag=="全程" and cost==1:
                    for t,v in zip(trades,pnl):
                        ledger.append(dict(方案=name,代码=t.symbol,名称=t.name,信号日=t.signal_date,买入=t.entry_date,
                                           卖出=t.exit_date,成本=t.allocation,损益=v,退出=t.exit_reason))
                rows.append(dict(区间=tag,方案=name,起点=r["开始"],终点=r["结束"],费用=cost,
                                 买入=len(trades),旧价持仓=r["旧价持仓"],热点净赚=gain,资产=r["资产"],
                                 对ETF=r["资产"]-ref["资产"],对双换手=r["资产"]-base["资产"],
                                 年化=r["资金年化"],最大回撤=r["最大回撤"],同跌25=r["同跌25"]))
    w = s.save(out,rows,"windows")
    s.save(out,ledger,"fills")
    result = []
    for name, group in w.groupby("方案",sort=False):
        a = group[group.费用==1]
        r = a[a.区间=="滚动"]
        b = group[group.费用==2]
        full = a[a.区间=="全程"].iloc[0]
        result.append(dict(方案=name,候选=len(books[name]),买入=full.买入,资产=full.资产,
                           对ETF=full.对ETF,对双换手=full.对双换手,双倍对ETF=b.loc[b.区间=="全程","对ETF"].item(),
                           前段对双换手=a.loc[a.区间=="前段","对双换手"].item(),
                           后段对双换手=a.loc[a.区间=="后段","对双换手"].item(),
                           胜ETF=(r.对ETF>0).sum(),胜双换手=(r.对双换手>0).sum(),
                           双倍胜双换手=(b.loc[b.区间=="滚动","对双换手"]>0).sum(),
                           中位差额=r.对双换手.median(),年化=full.年化,最大回撤=full.最大回撤,同跌25=full.同跌25))
    print(s.save(out,result,"summary").round(4).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,help="可选，使用原始行业记录重新构造标志")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capital",type=float,default=1000000)
    p.add_argument("--monthly",type=float,default=0)
    args = p.parse_args()
    run(args.out,args.capital,args.monthly,args.source)
