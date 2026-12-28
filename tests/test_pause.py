"""暂停条件只读当时行情，账本与上轮独立回放匹配。"""
from collections import Counter
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]/"research/pause"
sys.path.insert(0,str(HERE))
import pause as p
from shuffle import permute


def read(name):
    return pd.read_csv(HERE/"results"/(name+".csv"))


def test_inclusion_cooldown_and_no_future():
    dates = pd.bdate_range("2024-01-01",periods=24).strftime("%Y-%m-%d").tolist()
    a = dict(date_to_idx={d:i for i,d in enumerate(dates)},ac=np.arange(30.,6.,-1),
             is_zt_close=[False]*24,raw_close=[10.]*24,limit_down=[9.]*24)
    events = [(SimpleNamespace(symbol=str(i),trigger_date=dates[0]),a,0) for i in range(20)]
    events.append(events[0])
    inp = p.j.bt.WaveInputs(dates[3:],{},None,events,{},None,{},None,dates,pd.Series(1.,index=dates))
    g = p.conditions(inp)
    assert g.下跌.tolist()==[0]+[20]*20+[0]*3
    assert g.普跌[:3].tolist()==[True,True,False]
    a["ac"][12:] = 100.
    pd.testing.assert_frame_equal(g.iloc[:12],p.conditions(inp).iloc[:12])
    del a["date_to_idx"][dates[13]]
    assert p.conditions(inp).members.iloc[13:15].eq(0).all()


def test_repeated_stop_resets_timer():
    stop = pd.Series([False,True,False,True,False,False,False])
    assert p.allow_after_pause(stop).tolist()==[True,False,False,False,False,False,True]


def test_shuffle_preserves_calendar_year_quota():
    days = pd.bdate_range("2023-12-01",periods=60).strftime("%Y-%m-%d").tolist()
    block = set(days[::4])
    draws = permute(days,block,random.Random(2021))
    assert draws.issubset(days) and draws!=block
    assert Counter(d[:4] for d in draws)==Counter(d[:4] for d in block)


def test_gate_ledgers():
    s = read("summary")
    keys = ["样本","策略","规则"]
    c = read("changes")
    assert (pd.to_datetime(c.信号日)<pd.to_datetime(c.买入日)).all()
    assert not c.duplicated(keys+["买入日","代码"]).any()
    actual = c.groupby(keys).差额.sum().reindex(s.set_index(keys).index,fill_value=0)
    np.testing.assert_allclose(actual,s.对基准,atol=.001)
    np.testing.assert_allclose(s.避开亏损-s.错过盈利+s.其余影响,s.对基准,atol=.001)
    check = read("shuffle").merge(s[s.策略==p.BASE],on=["样本","规则"],validate="1:1")
    assert len(check)==9
    np.testing.assert_allclose(check.增益,check.对基准,atol=.001)
    assert (check.领先_x+check.持平_x<=check.抽取).all()


def test_budget_stress_and_old_accounts():
    w = read("windows").query("费用==1 and 规则=='基准'")
    matched = pd.read_csv(HERE.parent/"boards/results/matched_windows.csv").query("广度==4")
    for era,group in w.groupby("样本"):
        assert len(group)==2*(11 if era=="早期六段" else 26)
        if era=="近期原池":
            prev = pd.read_csv(HERE.parent/"boards/results/windows.csv").query("费用==1")
        else:
            prev = matched[matched.样本==era[:2]]
        for row in group.itertuples():
            m = prev[(prev.方案==row.策略)&(prev.区间==row.区间)&(prev.起点==row.开始)]
            assert abs(m.资产.item()-row.资产)<.001
    d = read("budgets")
    assert len(d)==(11+26+26)*8
    assert (d.同跌35<=d.压力回撤).all() and (d.压力回撤<=d.回撤).all()
    a = w[w.策略==p.BASE].merge(d.query("基金预算==30 and 热点预算==5"),
                               on=["样本","区间","开始"],validate="1:1")
    np.testing.assert_allclose(a.压力回撤_x,a.压力回撤_y)
    np.testing.assert_allclose(a.对ETF,a.对等额ETF,atol=.001)
