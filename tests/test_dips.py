"""回撤加仓必须使用前一日净值、真实可用现金和同资金对照。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/dips"))
import dips as d
import shock


def test_trigger_is_latched_until_recovery():
    tr = d.Trigger("分档")
    nav = [1,.95,.97,.95,.92,.94,.90,.93,1,.88]
    assert [tr.step(i,p)[1] for i,p in enumerate(nav)]==[0,1,1,1,2,2,3,3,0,3]
    assert tr.cycle==2


def test_staggered_counts_trade_days_and_rebound_uses_running_low():
    tr = d.Trigger("分时",interval=5)
    assert [tr.step(i,.93)[1] for i in range(11)]==[1]*5+[2]*5+[3]
    assert tr.step(11,1.)[1]==0
    tr = d.Trigger("反弹")
    assert [tr.step(i,p)[1] for i,p in enumerate([.95,.91,.92,.93,.92,1.])]==[0,0,0,3,3,0]


@pytest.mark.parametrize("source,rule,level,fast",[
    ("固定","固定",.1,True),("双信号","双信号",.2,False),("红利余款","原组合",.2,True)])
def test_same_orders_without_dip(source,rule,level,fast):
    _,base,orders = d.c.run(rule,level,fast=fast,detail=True)
    _,t,o = d.run(source,"不加仓",detail=True)
    pd.testing.assert_frame_equal(o,orders)
    np.testing.assert_allclose(t.净值,base.净值)


@pytest.mark.parametrize("source",d.SOURCES)
@pytest.mark.parametrize("method",["立即","分档","分时","反弹"])
def test_actual_buys_and_daily_ledger(source,method):
    _,t,o = d.run(source,method,detail=True)
    assert (o.份额%100==0).all()
    assert t.现金元.min()>=-1e-6
    assert t.额外目标.max()<=.10+1e-10
    assert (t.目标红利低波<=.35+1e-10).all()
    assert not (t.loc[o.loc[(o.代码=="513100")&(o.份额>0),"日期"],"纳指停买"]).any()
    units = o.pivot_table(index="日期",columns="代码",values="份额",aggfunc="sum")
    units = units.reindex(index=t.index,columns=d.b.dyn.CODES).fillna(0).cumsum()
    assert (units>=0).all().all()
    gross = o.份额*o.价格+o.费用
    flow = t.入金元-gross.groupby(o.日期).sum().reindex(t.index,fill_value=0.)
    growth = 1.02**((t.index-t.index[0]).days.to_numpy()/365.2425)
    cash = (flow/growth).cumsum()*growth
    np.testing.assert_allclose(cash,t.现金元,atol=1e-6)
    np.testing.assert_allclose((units*d.b.dyn.PRICE.loc[t.index]).sum(axis=1)+cash,t.资产)
    for day,row in t[t.档数变化>0].iterrows():
        k = d.D.get_loc(day)
        if d.c.MONTH[k]:
            continue
        cost = gross[(o.日期==day)&(o.份额>0)].sum()
        previous = t.loc[d.D[k-1]]
        before = previous.资产+previous.现金元*(1.02**((day-previous.name).days/365.2425)-1)
        assert cost <= before*.10*row.档数变化/3+1e-6
        if cost>0:
            assert row.现金元>=before*row.目标现金-1e-6


def test_signal_lag_and_truncation():
    _,t,o = d.run("红利余款","分时",detail=True)
    a = t.loc["2026-02-03"]
    assert a.前日回撤幅度==pytest.approx(-t.loc["2026-02-02","回撤"])
    assert a.已释放档数==1
    stop = d.D.searchsorted("2026-02-12")
    _,early,logs = d.run("红利余款","分时",stop=stop,detail=True)
    pd.testing.assert_frame_equal(early,t.loc[:early.index[-1]])
    pd.testing.assert_frame_equal(logs,o[o.日期<=early.index[-1]])


def test_stress_is_separate_and_no_contamination():
    prices = d.b.PRICE["511010"]
    x = shock.scenarios()
    assert d.b.PRICE["511010"] is prices
    down = x[x.情景=="持续下跌"].set_index("方式")
    assert down.at["分档","最大释放档"]==3
    assert down.at["反弹","期间买入额"]==0
    assert down.at["立即","期间收益"]<down.at["不加仓","期间收益"]
    saved = pd.read_csv(d.ROOT/"synthetic.csv")
    np.testing.assert_allclose(x.期间收益,saved.期间收益,atol=1e-8)


def test_windows_have_correct_reference():
    x = pd.read_csv(d.ROOT/"windows.csv")
    assert (x.groupby(["来源","方式"]).size()==33).all()
    assert x.最深信号档.max()<3
    w = x[x.来源=="红利余款"].pivot(index="开始",columns="方式",values="XIRR")
    gap = w.分时-w.不加仓
    assert ((gap>1e-8).sum(),(gap.abs()<=1e-8).sum(),(gap< -1e-8).sum())==(14,11,8)
