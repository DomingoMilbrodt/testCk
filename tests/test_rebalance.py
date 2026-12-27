"""偏离阈值在成交前判定，风险信号不得被延迟。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/rebalance"))
from bands import b, Policy, SWITCH, ROOT, run


@pytest.mark.parametrize("fund",["现金","10年"])
def test_prior_bond_results_reproduced(fund):
    saved = pd.read_csv(b.ROOT/"results.csv")
    baseline = saved[saved.方案=="红利35%超额"+fund].iloc[0]
    r = run(fund)
    for key in ("期末资产","XIRR","费用","笔数","最大回撤"):
        assert r[key] == pytest.approx(baseline[key],rel=1e-8)


def test_band_and_topup_are_per_asset():
    g = np.array([.2,.15,.3,.25,.1])
    gap = np.array([.049,.05,-.05,-.049,0])
    args = (b.FIRST,False,True,False,gap,g)
    sell,buy = Policy("M",.05).masks(*args)
    assert sell.tolist()==buy.tolist()==[False,True,True,False,False]
    sell,buy = Policy("M",.05,True).masks(*args)
    assert buy.all() and sell.tolist()==[False,True,True,False,False]
    sell,buy = Policy("Q",.05).masks(*args)
    assert not sell.any() and not buy.any()
    sell,buy = Policy("M",.08,True,False,True).masks(
        b.FIRST,False,True,False,np.array([0,-.02,-.01,0,-.02]),np.array([.1,.2,.35,.2,0.]))
    assert sell.tolist()==[False,True,True,False,True]


@pytest.mark.parametrize("freq,band",[("W",.03),("Q",-.01),("M",np.nan),("Q",.50)])
def test_bad_params(freq,band):
    with pytest.raises(ValueError):
        Policy(freq,band)


@pytest.mark.parametrize("freq",["M","Q"])
def test_premium_and_pe_override(freq):
    p = Policy(freq,.08)
    for k in np.flatnonzero(SWITCH.any(axis=1)):
        sell,buy = p.masks(k,False,False,False,np.zeros(5),np.zeros(5))
        np.testing.assert_array_equal(sell,SWITCH[k])
        np.testing.assert_array_equal(buy,SWITCH[k])
    _,t,orders = run("10年",p,detail=True)
    on = t.纳指停买.idxmax()
    assert (orders[(orders.日期==on)&(orders.代码=="513100")].份额<0).any()
    buys = orders[(orders.代码=="513100")&(orders.份额>0)]
    assert not t.loc[buys.日期,"纳指停买"].any()


@pytest.mark.parametrize("freq",["M","Q"])
def test_audit_every_strict_trade(freq):
    # 从前收盘、历史订单和当日入金还原下单前仓位，独立判断是否触发。
    r,t,o = run("现金",Policy(freq,.05),detail=True)
    codes = b.dyn.CODES
    quantity = o.pivot_table(index="日期",columns="代码",values="份额",aggfunc="sum")
    quantity = quantity.reindex(index=t.index,columns=codes).fillna(0).cumsum()
    value = (quantity*b.dyn.PRICE.loc[t.index]).sum(axis=1)+t.现金元
    np.testing.assert_allclose(value,t.资产)
    for order in o.itertuples():
        d = order.日期
        j = codes.index(order.代码)
        if d==t.index[0] or SWITCH[b.DATES.get_loc(d),j]:
            continue
        prev = t.index[t.index.get_loc(d)-1]
        assert prev.to_period(freq)!=d.to_period(freq)
        cash = t.at[prev,"现金元"]*1.02**((d-prev).days/365.2425)+t.at[d,"入金元"]
        prior = value.loc[prev]-t.at[prev,"现金元"]+cash
        delta = t.at[d,"目标"+b.NAMES[j]] - quantity.at[prev,order.代码]*b.dyn.PRICE.at[prev,order.代码]/prior
        assert np.sign(order.份额)*delta >= .05-1e-10


def test_quarterly_goals_and_cutoff():
    policy = Policy("Q",.05,True,False,True)
    _,early,orders = run("10年",policy,stop=b.CUT,detail=True)
    _,full,all_orders = run("10年",policy,detail=True)
    pd.testing.assert_frame_equal(early,full.loc[:early.index[-1]])
    pd.testing.assert_frame_equal(orders,all_orders[all_orders.日期<=early.index[-1]])
    assert (full.目标黄金.groupby(full.index.to_period("Q")).nunique()==1).all()
    assert (full.入金元>0).sum()==57


def test_rolling_pairing_and_limits():
    windows = pd.read_csv(ROOT/"windows.csv")
    assert not windows.duplicated(["开始","防守","规则"]).any()
    assert (windows.groupby(["规则","防守"]).size()==33).all()
    w = windows[windows.防守=="现金"].pivot(index="开始",columns="规则",values="XIRR")
    assert (w["月5补全限"]>w["原规则"]+1e-8).sum()==14
    r,t,orders = run("现金",Policy("M",.05,True,False,True),detail=True)
    assert r["期末资产"]==pytest.approx(502413.21025,abs=.01)
    assert r["笔数"]==136 and r["交易日数"]==58
    assert r["超40天数"]==0
