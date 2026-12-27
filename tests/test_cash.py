"""动态现金不重复减仓，溢价资金去向不影响停买前的订单。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/cash"))
import cash as c
from bands import run as band_run


def test_prior_candidate_exact():
    _,base,orders = band_run("现金",c.POLICY,detail=True)
    r,t,o = c.run(detail=True)
    assert r["期末资产"]==pytest.approx(502413.21025,abs=.01)
    pd.testing.assert_frame_equal(o,orders)
    pd.testing.assert_frame_equal(t[base.columns.drop("组合偏离")],base.drop(columns="组合偏离"))


def test_first_day_inputs_never_include_the_close():
    p = c.b.dyn.PRICE.copy()
    pe = c.b.dyn.study.signals(assets="NA")
    before = c.indicators(p,pe)
    day = c.D[c.CUT]
    p.loc[day:,"513100"] *= 3
    after = c.indicators(p,pe)
    pd.testing.assert_frame_equal(before.loc[:day],after.loc[:day])
    assert before.loc[day,"年化波动"] == pytest.approx(
        c.b.dyn.PRICE.iloc[c.CUT-21:c.CUT,:3].pct_change().dropna().mean(axis=1).std()*252**.5)


@pytest.mark.parametrize("rule",c.RULES)
def test_floor_is_not_added_to_existing_cash(rule):
    goal,floor,scale,raw = c.allocation(rule,.20,"现金",60,.20)
    sl = slice(c.FIRST,None)
    expected = np.maximum(1-raw[sl].sum(axis=1),floor[sl])
    np.testing.assert_allclose(1-goal[sl].sum(axis=1),expected,atol=1e-12)
    assert np.all(goal[sl]<=raw[sl]+1e-12)
    assert np.all((0 < scale[sl]) & (scale[sl]<=1))
    assert goal[-1,0]==c.BASE[-1,0]


@pytest.mark.parametrize("park",c.PARK.keys())
def test_premium_boundaries(park):
    r,t,o = c.run(park=park,detail=True)
    _,base,original = c.run(detail=True)
    day = c.D[c.START]
    pd.testing.assert_frame_equal(t.loc[:c.D[c.START-1]],base.loc[:c.D[c.START-1]])
    pd.testing.assert_frame_equal(o[o.日期<day],original[original.日期<day])
    assert t.loc[day:,"纳指停买"].all()
    assert not ((o.日期>=day)&(o.代码=="513100")&(o.份额>0)).any()
    assert t.目标红利低波.max()<=.35+1e-10 and t.目标AI.max()<=.2+1e-10
    if park=="红利":
        pd.testing.assert_frame_equal(o,original)
    if park=="AI":
        assert (t.loc[day:"2026-10-31","目标AI"]==base.loc[day:"2026-10-31","目标AI"]).all()
        assert t.目标AI.iloc[-1]>base.目标AI.iloc[-1]


def test_early_recovery_removes_allocation():
    raw = np.array([[.10,.05,.3,.2,0.],[.20,.05,.3,.2,0.]])
    blocked = np.array([True,False])
    np.testing.assert_allclose(c.route(raw,blocked,blocked,"10年")[:,4],[.1,0.])
    np.testing.assert_array_equal(c.route(raw,blocked,blocked,"AI"),raw)


def test_bond_dividend_is_booked_once():
    _,t,o = c.run(park="10年",detail=True)
    trades = o[o.代码=="511260"]
    assert trades.份额.tolist()==[300]
    assert t.loc["2026-12-22","应收元"]==pytest.approx(300*2.0381)
    assert t.应收元.iloc[-1]==0
    flow = t.入金元-(o.份额*o.价格+o.费用).groupby(o.日期).sum().reindex(t.index,fill_value=0)
    for ex,(pay,per) in c.b.DIV["511260"].items():
        flow.at[pay] += trades.loc[trades.日期<ex,"份额"].sum()*per
    growth = 1.02**((t.index-t.index[0]).days.to_numpy()/365.2425)
    np.testing.assert_allclose(t.现金元,(flow/growth).cumsum()*growth,atol=1e-6)


def test_bad_path_rejected():
    bad = c.BASE.copy()
    bad[c.FIRST,4]=.25
    with pytest.raises(ValueError):
        c.b.simulate(target_path=bad)
    with pytest.raises(ValueError):
        c.run("固定",np.nan)


def test_window_pairing_and_matched_target():
    m = pd.read_csv(c.ROOT/"matched.csv")
    rows = m[m.区间=="全程事后匹配"]
    np.testing.assert_allclose(rows.动态平均目标,rows.对照平均目标)
    for suffix in ("","_slow"):
        w = pd.read_csv(c.ROOT/f"windows{suffix}.csv")
        assert (w.groupby(["规则","门槛"]).size()==33).all()
        assert not w.duplicated(["规则","门槛","开始"]).any()
        assert w.结束.max()=="2026-11-30"


@pytest.mark.parametrize("fast,suffix",[(True,""),(False,"_slow")])
def test_window_files_match_selected_execution(fast,suffix):
    w = pd.read_csv(c.ROOT/f"windows{suffix}.csv")
    x = w[(w.规则=="双信号")&(w.门槛==.2)].iloc[0]
    row = c.run("双信号",.20,start=c.FIRST,stop=c.D.searchsorted("2024-04-01"),fast=fast)
    assert x.XIRR==pytest.approx(row["XIRR"])
    assert x.费用==pytest.approx(row["费用"])
