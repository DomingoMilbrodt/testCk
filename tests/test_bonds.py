"""检查限仓、债券现金流、成交限制和窗口边界。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research/bonds"))
import bonds as b


def test_reproduces_previous_candidate():
    old,old_target,logs = b.dyn.run("风险平价限仓",omit="黄金",detail=True)
    row,table,trades = b.simulate(detail=True)
    assert row["期末资产"] == pytest.approx(504418.0614,abs=.01)
    assert row["期末资产"] == pytest.approx(old["期末资产"],abs=.001)
    assert [x[2:] for x in logs] == list(trades.itertuples(index=False,name=None))
    np.testing.assert_allclose(table.净值,old_target.净值,atol=1e-10)


def test_excess_never_redirects_blocked_nasdaq_to_bonds():
    base = b.targets("重分配",.5,0.,"现金")[b.FIRST:]
    alt = b.targets("超额",.35,0.,"10年")[b.FIRST:]
    np.testing.assert_array_equal(base[:,[0,1,3]],alt[:,[0,1,3]])
    np.testing.assert_allclose(alt[:,4],np.maximum(0,base[:,2]-.35))
    np.testing.assert_allclose(alt.sum(axis=1),base.sum(axis=1))
    assert alt[:,2].max() == pytest.approx(.35)
    assert alt[:,4].max() == pytest.approx(.15)


@pytest.mark.parametrize("mode,cap,share,fund",[
    ("重分配",.35,0.,"10年"),("超额",.35,.1,"5年"),
    ("固定",.35,-.1,"现金"),("超额",np.nan,0.,"现金"),("固定",.6,.2,"现金")])
def test_rejects_bad_inputs(mode,cap,share,fund):
    with pytest.raises(ValueError):
        b.simulate(mode,cap,share,fund)


@pytest.mark.parametrize("fund",["5年","10年"])
@pytest.mark.parametrize("mode,share",[("固定",.20),("超额",0.)])
def test_reconstruct_from_ledger(fund,mode,share):
    row,t,orders = b.simulate(mode,.35,share,fund,detail=True)
    code = b.BONDS[fund]
    codes = b.dyn.CODES+[code]
    assert orders.份额.mod(100).eq(0).all()
    buys = orders[(orders.代码=="513100") & (orders.份额>0)]
    assert not t.loc[buys.日期,"纳指停买"].any()
    assert all(o.价格==b.PRICE[code][b.DATES.get_loc(o.日期),codes.index(o.代码)]
               for o in orders.itertuples())
    units = orders.pivot_table(index="日期",columns="代码",values="份额",aggfunc="sum")
    units = units.reindex(index=t.index,columns=codes).fillna(0).cumsum()
    assert (units>=0).all().all()
    cost = (orders.份额*orders.价格+orders.费用).groupby(orders.日期).sum()
    flows = t.入金元-cost.reindex(t.index,fill_value=0.)
    due = pd.Series(0.,index=t.index)
    for ex,(paid,per) in b.DIV[code].items():
        income = units[code].shift().at[ex]*per
        due[(due.index>=ex)&(due.index<paid)] += income
        flows.at[paid] += income
    np.testing.assert_allclose(due,t.应收元)
    assert due.max()>0
    growth = 1.02**((t.index-t.index[0]).days.to_numpy()/365.2425)
    cash = (flows/growth).cumsum()*growth
    assert cash.min()>=-1e-6
    np.testing.assert_allclose(cash,t.现金元,atol=1e-6)
    wealth = (units*b.PRICE[code][b.FIRST:]).sum(axis=1)+cash+due
    np.testing.assert_allclose(t.资产,wealth)
    growth = (wealth-t.入金元)/wealth.shift()
    growth.iloc[0] = wealth.iloc[0]/t.入金元.iloc[0]
    np.testing.assert_allclose(t.净值,growth.cumprod())
    assert row["国债分红含应收"]>0


def test_pending_at_cutoff_and_no_dividend_on_ex_date_purchase():
    ex = b.DATES.get_loc(pd.Timestamp("2025-09-23"))
    _,a,_ = b.simulate("固定",.35,.2,"10年",stop=ex+1,detail=True)
    _,full,_ = b.simulate("固定",.35,.2,"10年",detail=True)
    pd.testing.assert_frame_equal(a,full.loc[:a.index[-1]])
    assert a.应收元.iloc[-1]>0
    _,fresh,_ = b.simulate("固定",.35,.2,"10年",start=ex,stop=ex+6,detail=True)
    assert fresh.实际国债.iloc[0]>0
    assert fresh.应收元.eq(0.).all()


def test_insufficient_cash_for_bond_lot():
    row,t,_ = b.simulate("固定",.35,.1,"10年",stop=b.FIRST+10,detail=True)
    assert row["国债笔数"]==0
    assert t.目标国债.eq(.10).all() and t.实际国债.eq(0.).all()


def test_saved_matched_windows():
    frame = pd.read_csv(b.ROOT/"windows.csv")
    matched = frame.pivot(index="开始",columns="方案",values="XIRR")
    assert matched.shape==(33,15) and matched.notna().all().all()
    spread = matched["红利35%超额10年"]-matched["红利35%超额现金"]
    assert ((spread>1e-8).sum(),(spread.abs()<=1e-8).sum(),(spread< -1e-8).sum())==(8,20,5)
