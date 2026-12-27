"""成交时点、同日选择、资金占用和新旧回放对账。"""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]/"research/selection"
sys.path.insert(0,str(HERE))
import selection as s
from placebo import draw, quota_pools


def table(name):
    return pd.read_csv(HERE/"results"/(name+".csv"))


def test_only_signal_day_inputs():
    days = pd.bdate_range("2024-01-02",periods=92).strftime("%Y-%m-%d").tolist()
    t = SimpleNamespace(symbol="x",trigger_date=days[75],signal_date=days[80],
                        entry_date=days[81],rank_score=.2+.002*50+.01*10)
    a = dict(date_to_idx={d:i for i,d in enumerate(days)},vol=np.ones(92)*100,
             turn=np.ones(92)*10)
    a["vol"][80], a["turn"][80] = 50,3
    ev = pd.DataFrame([dict(symbol="x",trigger_date=days[75],turnover_t=10,
                            ret_pre_60d=np.nan,est_float_cap_yi_t=50)])
    obj = SimpleNamespace(events=ev,index_close=pd.Series(np.arange(92),index=days),
                          arrays={"x":a})
    first = s.features(obj,[t])
    for k in ("turn","vol"):
        a[k][81:]=9999
    obj.index_close.iloc[81:]=0
    pd.testing.assert_frame_equal(first,s.features(obj,[t]))
    assert first.涨幅填补.item() and first.量比.item()==.5
    assert first.回踩换手.item()==3


def test_cash_for_rejections_and_no_synthetic_marks():
    t = SimpleNamespace(entry_date=0,order_limit=10.,rejected="")
    days = list(range(20))
    idx = dict(enumerate(days))
    a = dict(date_to_idx=idx, unbuyable_open=[False], raw_open=[10.01],
             ao=[10.],ac=[11.]*20)
    assert s.fixed_horizon(t,a,days,idx)==(True,0.)
    a["raw_open"][0]=10.
    assert s.fixed_horizon(t,a,days,idx)[1]==pytest.approx(.1)
    del idx[19]
    assert np.isnan(s.fixed_horizon(t,a,days,idx)[1])


def test_quota_controls_use_same_signal_days():
    f = table("candidates")
    f = f[f.高于20]
    pool = [SimpleNamespace(symbol=x.代码,signal_date=x.信号日) for x in f.itertuples()]
    groups = quota_pools(pool,f)
    picked = draw(groups,np.random.default_rng(3))
    assert len(picked)==table("quotas").保留.sum()==172
    assert len({(t.signal_date,t.symbol) for t in picked})==len(picked)
    assert {a[0].signal_date:len(b) for a,b in groups if b} == pd.Series(
        [t.signal_date for t in picked]).value_counts().to_dict()


def test_baseline_reproduces_previous_windows_and_quota_policy():
    prev = pd.read_csv(HERE.parent/"hot_risk/results/windows.csv")
    prev = prev[prev.方案=="止盈25"].sort_values(["区间","开始","费用倍数"])
    w = table("windows")
    new = w[(w.方案==s.BASE)&(w.区间!="前段")].sort_values(["区间","起点","费用倍数"])
    np.testing.assert_allclose(new.组合期末,prev.资产,rtol=0,atol=.001)
    checks = table("checks")
    grid = table("grid_windows")
    budgets = table("budgets")
    ref = checks[(checks.门槛=="同时满足")&(checks.止盈==25)]
    for d in (grid[(grid.启动==10)&(grid.回踩==3)],
              budgets[(budgets.ETF==.35)&(budgets.热点==.10)&(budgets.费用倍数==1)]):
        assert d.开始.tolist()==ref.开始.tolist()
        np.testing.assert_allclose(d.对ETF,ref.对ETF,rtol=0,atol=.001)


@pytest.mark.parametrize("prefix,e,h",[("smaller",.3,.05),("combined",.35,.1)])
def test_cash_and_ledger(prefix,e,h):
    d = table(prefix+"_daily")
    t = table(prefix+"_fills")
    assert ((t.启动换手<=10)&(t.回踩换手<=3)&(t.量比<=.6)).all()
    assert (t.信号日<t.买入日).all() and (d.现金>=0).all()
    np.testing.assert_allclose(d.资产,d.现金+d.ETF市值+d.个股市值,rtol=0,atol=.001)
    assert t.净损益.sum()==pytest.approx(d.热点账户.iloc[-1]-h*d.累计本金.iloc[-1],abs=.001)
    p = table("placebo")
    b = table("budgets")
    x = b[(b.区间=="全程")&(b.费用倍数==1)&(b.ETF==e)&(b.热点==h)].iloc[0]
    y = p[p.热点==h]
    assert len(y)==500
    np.testing.assert_allclose(y.随机对ETF-y.随机对换手,x.对ETF,rtol=0,atol=.001)
