"""联合账户的时间边界、入金、资金守恒及配对检查。"""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]/"research/joint"
sys.path.insert(0, str(HERE))
import joint
from compare import paired


def test_weather_uses_prior_members_only_and_deduplicates():
    dates = pd.bdate_range("2024-01-02", periods=25).strftime("%Y-%m-%d").tolist()
    a = dict(date_to_idx={d:i for i,d in enumerate(dates)}, is_zt_close=[True]*25,
             raw_close=[11.]*25, limit_down=[9.]*25)
    ev = (SimpleNamespace(trigger_date=dates[1],symbol="x"), a, 1)
    inp = SimpleNamespace(dates=dates, sessions=dates, valid_events=[ev, ev],
                          index_close=pd.Series(1., index=dates))
    before = joint.weather(inp)
    assert before.members.tolist() == [0]*2 + [1]*20 + [0]*3
    inp.valid_events.append((SimpleNamespace(trigger_date=dates[10],symbol="y"), a, 10))
    pd.testing.assert_frame_equal(before.iloc[:11], joint.weather(inp).iloc[:11])


def test_cashflows_and_prior_drawdown():
    nav, dd = joint.nav_and_dd(pd.Series([90., 99., 99.]), pd.Series([100., 20., 0.]))
    np.testing.assert_allclose(nav, [.9, .81, .81])
    np.testing.assert_allclose(dd, [-.1, -.19, -.19])


def test_joint_published_accounts():
    d = pd.read_csv(HERE/"results/daily.csv")
    p = pd.read_csv(HERE/"results/portfolios.csv")
    assert (d.现金 >= -.01).all()
    np.testing.assert_allclose(d.现金+d.ETF市值+d.个股市值, d.资产, atol=.002)
    np.testing.assert_allclose(d.预留现金+d.ETF账户+d.热点账户, d.资产, atol=.002)
    np.testing.assert_allclose(d.净值, d.资产/d.累计本金)
    full = p[(p.区间 == "全程") & (p.费用倍数 == 1)].set_index(["ETF","热点"]).sort_index()
    grouped = d.groupby(["ETF","热点"])
    assert grouped.size().eq(len(joint.D)).all()
    np.testing.assert_allclose(grouped.资产.last(), full.资产)
    np.testing.assert_allclose(grouped.回撤.min(), full.最大回撤)
    np.testing.assert_allclose(grouped.极端.min(), full.同跌25)
    assert full.旧价持仓.sum() == 0
    assert len(paired(p)) == 9*2*len(list(joint.windows()))
    with pytest.raises(ValueError):
        paired(p[p.ETF != .45])


def test_windows_and_criterion_match():
    p = pd.read_csv(HERE/"results/portfolios.csv")
    x = paired(p)
    v = pd.read_csv(HERE/"results/joint_filters.csv")
    keys = ["区间", "开始", "费用倍数"]
    ref = x[(x.ETF == .35) & (x.热点 == .10)].set_index(keys).sort_index()
    base = v[v.开关 == "基准"].set_index(keys).sort_index()
    assert ref.index.equals(base.index)
    assert len(ref) == (25+2)*2
    np.testing.assert_allclose(base.对照差额, ref.差额, atol=.002)
    assert (v.结束 >= v.开始).all()
