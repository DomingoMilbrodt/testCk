"""二板信号的时间边界及复核账本。"""
from dataclasses import make_dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]/"research/boards"
sys.path.insert(0, str(HERE))
import boards as b


def read(name):
    return pd.read_csv(HERE/"results"/(name+".csv"))


def test_sector_changes_and_missing_dates():
    history = {"x":[["2024-01-01","S011"],["2024-01-10","S021"]]}
    assert b.asof(history, "x", "2024-01-01") is None
    assert b.asof(history, "x", "2024-01-10") == "S01"
    assert b.asof(history, "x", "2024-01-11") == "S02"
    assert b.asof(history, "x", "2024-02-05", 30) == "S01"
    history["x"].append(["2024-01-10","S031"])
    assert b.asof(history, "x", "2024-01-12") is None


def test_sector_counts_ignore_future_and_self():
    days = pd.bdate_range("2024-01-01",periods=9).strftime("%Y-%m-%d").tolist()
    t = SimpleNamespace(symbol="x", trigger_date=days[4], signal_date=days[7])
    history = {x:[["2023-01-01","S011"]] for x in "xyz"}
    events = {days[i]:names for i,names in enumerate(["y","x","y","y","z","y","xy","v","z"])}
    counts = b.sector_counts(t, days, {d:i for i,d in enumerate(days)}, events, history)
    assert counts == dict(此前同行=1,同日同行=1,近期同行=1,近期活跃日=2,同行缺分类=1)


def test_two_boards_use_open_reference_and_signal_close():
    t = SimpleNamespace(trigger_date="b",signal_date="c")
    a = dict(dates=list("abcd"), date_to_idx=dict(a=0,b=1,c=2,d=3),
             is_zt_close=[True,True],vol=[10,9],raw_open=[9,10.2],
             reference=[9,10],limit_up=[10,11],ah=[10,11],al=[9,10],ac=[10,11,10,9])
    f = SimpleNamespace(**b.price_fields(t,a))
    assert f.守首板 and f.二比一 == .9 and not f.一字二板
    assert b.RULES["二板高开至少2%"](f) and not b.RULES["二板高开至少3%"](f)
    a["is_zt_close"][0] = False
    with pytest.raises(ValueError):
        b.price_fields(t,a)


def test_missing_sector_retains_candidate():
    flags = read("flags")
    Trade = make_dataclass("Trade", ["symbol","trigger_date","signal_date","rank_score"])
    pool = [Trade(x.代码,x.二板日,x.回踩日,0.) for x in flags.itertuples()]
    books = b.build(pool,flags)
    unknown = [t for x,t in zip(flags.itertuples(),pool) if x.此前同行 < 0]
    assert unknown and all(t in books[k] for t in unknown for k in b.SECTOR)
    assert not any(t in books["先发且延续完整记录"] for t in unknown)
    with pytest.raises(ValueError):
        b.build(pool,flags.iloc[::-1])


def test_ledger_and_window_restarts():
    w = read("windows").query("费用==1 and 区间=='全程'").set_index("方案")
    ledger = read("fills").groupby("方案")
    np.testing.assert_allclose(ledger.损益.sum(),w.sort_index().热点净赚,atol=.001)
    assert ledger.size().equals(w.sort_index().买入)
    m = read("matched")
    assert (m.窗口 == m.样本.map({"早期":10,"近期":25})).all()
    j = read("sample_joint").query("费用==1 and 广度>=2")
    pair = m.merge(j,on=["样本","广度","方案"],validate="1:1")
    assert len(pair)==8
    np.testing.assert_allclose(pair.对ETF_x,pair.对ETF_y,atol=.001)
    d = read("matched_daily").groupby("样本")
    assert d.first().入金.eq(1_000_000).all()
    assert d.last().累计本金.eq(1_000_000).all()
    assert read("coverage").代码.nunique()==6000


def test_concentration_refills_positions():
    c = read("concentration")
    original = c[c.处理=="原样"].iloc[0]
    gap = read("summary").query("方案=='二板高开至少2%'").iloc[0]
    assert original.高开增益 == pytest.approx(gap.对双换手)
    assert c[c.处理=="逐只"].剔除.is_unique
    np.testing.assert_allclose(c.高开资产-c.双换手资产,c.高开增益,atol=.001)
    assert c[c.处理=="逐只"].高开买入.nunique()>1
