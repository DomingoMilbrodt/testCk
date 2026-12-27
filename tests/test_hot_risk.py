"""热点股卖出后收益、延迟和交易归因。"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]/"research/hot_risk"
sys.path.insert(0, str(HERE))
import risk


def data(name):
    return pd.read_csv(HERE/"results"/(name+".csv"))


def test_sell_signal_and_locked_days():
    days = pd.bdate_range("2025-03-03", periods=11).strftime("%Y-%m-%d").tolist()
    # 买入日收盘触发。下一日跌停，随后一日缺行情，第三个交易日才可卖。
    dates = days[:3]+days[4:]
    close = np.array([10., 9., 8.1]+[8.]*7)
    prices = np.array([10., 10., 8.1]+[8.]*7)
    arr = dict(dates=dates, date_to_idx=dict(zip(dates,range(len(dates)))),
               n=len(dates), ac=close, raw_close=close, ao=prices, raw_open=prices,
               unsellable_open=prices == 8.1, limit_down=np.array([9.,9.,8.1]+[7.29]*7))
    bt = risk.j.bt
    t = bt.TradeRecord("x","s","s","s","main",days[0],1,days[0],days[1],days[4],
                       10.,8.,-.2,0.,2,"硬止损-10%",2025,2025,shares=100,allocation=1000.)
    audit = risk.order_audit(t, {"s":arr}, days)
    assert audit["跌停阻卖"] == audit["缺报价"] == 1
    assert audit["卖出信号"] == days[1]
    assert audit["净损益"] == -200
    assert audit["卖后5日"] == 0 and "卖后10日" not in audit
    assert audit["信号原价"] == 10


def test_execution_and_trade_pnl_match_previous_study():
    d = data("execution")
    prev = pd.read_csv(HERE.parent/"joint/results/stocks.csv")
    prev = prev[prev.热点 == .1]
    assert list(zip(prev.symbol,prev.entry_date)) == list(zip(d.代码,d.买入日))
    assert d.卖出日.fillna("").tolist() == prev.exit_date.fillna("").tolist()
    full = data("summary").set_index("方案")
    assert d.净损益.sum() == pytest.approx(full.loc[risk.BASE,"热点净赚"])
    f = data("fills")
    np.testing.assert_allclose(f.groupby("方案").净损益.sum(), full.热点净赚.sort_index())
    assert f.loc[f.方案=="至少3元","信号原价"].min() >= 3
    assert data("switch").差额.sum() == pytest.approx(full.loc["止盈20","热点净赚"]-full.loc[risk.BASE,"热点净赚"])


def test_matched_starts_and_random_orders():
    w = data("windows")
    rank = data("rank")
    assert w.groupby(["方案","费用倍数"]).size().eq(27).all()
    assert rank.groupby("方案").试验.nunique().eq(100).all()
    assert set(rank.方案) == set(w.方案)
    x = w[(w.区间=="全程") & (w.费用倍数==1)]
    np.testing.assert_allclose(x.资产-x.对照差额, (x.资产-x.对照差额).iloc[0])
    np.testing.assert_allclose(rank.热点净赚-rank.对照差额, (x.热点净赚-x.对照差额).iloc[0])


def test_static_profit_and_stress():
    d = data("execution")
    c = data("concentration")
    for _, x in c.iterrows():
        assert x.静态余利 == pytest.approx(d.净损益.sum()-d.净损益.nlargest(int(x.剔除笔数)).sum())
    s = data("stress")
    low = d[d.信号原价<3].nsmallest(1, "平仓收益").iloc[0]
    assert s.iloc[-1].少收 == pytest.approx(low.买入成本+low.净损益)


def test_paired_comparison_and_open_delays():
    from compare_risk import pairs
    d = data("eligible")
    assert len(d) == 334
    assert (d.跌停阻卖>0).sum() == 2
    assert (d.loc[d.跌停阻卖>0, "信号至成交"] < 0).all()
    x = pairs(data("windows"),data("rank"))
    pd.testing.assert_frame_equal(x, data("paired"), check_dtype=False, atol=1e-5)
    base = x[x.方案 == risk.BASE]
    assert base.高于原卖法.eq(0).all()
    assert base.无旧价窗口.eq(base.窗口数).all()
    assert x[x.费用倍数==2].随机次数.isna().all()
