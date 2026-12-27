"""竞价、期末估值、日期隔离和标签可用性的回归测试。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hot_stock import strategy_backtest as bt
from hot_stock.detector import detect_limit_ups
from hot_stock.model import _temporal_split


def bars(n=20):
    return pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d"),
        "open": 10., "high": 10., "low": 10., "close": 10., "adj_pre_close": 10.,
        "adj_open": 10., "adj_high": 10., "adj_low": 10., "adj_close": 10.,
        "volume": 1000., "turnover_pct": 1.,
    })


def trade(a, symbol="a"):
    d = a["dates"]
    return bt.TradeRecord("x", symbol, symbol, symbol, "main", d[0], 1, d[0], d[1],
                          d[4], 10., 10., -0.002, 0., 3, "test", 2025, 2025, order_limit=10.3)


def test_locked_open_only_uses_open_and_waits_for_real_fill():
    df = bars()
    df.loc[1:17, ["open", "adj_open"]] = 9.
    a = bt._prepare_stock_arrays(df, .1)
    assert bt._find_sell_open_idx(a, 0) == 18
    assert bt._find_sell_open_idx(bt._prepare_stock_arrays(df.iloc[:18], .1), 0) is None
    df.loc[1, ["high", "low"]] = [9., 9.]
    assert bt._prepare_stock_arrays(df, .1)["unsellable_open"][1] == a["unsellable_open"][1]


def test_expiry_never_synthesizes_an_open():
    a = bt._prepare_stock_arrays(bars(), .1)
    for entry in (1, 18, 19):
        sim = bt.simulate_exit_from_entry(a, entry)
        assert sim["exit_idx"] is None and np.isnan(sim["net_return"])
    assert bt.simulate_exit_from_entry(a, 1, max_hold_days=6)["exit_idx"] == 8


def test_signal_today_executes_tomorrow():
    df = bars()
    df.loc[1, "adj_close"] = 8.5
    a = bt._prepare_stock_arrays(df, .1)
    assert bt.simulate_exit_from_entry(a, 1)["exit_idx"] == 2


def test_rejected_order_does_not_make_room_at_same_auction():
    a = bt._prepare_stock_arrays(bars(), .1)
    bad = replace(trade(a), order_limit=9.9)
    good = trade(a, "b")
    _, m = bt.simulate_portfolio_curve([bad, good], {"a":a, "b":a}, list(a["dates"]), max_positions=1)
    assert len(m["orders"]) == 1
    assert m["orders"][0]["status"] == "超过限价"
    assert not m["fills"]


def test_cannot_reuse_sale_slot_or_cash_at_same_open():
    a = bt._prepare_stock_arrays(bars(), .1)
    d = list(a["dates"])
    first = trade(a)
    next_one = replace(trade(a, "b"), entry_date=d[4], exit_date=d[7])
    _, m = bt.simulate_portfolio_curve([first,next_one], {"a":a, "b":a}, d, max_positions=1)
    assert m["executed_trades"] == 1


def test_truncation_preserves_nav_and_hides_future_exit():
    a = bt._prepare_stock_arrays(bars(), .1)
    d = list(a["dates"])
    first = trade(a)
    nav, m = bt.simulate_portfolio_curve([first], {"a":a}, d, cash_annual_rate=0)
    before, cut = bt.simulate_portfolio_curve([first], {"a":a}, d[:4], cash_annual_rate=0)
    pd.testing.assert_series_equal(before, nav.iloc[:4])
    fill = cut["fills"][0]
    assert fill.exit_date is None and np.isnan(fill.net_return)
    assert fill.mark_date == d[3] and fill.hold_days == 2
    assert before.iloc[-1]*1e6 == pytest.approx(cut["cash"][-1]+fill.shares*10)
    assert m["cash"][-1] == pytest.approx(cut["cash"][-1]+fill.shares*10*(1-bt.SELL_COST))


def test_cash_only_and_costs():
    a = bt._prepare_stock_arrays(bars(), .1)
    d = list(a["dates"])
    free, _ = bt.simulate_portfolio_curve([], {}, d)
    assert free.iloc[-1] == pytest.approx(1.015**((len(d)-1)/252))
    for mult in (1,2):
        nav, m = bt.simulate_portfolio_curve([trade(a)], {"a":a}, d, cost_multiplier=mult,
                                              cash_annual_rate=0)
        f = m["fills"][0]
        assert f.net_return == pytest.approx((1-bt.BUY_COST*mult)*(1-bt.SELL_COST*mult)-1)
        assert nav.iloc[-1] == pytest.approx(1+f.allocation*f.net_return/1e6)


def test_one_cent_short_is_not_a_limit_hit():
    df = bars()
    df.loc[6, ["high","close"]] = 10.99
    df.loc[7, ["high","close"]] = 11.
    assert detect_limit_ups(df,.1).is_limit_up.iloc[6:8].tolist() == [False,True]


def test_label_embargo_and_training_only_quantiles():
    df = pd.DataFrame(dict(trigger_date=["2022-01-01"]*20+["2023-12-29","2024-01-01","2024-01-01"],
                           end_250d=["2023-03-01"]*20+["2024-01-01","2025-02-03",None],
                           fwd_days=[300]*22+[120], label=0, ret_pre_60d=list(range(21))+[2000,3000]))
    train, test = _temporal_split(df,"label",250,"2024-01-01")
    assert len(train)==20 and list(test.index)==[21]
    assert test.ret_pre_60d.iloc[0] == pytest.approx(19*.99)
    assert df.ret_pre_60d.iloc[21] == 2000


def test_old_snapshots_require_bound_on_unobserved_trading_days():
    df = pd.DataFrame(dict(trigger_date=["2021-01-01"]*2+["2024-01-02"],
                           fwd_days=[520,265,260],label=0))
    with pytest.raises(ValueError):
        _temporal_split(df,"label",250,"2024-01-02")
    train, test = _temporal_split(df,"label",250,"2024-01-02","2024-12-31")
    assert list(train.index)==[0] and list(test.index)==[2]


def test_monthly_cash_does_not_create_return():
    days = ["2025-01-31", "2025-02-05", "2025-02-06", "2025-03-03"]
    nav, m = bt.simulate_portfolio_curve([], {}, days, initial_capital=100.,
                                          monthly_in=40., cash_annual_rate=0.)
    assert m["cash"] == [100., 140., 140., 180.]
    assert nav.eq(1).all()


def test_entry_cap_includes_minimum_commission_and_marks_gross():
    a = bt._prepare_stock_arrays(bars(), .1)
    # 预算 2003 元，200 股在万八费率下够买，补最低佣金后只能买 100 股。
    t = replace(trade(a), order_limit=10.)
    _, m = bt.simulate_portfolio_curve([t], {"a": a}, list(a["dates"]),
                                        max_positions=2, initial_capital=20030.,
                                        min_commission=5., cash_annual_rate=0.,
                                        max_entry_weight=.10)
    f, = m["fills"]
    assert f.shares == 100
    assert f.allocation == pytest.approx(1000 / (1-bt.BUY_COST) + 4.7)
    assert m["largest"][1] == pytest.approx(1000)
    assert m["account"].iloc[-1] == pytest.approx(20030-f.allocation+1000*(1-bt.SELL_COST)-4.7)
