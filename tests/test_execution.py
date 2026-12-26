"""回归测试覆盖执行时点、费用、分红、缓存和资金流。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etf_analyzer.backtest import (
    backtest_buy_and_hold, backtest_dca, backtest_hybrid_plan, backtest_ma_trend,
    backtest_momentum_rotation, backtest_risk_parity, run_default_backtests,
)
from etf_analyzer.cli import main
from etf_analyzer.data import DataRepository
from etf_analyzer.execution import Costs, execute
from etf_analyzer.returns import prepare_returns, total_return_index
from etf_analyzer.universe import FULL_ETFS

DATA = Path(__file__).resolve().parents[1] / "data"


def test_additive_dividend_and_truncated_window():
    dates = pd.bdate_range("2024-01-01", periods=4)
    # 实际成交价 10,11,10,11，第三天派息 1 元
    prices = pd.Series([9.,10.,10.,11.], index=dates)
    event = dict(ex_dividend_date="2024-01-03", per_ten_cash=10.)
    result = total_return_index(prices, [event])
    np.testing.assert_allclose(result, [1,1.1,1.1,1.21])
    with pytest.raises(ValueError):
        total_return_index(prices, [event,event])
    ds = DataRepository(DATA).load_cached(FULL_ETFS)
    a = prepare_returns(ds).close["515450.SH"].loc["2025"]
    b = prepare_returns(ds, "2025-01-01","2025-12-31").close["515450.SH"]
    np.testing.assert_allclose(b, a/a.iloc[0])
    ds.sources["515450.SH"] = "sina"
    with pytest.raises(ValueError):
        prepare_returns(ds)


def test_cli_cache_and_report(tmp_path):
    args = ["run","--data-dir",str(DATA),"--output-dir",str(tmp_path)]
    assert main(args+["--start","2025-01-01","--end","2025-12-31",
                      "--fee-bps","9","--dca-amount","3050"]) == 0
    text = (tmp_path/"report.md").read_text()
    assert "9 基点" in text and "3,050.00" in text
    assert "2025-01-02" in text and "2025-12-31" in text
    dca = pd.read_csv(tmp_path/"dca_summary.csv")
    assert (dca.total_invested == 12*3050).all()
    assert main(args+["--start","1990-01-01","--end","1991-01-01"]) == 1


def test_constant_price_fees_and_deposit():
    p = pd.Series(1.,index=pd.bdate_range("2024-01-02",periods=260))
    bh = backtest_buy_and_hold(p,name="hold")
    hy = backtest_hybrid_plan(p.to_frame("x"), {"x":1}, cash_annual_rate=0)
    for r in [bh,hy]:
        assert r.metrics["total_return"] == pytest.approx(-.0005)
        assert r.metrics["max_drawdown"] == pytest.approx(-.0005)
        assert (1+r.daily_returns).prod() == pytest.approx(r.nav.iloc[-1])
    assert hy.extra["final_wealth"] == pytest.approx(99950)
    price = pd.Series([1.,2.,2.], index=pd.to_datetime(["2025-01-02","2025-01-31","2025-02-05"]))
    dca = backtest_dca(price,name="dca",fee_rate=0.)
    assert dca.metrics["max_drawdown"] == 0
    assert dca.extra["final_value"] == 3000


def test_ma_entry_and_exit_day_belong_to_old_position():
    p = pd.Series([2.,1.,2.,6.,3.,1.,4.],index=pd.bdate_range("2025-02-03",periods=7))
    r = backtest_ma_trend(p,name="ma",fast_window=1,slow_window=2,fee_rate=0,cash_annual_rate=0)
    np.testing.assert_allclose(r.nav, [1.,1.,.5,1/6,1/6])


@pytest.mark.parametrize("kind",["momentum","inverse"])
def test_no_return_on_first_signal_trade(kind):
    p = pd.DataFrame({"a":[1.,1.1,1.4,3.,3.,3.],"b":[1.,.8,.9,.9,.9,.9]},
                     index=pd.bdate_range("2025-02-03",periods=6))
    if kind == "momentum":
        r = backtest_momentum_rotation(p,lookback=2,top_k=1,trend_ma=None)
    else:
        r = backtest_risk_parity(p,list(p),vol_window=2,name="inverse")
    np.testing.assert_allclose(r.nav, [.9995]*3)


def test_common_start_and_universe():
    ds = prepare_returns(DataRepository(DATA).load_cached(FULL_ETFS))
    results, table, _ = run_default_backtests(ds)
    assert table.start_date.nunique() == table.end_date.nunique() == 1
    domestic = {e.thscode for e in ds.etfs if e.category != "global"}
    momentum = [x for x in results.values() if x.strategy_type=="momentum_rotation"]
    assert len(momentum)==2
    for r in momentum:
        assert all(set(row.split(",")) <= domestic | {"CASH"} for row in r.trades.selected)


def test_lots_costs_premium_and_no_overspend():
    code="513100.SH"
    dates=pd.bdate_range("2024-01-01",periods=80)
    p=pd.DataFrame({code:1.},index=dates)
    params=dict(mode="full",initial=1000.,monthly=0.,cash_rate=0.,costs=Costs(slippage=0.))
    s, orders=execute(p,{code:1.},**params)
    assert orders.units.tolist()==[900] and s["value"]==995 and s["cash"]==95
    with pytest.raises(ValueError):
        execute(p,{code:1.},premium_limit=.02,**params)
    prem=p*.03
    prem.iloc[61]=0.
    s, orders=execute(p,{code:1.},premium=prem,premium_limit=.02,**params)
    assert orders.empty and s["cash"]==1000


def test_order_direction_known_before_current_close():
    p = pd.DataFrame({"x":1.,"y":1.},index=pd.bdate_range("2024-01-01",periods=140))
    q = p.copy()
    q.loc["2024-04-01","y"] = 2.
    for frame in [p,q]:
        _, orders = execute(frame,{"x":.5,"y":.5},monthly=0.,mode="full",cash_rate=0.,
                            costs=Costs(commission=0.,minimum=0.,slippage=0.))
        assert len(orders)==2
