"""从已发布的成交、缓存行情独立核算所有主策略和连板账户的期末净值。"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def test_report_matches_cash_and_open_positions():
    fills = pd.read_csv(OUT / "wave2_all_fills.csv")
    nav = pd.read_csv(OUT / "wave2_nav.csv", index_col="date")
    orders = pd.read_csv(OUT / "wave2_orders.csv")
    summary = pd.concat([pd.read_csv(OUT / f"wave2_{name}.csv")
                         for name in ("strategy_summary", "consecutive")]).set_index("策略")
    quotes = pd.read_csv(ROOT / "data/triggered_klines.csv.gz",
                         usecols=["symbol","date","open","adj_open","adj_close"]).set_index(["symbol","date"])
    assert set(summary.index) == set(nav.columns)
    for name, row in summary.iterrows():
        trades = fills[fills.strategy == name]
        sent = orders[orders.strategy == name]
        assert len(sent) == row.委托
        assert len(trades) == row.模拟买入 == (sent.status=="成交").sum()
        assert trades.exit_date.notna().sum() == row.平仓
        assert trades.exit_date.isna().sum() == row.未平仓
        flows = pd.Series(0., index=nav.index)
        remaining = 0.
        for t in trades.itertuples():
            entry = quotes.loc[(t.symbol,t.entry_date)]
            amount = entry.open * t.shares / .9992
            assert t.allocation == pytest.approx(amount)
            flows.at[t.entry_date] -= amount
            units = entry.open * t.shares / entry.adj_open
            if pd.notna(t.partial_exit_date):
                first = quotes.loc[(t.symbol,t.partial_exit_date),"adj_open"]
                flows.at[t.partial_exit_date] += units*t.partial_exit_frac*first*.9987
                units *= 1-t.partial_exit_frac
            if pd.notna(t.exit_date):
                assert t.entry_date < t.exit_date
                flows.at[t.exit_date] += units*quotes.loc[(t.symbol,t.exit_date),"adj_open"]*.9987
            else:
                assert pd.isna(t.net_return)
                remaining += units*quotes.loc[(t.symbol,t.mark_date),"adj_close"]
        cash = 1e6
        for i, change in enumerate(flows):
            cash = cash*(1.015**(1/252) if i else 1) + change
            assert cash >= -1e-5
        assert cash + remaining == pytest.approx(nav[name].iloc[-1]*1e6, abs=.01)
        assert round((nav[name].iloc[-1]-1)*100,1) == row["组合累计%"]


def test_rolling_checks_cover_all_exit_rules_and_costs():
    w = pd.read_csv(OUT / "wave2_stress.csv")
    assert not w.duplicated(["策略","费率倍数","区间","开始"]).any()
    assert w.策略.nunique() == 6 and set(w.费率倍数) == {1,2}
    assert w[w.区间=="12个月"].groupby(["策略","费率倍数"]).size().nunique() == 1
