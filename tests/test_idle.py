"""Regression checks for the optional reserve sleeve and ex-dividend timing."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "idle", Path(__file__).resolve().parents[1] / "research/idle/idle.py")
idle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(idle)


def test_idle_disabled_reproduces_gold_and_unchanged_core():
    old, _ = idle.simulate("B2综合", "现金2%")
    assert old["期末资产"] == pytest.approx(450061.603865, abs=.01)
    cash, _ = idle.simulate("B2综合", "零息")
    blocked, sleeve = idle.simulate("B2综合", "511880", buffer=1_000_000)
    assert not sleeve.logs
    assert blocked["期末资产"] == cash["期末资产"]


def test_dividend_is_not_spendable_until_payment_if_sold_on_ex_day():
    ex = pd.Timestamp("2025-12-31")
    idx = idle.DATES.get_loc(ex)
    sleeve = idle.Reserve("511880", idx)
    sleeve.qty = 100
    prev, pay = sleeve.open_day(ex)
    assert prev == pytest.approx(100 * idle.QUOTES["511880"][idx-1])
    assert pay == 0
    assert sleeve.release(0, False) > 0
    assert sleeve.qty == 0
    assert sleeve.close_day(0) == pytest.approx(115.53)
    for day in idle.DATES[idx+1:]:
        prev, pay = sleeve.open_day(day)
        if day == pd.Timestamp("2026-01-07"):
            assert pay == pytest.approx(115.53)
            assert sleeve.close_day(pay) == 0
            break
        assert pay == 0
    else:
        pytest.fail("payment date missing")


def test_no_dividend_for_ex_day_purchase_and_lot_threshold():
    idx = idle.DATES.get_loc(pd.Timestamp("2026-12-22"))
    sleeve = idle.Reserve("511260", idx)
    sleeve.open_day(idle.DATES[idx])
    assert sleeve.invest(9999, True) == 0
    assert sleeve.invest(20_000, True) > 0
    assert sleeve.qty == 100 and not sleeve.pending
    assert sleeve.fees == pytest.approx(5 + sleeve.price * 100 * .0002)


def test_before_listing_and_no_intraday_round_trip():
    idx = idle.DATES.get_loc(pd.Timestamp("2022-07-14"))
    sleeve = idle.Reserve("159650", idx)
    sleeve.open_day(idle.DATES[idx])
    assert sleeve.invest(25_000, True) == 0
    for code in idle.FUNDS:
        _, sleeve = idle.simulate("B2综合", code)
        days = [t[0] for t in sleeve.logs]
        assert len(days) == len(set(days))
        assert all(t[1] % 100 == 0 and t[4] >= 0 for t in sleeve.logs)
        assert all(d in days and v > 0 for d, v in sleeve.needs)


@pytest.mark.parametrize("code",idle.FUNDS)
def test_reconcile_to_core_and_reserve_orders(code):
    study = idle.study
    account, params, scale = idle.PLANS["B2综合"]
    reserve = idle.Reserve(code, 61)
    row, core, _ = study.run(account, code, params, rate=0, details=True,
                             gold_factor=scale, reserve=reserve)
    cash = row["投入"]
    qty = {c:0 for c in study.weights[account]}
    for _, _, dt, c, units, price, fee in core:
        qty[c] += units
        cash -= units*price + fee
    for dt, units, price, fee, balance in reserve.logs:
        cash -= units*price + fee
    for ex, (_, amount) in idle.DIV[code].items():
        cash += sum(log[1] for log in reserve.logs if log[0] < ex) * amount
    assert cash == pytest.approx(row["现金"],abs=.00001)
    mark = cash + sum(v*study.data.at[idle.DATES[-1],c] for c,v in qty.items())
    mark += sum(t[1] for t in reserve.logs)*idle.prices[code].iloc[-1]
    assert mark == pytest.approx(row["期末资产"],abs=.00001)
