"""Regression and timing checks for the B2 entry experiments."""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "entry", Path(__file__).resolve().parents[1] / "research/entry/entry.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def test_original_account_and_split():
    sig = entry.history()
    row, _, _ = entry.account("原恢复", entry.allocate(sig, ""))
    assert row["期末资产"] == pytest.approx(450061.603865, abs=.01)
    assert entry.NAV.loc["2022-01-12"] == pytest.approx(5.189/5)
    assert sig.纳指回撤.max() < .40
    assert sig.loc["2022-07-14","纳指回撤"] == pytest.approx(.25424, abs=.00001)


def test_close_is_unavailable_when_setting_today_target():
    sig = entry.history()
    # 截断历史并修改执行日的收盘和最近三日的净值。
    for day in ["2022-07-14","2025-10-29","2026-03-25","2026-11-19"]:
        frame = entry.study.data.loc[:day].copy()
        frame.loc[day,entry.CODES] *= 3
        nav = entry.NAV.loc[:day].copy()
        nav.loc[frame.index[-3]:] *= 4
        flags = entry.study.signals(**entry.EXITS)
        cut = entry.indicators(frame, nav, entry.GOLD, flags).iloc[61:]
        pd.testing.assert_frame_equal(sig.loc[:day],cut)
        pd.testing.assert_frame_equal(entry.allocate(sig,"NGAP").loc[:day],
                                      entry.allocate(cut,"NGAP"))


def test_target_budget_and_blocks():
    sig = entry.history()
    free = .10*sig.黄金减仓 + .05*sig.AI触发 + .125*sig.纳指停买
    for mode in entry.RULES.values():
        extra = entry.allocate(sig,mode)
        assert (extra.sum(axis=1) <= free+1e-9).all()
        assert (extra.loc[sig.纳指停买,entry.N] == 0).all()
        assert (extra.loc[sig.AI触发,entry.A] == 0).all()
    invalid = entry.allocate(sig,"")
    invalid.iloc[0,0] = .01
    with pytest.raises(ValueError):
        entry.account("超出预算",invalid)
    invalid.iloc[0,0] = 0
    invalid.iloc[-1,0] = .01
    with pytest.raises(ValueError):
        entry.account("违反停买",invalid)


def test_ladder_and_release():
    sample = entry.history().iloc[:7].copy()
    sample["黄金减仓"] = True
    sample["AI触发"] = False
    sample["纳指停买"] = False
    sample["溢价估计"] = [.01,.01,.07,.01,.01,.01,.01]
    sample["纳指回撤"] = [.11,.23,.34,.30,.09,.04,.11]
    sample.iloc[-1,sample.columns.get_loc("黄金减仓")] = False
    np.testing.assert_allclose(entry.allocate(sample,"N")[entry.N],
                               [.025,.05,.05,.075,.075,0,0])
