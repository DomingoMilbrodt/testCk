"""Regression checks for dynamic weights, lagged execution and account reconstruction."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "dynamic_study", Path(__file__).resolve().parents[1]/"research/dynamic/dynamic.py")
dyn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dyn)


def test_equal_risk_contributions():
    cov = dyn.PRICE.iloc[:61].pct_change().cov().to_numpy()
    w = dyn.parity(cov)
    assert (w > 0).all() and w.sum() == pytest.approx(1)
    np.testing.assert_allclose(w*(cov@w), (w@cov@w)/4, rtol=1e-8)
    inv = np.diag(cov)**-.5
    np.testing.assert_allclose(dyn.parity(np.diag(np.diag(cov))), inv/inv.sum())


@pytest.mark.parametrize("method", ["erc", "inv", "trend"])
def test_execution_day_and_later_prices_cannot_change_target(method):
    d = dyn.DATES[dyn.CUT]
    frame = dyn.PRICE.copy()
    frame.loc[d:,dyn.CODES[0]] *= 3
    pd.testing.assert_frame_equal(dyn.schedule(frame,method).loc[:d],dyn.path(method).loc[:d])
    assert dyn.path(method).loc[d].notna().all()


def test_caps_can_require_multiple_passes():
    actual = dyn.apply_caps([.7,.16,.07,.07],[.5,.2,.5,.5])
    np.testing.assert_allclose(actual,[.5,.2,.15,.15])
    with pytest.raises(ValueError):
        dyn.apply_caps([.25]*4,[.2]*4)


def test_drawdown_can_skip_levels_and_needs_recovery():
    brake = dyn.Brake()
    np.testing.assert_allclose([brake(x) for x in (0,.05,.04,.10,.08,.06,.03,.11,.02)],
                               [1,.8,.8,.4,.6,.8,1,.4,1])


@pytest.mark.parametrize("bad",[np.nan,-.01,.6])
def test_invalid_dynamic_path(bad):
    path = dyn.path("B2").copy()
    path.iloc[dyn.FIRST,0] = bad
    with pytest.raises(ValueError,match="动态权重"):
        dyn.study.run("B2","invalid",{},base_path=path)


def test_b2_order_identity_and_input_unchanged():
    path = dyn.path("B2").copy()
    original = path.copy()
    ref,orders,nav = dyn.study.run("B2","B2",dyn.EXITS,details=True,gold_factor=dyn.GOLD)
    result,targets,logs = dyn.run("B2",detail=True,override=path)
    assert logs == orders
    assert result["期末资产"] == ref["期末资产"]
    np.testing.assert_array_equal(targets.净值,nav)
    pd.testing.assert_frame_equal(path,original)


def test_replay_and_premium_block():
    _,targets,logs = dyn.run("限仓加降仓",detail=True)
    holdings = dyn.replay(logs,targets)
    np.testing.assert_allclose(holdings.sum(axis=1),1.)
    blocked = dyn.study.signals(**dyn.EXITS)["纳指停买"]
    assert blocked.any()
    assert all(q < 0 or not blocked.at[d] for _,_,d,c,q,_,_ in logs if c=="513100")
    assert targets.红利低波.max() <= .50
    assert targets.人工智能.max() <= .20


def test_remove_only_gold_exit():
    _,base,_ = dyn.run("风险平价限仓",detail=True)
    _,check,_ = dyn.run("风险平价限仓",detail=True,omit="黄金")
    pd.testing.assert_frame_equal(base[dyn.COLS[:3]],check[dyn.COLS[:3]])
    assert (check.黄金 > base.黄金).any()
    np.testing.assert_allclose(check.黄金 * dyn.GOLD.loc[check.index],base.黄金)


def test_episode_comparisons_use_the_matching_portfolio():
    nav = pd.read_csv(dyn.ROOT/"nav.csv", index_col="日期")
    episodes = pd.read_csv(dyn.ROOT/"episodes.csv")
    for row in episodes.itertuples():
        benchmark = {"B2回撤降仓":"B2","风险平价加降仓":"风险平价","限仓加降仓":"风险平价限仓"}[row.规则]
        expected = nav.at[row.结束日,benchmark]/nav.at[row.降仓日,benchmark]-1
        assert row.未降仓对照收益 == pytest.approx(expected,abs=2e-9)


def test_candidate_snapshot(tmp_path):
    import subprocess
    import sys
    dest = tmp_path / "daily.csv"
    subprocess.run([sys.executable,str(dyn.ROOT/"candidate.py"),"--csv",str(dest)],check=True)
    frame = pd.read_csv(dest)
    np.testing.assert_allclose(frame.filter(regex="^目标_").sum(axis=1),1.,atol=1e-8)
    np.testing.assert_allclose(frame.filter(regex="^实际_").sum(axis=1),1.,atol=1e-8)
    np.testing.assert_allclose(frame.基础_黄金,frame.目标_黄金)
    assert frame.纳指停买.iloc[-1]
    assert frame.目标_纳指.iloc[-1] == pytest.approx(frame.基础_纳指.iloc[-1]/2)
    assert frame.回撤.min() == pytest.approx(-.08722505128)
