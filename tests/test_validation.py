"""滚动训练、执行时点及连续账户核对。"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/validation"))
import walk as w
import sensitivity as audit


def test_calendar():
    parts = list(w.folds())
    assert len(parts) == 11
    assert parts[0][1] == w.TEST and parts[-1][-1] == len(w.D)
    for a, k, z in parts:
        assert w.FIRST <= a < k < z
        assert w.D[a:k].to_period("M").nunique() == 24
        assert w.D[k:z].to_period("Q").nunique() == 1
        assert w.D[k - 1] < w.D[k]
    assert all(left[2] == right[1] for left, right in zip(parts, parts[1:]))
    with pytest.raises(ValueError):
        list(w.folds(months=25))


def test_training_reproduces_choices():
    saved = audit.saved_plans()
    for a, k, _ in w.folds():
        training = w.fit(a, k)
        selected, _ = w.select(training)
        assert all(stats["结束"] == w.D[k - 1] for stats in training.values())
        assert all(selected[name] == saved[name][k] for name in w.SWEEP)
        assert selected["追收益"] == max(w.GRID, key=lambda p: training[p]["XIRR"])


def test_ties_and_incomplete_grid():
    scores = {p: {"XIRR": .08, "最大回撤": -.06} for p in w.GRID}
    assert len(scores) == 27
    assert set(w.select(scores)[0].values()) == {w.CORE}
    scores.pop(w.CORE)
    with pytest.raises(ValueError):
        w.select(scores)


def test_future_cannot_change_training_or_first_target(monkeypatch):
    a, k, _ = next(w.folds())
    before = w.fit(a, k)
    changed = w.b.PRICE["511010"].copy()
    changed[k:, 0] *= 1.6
    monkeypatch.setitem(w.b.PRICE, "511010", changed)
    assert w.fit(a, k) == before
    prices = w.PRICES.copy()
    prices.loc[w.D[k]:, "513100"] *= 1.6
    for look in w.AXES[0]:
        original = w.risk_weights(w.PRICES, "erc", look)
        altered = w.risk_weights(prices, "erc", look)
        pd.testing.assert_frame_equal(original.loc[:w.D[k]], altered.loc[:w.D[k]])
        assert not original.equals(altered)


def test_previous_cash_reference_matches():
    _, t, o = w.account(w.CORE, detail=True)
    _, ref, trades = w.dips.c.run(start=w.TEST, detail=True)
    pd.testing.assert_frame_equal(o, trades)
    pd.testing.assert_frame_equal(t, ref[t.columns])


def test_switching_does_not_change_earlier_history():
    plan = audit.saved_plans()["追收益"]
    cutoff = sorted(plan)[4]
    _, t, o = w.account(plan, detail=True)
    _, part, orders = w.account({k: p for k, p in plan.items() if k < cutoff},
                                stop=cutoff, detail=True)
    pd.testing.assert_frame_equal(part, t.loc[:w.D[cutoff-1]])
    pd.testing.assert_frame_equal(orders, o[o.日期 < w.D[cutoff]])
    assert t.at[w.D[cutoff], "入金元"] == 3000
    with pytest.raises(ValueError):
        w.account({cutoff: w.CORE})


def test_published_ledgers_and_drawdown():
    plans = audit.saved_plans()
    results, tables, logs = w.run_all(plans)
    saved = pd.read_csv(w.ROOT / "results.csv")
    pd.testing.assert_frame_equal(results.drop(columns=["开始","结束","谷底"]),
                                  saved.drop(columns=["开始","结束","谷底"]), check_dtype=False)
    quarters = w.quarterly(tables, plans)
    for name, t in tables.items():
        o = logs[name]
        assert t.入金元.sum() == 196000
        assert not t.loc[o.loc[(o.代码 == "513100") & (o.份额 > 0), "日期"], "纳指停买"].any()
        assert (o.份额 % 100 == 0).all()
        prices = w.b.dyn.PRICE.loc[t.index]
        positions = o.pivot_table(index="日期", columns="代码", values="份额", aggfunc="sum")
        units = positions.reindex_like(prices).fillna(0).cumsum()
        assert units.min().min() >= 0
        assert t.现金元.min() >= -1e-6
        np.testing.assert_allclose(t.资产, (units * prices).sum(axis=1) + t.现金元)
        np.testing.assert_allclose(t.回撤, t.净值 / t.净值.cummax().clip(lower=1) - 1)
        assert (1 + quarters.loc[quarters.方案 == name, "期间收益"]).prod() == pytest.approx(t.净值.iloc[-1])
