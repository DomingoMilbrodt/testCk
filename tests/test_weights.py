"""Check the allocation grid, unchanged B2 reference, and evaluation boundaries."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "weights_study", Path(__file__).resolve().parents[1]/"research/weights/weights.py")
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)


def test_weights_are_unique_and_bounded():
    assert len(ws.grid()) == 295
    universe = ws.grid(60)
    assert len(universe) == len(set(universe)) == 1845
    assert ws.B2 in universe
    for w in universe:
        assert 60<=sum(w)<=100 and 0<=w[1]<=20 and max(w)<=50
        assert ws.describe(w)["现金目标"] == 100-sum(w)


def test_weights_original_matches_default():
    ref = ws.study.run("B2","原恢复",ws.EXITS,gold_factor=ws.GOLD)
    check = ws.evaluate(ws.B2)
    assert check["期末资产"] == pytest.approx(450061.603865,abs=.01)
    assert check["期末纳指份额"] == ref["纳指份额"]
    for key in ("期末资产","XIRR","最大回撤"):
        assert check[key] == ref[key]
    cash = ws.evaluate((20,5,40,15))
    assert cash["现金目标"] == 20
    assert cash["期末现金"] > 0


@pytest.mark.parametrize("bad",[(0,0,0,0),(30,10,40,30),(-5,10,25,40),(10,float("nan"),20,25)])
def test_bad_weights_rejected(bad):
    with pytest.raises(ValueError):
        ws.evaluate(bad)


def test_cutoff_is_causal(monkeypatch):
    # 前段排名不得使用后段价格。
    w = (20,5,25,50)
    a = ws.evaluate(w,ws.FIRST,ws.CUT)
    frame = ws.study.data.copy()
    frame.loc[ws.DATES[ws.CUT]:,ws.CODES] *= 2
    monkeypatch.setattr(ws.study,"data",frame)
    b = ws.evaluate(w,ws.FIRST,ws.CUT)
    assert a == b
    assert ws.DATES[ws.CUT-1].year == 2024 and ws.DATES[ws.CUT].year == 2025
    assert a["最大回撤"] >= -.08


def test_year_pairs_use_complete_month_ends():
    start = ws.FIRST
    days = ws.DATES[start:]
    a,b = ws.year_pairs(start,None)
    assert len(a)==44
    assert days[b[-1]].month==11 and days[b[-1]].year==2026
    for i,j in zip(a,b):
        assert days[i].to_period("M")+12 == days[j].to_period("M")
