"""离线复现 B2 配比检验。在仓库根目录运行 python research/weights/weights.py。"""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "idle"))
from idle import EXITS, GOLD, Reserve, study

DATES = study.dates
FIRST = 61
CUT = DATES.searchsorted("2025-01-01")
CODES = list(study.weights["B2"])
COLS = ["纳指", "人工智能", "红利低波", "黄金"]
B2 = (25, 10, 35, 30)
PERIODS = {"前段": (FIRST, CUT), "后段": (CUT, None), "全程": (FIRST, None)}
LIMITS = {"进取": None, "回撤10%": .10, "回撤8%": .08, "弱市表现": .10, "最小回撤": None}


def grid(min_total=100):
    core = range(10, 51, 5)
    return [w for w in product(core, range(0, 21, 5), core, core) if min_total <= sum(w) <= 100]


def allocation(w):
    return dict(zip(CODES, (v / 100 for v in w), strict=True))


def describe(w):
    return dict(**dict(zip(COLS, w, strict=True)), 现金目标=round(100-sum(w), 6))


@lru_cache(None)
def year_pairs(start, stop):
    """仅比较两个完整月末之间的十二个月，排除未结束的 2026 年 12 月。"""
    days = DATES[start:stop]
    month = days.to_period("M")
    close = np.flatnonzero(~month.duplicated(keep="last") & (month < DATES[-1].to_period("M")))
    return close[:-12], close[12:]


def evaluate(w, start=FIRST, stop=None, rate=.02, exits=True, fund=None):
    sleeve = Reserve(fund, start) if fund else None
    row, logs, nav = study.run("B2", "配比", EXITS if exits else {}, start, stop,
                               rate=0 if fund else rate, details=True,
                               gold_factor=GOLD if exits else None,
                               allocation=allocation(w), reserve=sleeve)
    left, right = year_pairs(start, stop)
    worst = np.min(nav[right] / nav[left] - 1) if len(left) else np.nan
    dd = nav / np.maximum.accumulate(np.maximum(nav, 1.)) - 1
    bottom = dd.argmin()
    top = np.argmax(nav[:bottom+1])
    return dict(**describe(w), 期末资产=row["期末资产"], XIRR=row["XIRR"],
                最大回撤=row["最大回撤"], 峰值日=row["开始"] if nav[top]<1 else DATES[start+top],
                谷底日=row["谷底"], 最差12月收益=worst, 交易笔数=len(logs),
                核心成本=row["费用"], 闲资成本=sleeve.fees if sleeve else 0.,
                期末现金=row["现金"], 期末纳指份额=row["纳指份额"])


def select(frame):
    """输入只包含一个期间的表现。回撤用负数表示，数值越大表示越浅。"""
    selected = {}
    for key, limit in LIMITS.items():
        ok = frame if limit is None else frame[frame.最大回撤 >= -limit]
        if ok.empty:
            continue
        primary = {"弱市表现":"最差12月收益", "最小回撤":"最大回撤"}.get(key,"XIRR")
        sort_by = list(dict.fromkeys([primary,"XIRR","最大回撤"]))
        best = ok.sort_values(sort_by, ascending=False, kind="stable").iloc[0]
        selected[key] = tuple(int(best[c]) for c in COLS)
    return selected


def save(rows, name):
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / (name+".csv"), index=False, encoding="utf-8-sig", float_format="%.10g")
    return frame


def screen():
    frames = {}
    choices = {}
    for period, (start, stop) in PERIODS.items():
        frame = pd.DataFrame(evaluate(w,start,stop) for w in grid())
        frames[period] = frame.assign(区间=period)
        if period in ("前段","全程"):
            choices[period] = select(frame)
        print(period, choices.get(period), flush=True)
    assert abs(frames["全程"].iloc[grid().index(B2)].期末资产 - 450061.603865)<.01
    save(pd.concat(frames.values(), ignore_index=True), "grid")
    return frames, choices


def cash_screen(full):
    extra = pd.DataFrame(evaluate(w) for w in grid(60) if sum(w)<100)
    combined = pd.concat([full.drop(columns="区间"),extra],ignore_index=True)
    save(extra,"cash_grid")
    rows = []
    for cash, group in combined.groupby("现金目标"):
        summary = dict(现金目标=cash,数量=len(group),回撤不超8=(group.最大回撤>=-.08).sum(),
                       回撤不超10=(group.最大回撤>=-.10).sum(),最浅回撤=group.最大回撤.max())
        for key, limit in [("8",.08),("10",.10)]:
            summary["回撤"+key+"以内最高年化"] = group.loc[group.最大回撤>=-limit,"XIRR"].max()
        rows.append(summary)
    print(save(rows,"summary").round(4).to_string(index=False),flush=True)
    print(select(combined),flush=True)
    return combined


def scaled_b2():
    policies = []
    for cash in range(0,41,5):
        w = tuple(v*(100-cash)/100 for v in B2)
        for rate in [0.,.01,.02]:
            policies.append(dict(现金利率=rate,**evaluate(w,rate=rate)))
    save(policies,"scaled")


def finalist_set(choices, combined):
    plans = {"B2":B2}
    for origin, picked in choices.items():
        plans.update({origin+k:w for k,w in picked.items()})
    for k,w in select(combined).items():
        if k in ("回撤8%","回撤10%"):
            plans["含现金"+k] = w
    for cash in (10,30):
        plans[f"B2留{cash}%"] = tuple(v*(100-cash)/100 for v in B2)
    return plans


def compare(plans):
    rows, windows, stresses, summary = [], [], [], []
    spans = []
    dates = DATES[FIRST:]
    for d in dates[~dates.to_period("M").duplicated()]:
        end = d.to_period("M")+24
        if end > DATES[-1].to_period("M"):
            break
        spans.append((DATES.get_loc(d),DATES.searchsorted(end.start_time)))
    assert len(spans)==33
    last = study.data.iloc[-1]
    for name,w in plans.items():
        for period, bounds in PERIODS.items():
            rows.append(dict(候选=name,区间=period,**evaluate(w,*bounds)))
        for a,b in spans:
            windows.append(dict(候选=name,开始=DATES[a],结束=DATES[b-1],**evaluate(w,a,b)))
        for scenario,kwargs in [("主情景",{}),("零息",dict(rate=0)),("现金1%",dict(rate=.01)),
                                ("仅季度再平衡",dict(exits=False))]:
            stats = evaluate(w,**kwargs)
            haircut = stats["期末纳指份额"]*(last["513100"]-last["nav513100"])
            stresses.append(dict(候选=name,情景=scenario,溢价归零损失=haircut,
                                 溢价归零资产=stats["期末资产"]-haircut, **stats))
    save(rows,"finalists")
    save(stresses,"stress")
    df = save(windows,"windows")
    base = df[df.候选=="B2"].set_index("开始")
    for name, group in df.groupby("候选",sort=False):
        group = group.set_index("开始")
        summary.append(dict(候选=name,年化中位=group.XIRR.median(),最低年化=group.XIRR.min(),
                      年化胜B2=(group.XIRR>base.XIRR+1e-8).sum(),最深回撤=group.最大回撤.min(),
                      回撤浅于B2=(group.最大回撤>base.最大回撤+1e-8).sum(),
                      回撤超过10=(group.最大回撤<-.10).sum(),回撤超过8=(group.最大回撤<-.08).sum()))
    save(summary,"rolling")


def stress_screen(combined):
    # 仅可能达标者进入复核。要求多种假设都不超过门槛，不把情景当成未来保证。
    samples = []
    for _,row in combined[combined.最大回撤>=-.10].iterrows():
        w = tuple(int(row[k]) for k in COLS)
        zero = evaluate(w,rate=0)
        plain = evaluate(w,exits=False)
        both = evaluate(w,rate=0,exits=False)
        samples.append(dict(**describe(w),XIRR=row.XIRR,最大回撤=row.最大回撤,
                            零息回撤=zero["最大回撤"],仅季度回撤=plain["最大回撤"],
                            零息仅季度回撤=both["最大回撤"],
                            最深回撤=min(row.最大回撤,zero["最大回撤"],plain["最大回撤"],both["最大回撤"]),
                            最低年化=min(row.XIRR,zero["XIRR"],plain["XIRR"],both["XIRR"])))
    x = save(samples,"stress_grid")
    picks = {}
    for limit in (10,8):
        valid = x[x.最深回撤 >= -limit/100]
        if len(valid):
            row = valid.sort_values(["最低年化","XIRR"],ascending=False).iloc[0]
            picks[f"多情景{limit}%"] = tuple(int(row[k]) for k in COLS)
    return picks


def neighbors(combined,plans):
    vals = combined[COLS+["现金目标"]].to_numpy()
    rows = []
    for name,w in plans.items():
        if not all(float(v).is_integer() and v%5==0 for v in w):
            continue
        distance = np.abs(vals - np.array([*w,100-sum(w)])).sum(axis=1)
        x = combined[distance==10]
        rows.append(dict(候选=name,相邻组数=len(x),回撤不超10=(x.最大回撤>=-.1).sum(),
                        回撤不超8=(x.最大回撤>=-.08).sum(),最深回撤=x.最大回撤.min(),
                        最浅回撤=x.最大回撤.max(),年化最低=x.XIRR.min(),年化最高=x.XIRR.max()))
    save(rows,"neighbors")


def main():
    frames, choices = screen()
    combined = cash_screen(frames["全程"])
    scaled_b2()
    plans = finalist_set(choices,combined)
    plans.update(stress_screen(combined))
    neighbors(combined,plans)
    compare(plans)


if __name__ == "__main__":
    main()
