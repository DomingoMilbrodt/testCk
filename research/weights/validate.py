"""先仅使用截至 2024 年底的资料排序，再查看 2025 年以后的表现。"""
import pandas as pd
from weights import FIRST, CUT, COLS, B2, grid, evaluate, save


def scenarios(w,start,stop):
    primary = evaluate(w,start,stop)
    others = [evaluate(w,start,stop,rate=r,exits=e)
              for r,e in [(0,True),(.02,False),(0,False)]]
    return dict(**primary,最深回撤=min(s["最大回撤"] for s in [primary]+others),
                最低年化=min(s["XIRR"] for s in [primary]+others))


def choose(train):
    selected = {"B2":B2}
    for name,metric,dd in [("主情景","XIRR","最大回撤"),("多情景","最低年化","最深回撤")]:
        for limit in [8,10]:
            ok = train.loc[train[dd]>=-limit/100]
            if not ok.empty:
                top = ok.sort_values([metric,"最大回撤"],ascending=False).iloc[0]
                selected[f"{name}{limit}%"] = tuple(int(top[c]) for c in COLS)
    return selected


def main():
    candidates = []
    for w in grid(60):
        primary = evaluate(w,FIRST,CUT)
        if primary["最大回撤"]>=-.10:
            candidates.append(scenarios(w,FIRST,CUT))
    train = pd.DataFrame(candidates)
    picked = choose(train)
    rows = []
    for name,w in picked.items():
        for period,start,stop in [("前段",FIRST,CUT),("后段",CUT,None)]:
            rows.append(dict(候选=name,区间=period,**scenarios(w,start,stop)))
    print(save(rows,"validation").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
