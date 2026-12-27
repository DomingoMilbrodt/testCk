"""仅替换 2026 年 2 月 3 日至 26 日的四只 ETF 收盘价，压力情景与历史结果分开。"""
from unittest.mock import patch
import numpy as np
import pandas as pd
from dips import D, b, c, run, ROOT

ANCHOR = D.get_loc(pd.Timestamp("2026-02-02"))
FUTURE = slice(ANCHOR+1,ANCHOR+13)
PATHS = {"持续下跌":[.98]*12, "先跌后修复":[.98]*6+[1/.98]*6, "直接反弹":[1.01]*12}
RULES = ["不加仓","立即","分档","分时","反弹"]


def scenarios():
    # 全段在月内，原目标与单品风控状态保持不变。
    assert not c.MONTH[FUTURE].any()
    assert np.all(c.BASE[FUTURE]==c.BASE[ANCHOR])
    rows = []
    for label,ratios in PATHS.items():
        px = b.PRICE["511010"].copy()  # 纯现金方案的四只基金行情，最后一列国债不交易
        px[FUTURE,:4] = px[ANCHOR,:4]*np.cumprod(ratios)[:,None]
        with patch.dict(b.PRICE,{"511010":px}):
            for method in RULES:
                r,t,o = run("红利余款",method,detail=True,stop=FUTURE.stop,enabled_from=FUTURE.start)
                part = t.loc[D[ANCHOR]:]
                change = part.净值.iloc[-1]/part.净值.iloc[0]-1
                if method=="不加仓":
                    base = change
                    starting = t.loc[:D[ANCHOR]]
                else:
                    pd.testing.assert_frame_equal(t.loc[:D[ANCHOR]],starting)
                fills = o[(o.日期>D[ANCHOR])&(o.份额>0)]
                rows.append(dict(情景=label,方式=method,起算收盘=D[ANCHOR],结束=D[FUTURE][-1],
                                 四只同步涨跌=np.prod(ratios)-1,期间收益=change,相比不买=change-base,
                                 前高以来最深回撤=part.回撤.min(),最大释放档=part.已释放档数.max(),
                                 期间买入额=(fills.价格*fills.份额).sum()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    result = scenarios()
    result.to_csv(ROOT/"synthetic.csv",encoding="utf-8-sig",index=False,float_format="%.10g")
    print(result[["情景","方式","期间收益","相比不买","前高以来最深回撤","最大释放档","期间买入额"]].round(5).to_string(index=False))
