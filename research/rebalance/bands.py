"""在限仓组合上比较定期调仓与偏离阈值。占比用小数，命令行阈值用百分点。"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"bonds"))
import bonds as b

FUNDS = ("现金","10年")
SIGNALS = b.SIGNALS[b.dyn.CODES[:2]].to_numpy()
SWITCH = np.zeros((len(b.DATES),5),bool)
SWITCH[1:,:2] = SIGNALS[1:]!=SIGNALS[:-1]


@dataclass(frozen=True)
class Policy:
    freq: str = "M"
    band: float = 0.
    topup: bool = False
    guard: bool = False
    all_caps: bool = False

    def __post_init__(self):
        if self.freq not in ("M","Q") or not 0<=self.band<=.20:
            raise ValueError("调仓频率或阈值错误")

    def masks(self,k,first,month,quarter,delta,goal):
        """delta 是按前收盘与含新入金资产估算的目标权重减实际权重。"""
        if first:
            return np.ones(5,bool),np.ones(5,bool)
        review = month if self.freq=="M" else quarter
        eligible = SWITCH[k] | (review & (np.abs(delta)>=self.band-1e-12))
        sell = eligible.copy()
        buy = eligible.copy()
        if self.topup and month:
            buy[:] = True
        if (self.guard or self.all_caps) and month:
            # 红利已超上限时额外卖回目标。国债目标归零时不保留残仓。
            sell[2] |= goal[2]-delta[2]>.35+1e-12
            sell[4] |= goal[4]==0.
            if self.all_caps:
                sell[:4] |= goal[:4]-delta[:4]>np.array([.50,.20,.35,.50])+1e-12
        return sell,buy

    @property
    def name(self):
        name = ("月" if self.freq=="M" else "季")+f"{self.band*100:g}"
        return name+("补" if self.topup else "")+("全限" if self.all_caps else "限" if self.guard else "")


def run(fund="现金", policy=None, *, detail=False, **options):
    if fund not in FUNDS:
        raise ValueError("请选择现金或10年国债")
    r,t,orders = b.simulate("超额",.35,0.,fund,policy=policy,detail=True,**options)
    gap = t[["实际"+x for x in b.NAMES]].to_numpy()-t[["目标"+x for x in b.NAMES]].to_numpy()
    # 现金及未到账应收合计作为剩余权重。偏差是六类资产权重绝对差之和的一半。
    drift = (np.abs(gap).sum(axis=1)+np.abs(gap.sum(axis=1)))/2
    result = dict(防守=fund,规则=policy.name if policy else "原规则",
                  开始=r["开始"],结束=r["结束"],投入=r["投入"],期末资产=r["期末资产"],
                  XIRR=r["XIRR"],最大回撤=r["最大回撤"],谷底=r["谷底"],年化波动=r["年化波动"],
                  笔数=len(orders),交易日数=orders.日期.nunique(),卖出笔数=(orders.份额<0).sum(),
                  成交额=(orders.份额.abs()*orders.价格).sum(),费用=r["费用"],
                  红利峰值=r["红利实际峰值"],超40天数=r["超40天数"],现金均值=r["现金均值"],
                  AI峰值=t.实际AI.max(),AI超20天数=(t.实际AI>.2+1e-10).sum(),
                  平均偏离=drift.mean(),国债均值=r["国债实际均值"],期末纳指份额=r["期末纳指份额"])
    if not detail:
        return result
    t["组合偏离"] = drift
    return result,t,orders


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fund",choices=FUNDS,default="现金")
    parser.add_argument("--freq",choices=("M","Q"),default="M")
    parser.add_argument("--band",type=float,default=3.,help="绝对偏离，3 代表 3 个百分点")
    parser.add_argument("--topup",action="store_true",help="每月允许补买所有低配品种")
    parser.add_argument("--guard",action="store_true",help="月初红利超过35%%时卖回目标，国债零目标时清仓")
    parser.add_argument("--all-caps",action="store_true",help="含 --guard，月初检查原四只 ETF 的所有目标上限")
    parser.add_argument("--original",action="store_true",help="沿用原规则，忽略频率和阈值选项")
    parser.add_argument("--out",help="输出文件名前缀")
    args = parser.parse_args()
    policy = None if args.original else Policy(args.freq,args.band/100,args.topup,args.guard,args.all_caps)
    row,table,orders = run(args.fund,policy,detail=True)
    print(pd.Series(row).to_string())
    if args.out:
        table.to_csv(args.out+"_daily.csv",encoding="utf-8-sig",float_format="%.10g")
        orders.to_csv(args.out+"_orders.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
