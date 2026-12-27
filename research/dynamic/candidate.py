"""离线试算限仓风险平价。参数只影响本次模拟，输出包含历史目标和实际持仓。"""
import argparse
from dynamic import COLS, EXITS, capped, replay, run, study


def simulate(cap=.50, quarterly=False, gold_exit=False, brake=False):
    if not .27 <= cap <= 1:
        raise ValueError("上限须在 0.27 到 1 之间，AI 上限固定为 0.20")
    name = "限仓加降仓" if brake else "风险平价限仓"
    freq = "Q" if quarterly else "M"
    row, target, logs = run(name,cap=cap,freq=freq,omit=None if gold_exit else "黄金",detail=True)
    actual = replay(logs,target)
    before = capped(60,freq,0,0.,cap).loc[target.index].copy()
    before.columns = COLS
    report = before.add_prefix("基础_").join(target[COLS+["现金目标"]].rename(columns={"现金目标":"现金"}).add_prefix("目标_"))
    report = report.join(actual.add_prefix("实际_"))
    report["纳指停买"] = study.signals(**EXITS).loc[report.index,"纳指停买"]
    report["组合风险倍数"] = target.风险倍数
    report["净值"] = target.净值
    report["回撤"] = target.回撤
    return row, report.rename_axis("日期")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float,default=.50,help="单只基础目标上限，默认 0.50")
    parser.add_argument("--quarterly",action="store_true",help="每季更新基础目标，默认每月")
    parser.add_argument("--gold-exit",action="store_true",help="另加黄金回撤卖点")
    parser.add_argument("--brake",action="store_true",help="另加组合回撤降仓")
    parser.add_argument("--csv",help="将每日基础权重、目标和实际仓位写入指定路径")
    args = parser.parse_args()
    row, report = simulate(args.cap,args.quarterly,args.gold_exit,args.brake)
    print(f"更新频率 {'季度' if args.quarterly else '月度'}  单只上限 {args.cap:.0%}  "
          f"黄金卖点 {args.gold_exit}  组合降仓 {args.brake}")
    print(f"期末资产 {row['期末资产']:,.2f} 元  资金年化 {row['XIRR']:.2%}  "
          f"最大回撤 {row['最大回撤']:.2%}  成交 {row['交易笔数']} 笔")
    print("历史快照",report.index[-1].date(),"  纳指停买",report.纳指停买.iloc[-1])
    for code in COLS+["现金"]:
        key = "目标_"+code
        print(f"{code}  目标 {report[key].iloc[-1]:.2%}  实际 {report['实际_'+code].iloc[-1]:.2%}")
    if args.csv:
        report.to_csv(args.csv,encoding="utf-8-sig",float_format="%.10g")
