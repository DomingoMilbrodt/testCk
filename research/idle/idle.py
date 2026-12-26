"""减仓资金用途实验。根目录运行 python research/idle/idle.py。"""
from pathlib import Path
from math import ceil
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "gold"))
from gold import PRICE, factor, study

prices = pd.read_csv(ROOT / "prices.csv", index_col=0, parse_dates=[0])
assert prices.index.equals(study.dates)
distributions = pd.read_csv(ROOT / "dividends.csv", dtype={"code":str}, parse_dates=["ex","payment"])
assert (distributions.payment > distributions.ex).all()
assert distributions.ex.isin(prices.index).all() and distributions.payment.isin(prices.index).all()
assert not distributions.duplicated(["code","ex"]).any()
FUNDS = list(prices.columns)
DATES = prices.index
CASH = {"零息":0., "现金1%":.01, "现金2%":.02}
GOLD = factor(PRICE, "drawdown", 120, .10, "日", 2/3)
HALF = factor(PRICE, "drawdown", 120, .10, "日", .5)
EXITS = study.rules["AI_PE与溢价减半"]
PLANS = {"B2综合":("B2",EXITS,GOLD), "B2黄金减半":("B2",EXITS,HALF),
         "B2仅黄金":("B2",{},GOLD), "B2估值溢价":("B2",EXITS,None),
         "B纳指溢价":("B",study.rules["溢价减半"],None)}
QUOTES = {c:prices[c].to_numpy() for c in FUNDS}
DIV = {c:{row.ex:(row.payment,row.per_share) for row in
          distributions[distributions.code==c].itertuples()} for c in FUNDS}


class Reserve:
    """独立的整手现金管理持仓。主组合在卖出后、买回前调用 release。"""
    def __init__(self, code, start, buffer=0, commission=.0003, minimum=5, spread=.0002):
        self.code = code
        self.idx = start - 1
        self.qty = 0
        self.pending = {}
        self.buffer = buffer
        self.commission, self.minimum, self.spread = commission, minimum, spread
        self.logs = []
        self.market = []
        self.needs = []
        self.income = self.fees = self.cost = 0.

    def fee(self, value):
        return max(self.minimum, self.commission*value) + self.spread*value if value else 0.

    def open_day(self, dt):
        self.idx += 1
        assert DATES[self.idx] == dt
        self.dt = dt
        self.prev, self.price = QUOTES[self.code][self.idx-1:self.idx+1]
        yesterday = (self.qty*self.prev if self.qty else 0.) + sum(self.pending.values())
        paid = self.pending.pop(dt, 0.)
        if self.qty and dt in DIV[self.code]:
            pay, amount = DIV[self.code][dt]
            self.pending[pay] = self.qty * amount
            self.income += self.qty * amount
        self.sold = 0.
        return yesterday, paid

    def execute(self, units):
        assert units and units % 100 == 0 and units+self.qty >= 0
        value = units*self.price
        fee = self.fee(abs(value))
        self.qty += units
        self.fees += fee
        self.cost += value+fee
        self.logs.append((self.dt, units, self.price, fee, self.qty))
        return value+fee

    def release(self, shortage, reduced):
        if not self.qty or (reduced and shortage<=0):
            return 0.
        lots = self.qty//100
        if reduced:
            lots = min(lots, ceil(shortage/(100*self.prev)))
            if lots*100*self.prev-self.fee(lots*100*self.prev)<shortage:
                lots = min(self.qty//100, lots+1)
        self.sold = -self.execute(-100*lots)
        return self.sold

    def invest(self, cash, reduced):
        # 记录主组合买入中依赖当日卖出现金管理品种的部分。
        if self.sold:
            if self.sold > cash+1e-6:
                self.needs.append((self.dt, self.sold-cash))
            return 0.
        if not reduced or not np.isfinite(self.prev):
            return 0.
        available = max(cash-self.buffer,0)
        units = int(available/self.prev//100)*100
        while units and units*self.price + self.fee(units*self.price)>available:
            units -= 100
        return self.execute(units) if units else 0.

    def close_day(self, cash):
        assert cash>=-1e-6 and self.qty>=0
        value = self.qty*self.price if self.qty else 0.
        self.market.append(value)
        return value + sum(self.pending.values())


def simulate(plan, code, start=61, stop=None, residual=0., **options):
    if code not in FUNDS and code not in CASH:
        raise ValueError(code)
    account, params, scale = PLANS[plan]
    sleeve = Reserve(code,start,**options) if code in FUNDS else None
    row, orders, nav = study.run(account, code, params, start, stop, rate=CASH.get(code,residual),
                                details=True, gold_factor=scale, reserve=sleeve)
    assert np.isfinite(nav).all() and np.isfinite(row["期末资产"])
    row["方案"] = plan
    row["核心费用"] = row.pop("费用")
    row["核心卖出笔数"] = row.pop("卖出笔数")
    row["闲资费用"] = sleeve.fees if sleeve else 0.
    row["闲资交易笔数"] = len(sleeve.logs) if sleeve else 0
    row["期末闲资ETF市值"] = sleeve.market[-1] if sleeve else 0.
    row["日均闲资ETF市值"] = np.mean(sleeve.market) if sleeve else 0.
    row["闲资分红"] = sleeve.income if sleeve else 0.
    row["闲资ETF净贡献"] = sleeve.market[-1]+sleeve.income-sleeve.cost if sleeve else 0.
    row["需当日回款天数"] = len(sleeve.needs) if sleeve else 0
    row["最大单日回款需求"] = max((v for d,v in sleeve.needs),default=0.) if sleeve else 0.
    row["清算闲资后资产"] = row["期末资产"]-(sleeve.fee(sleeve.market[-1]) if sleeve else 0.)
    return row, sleeve


def write(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / (name+".csv"),index=False,encoding="utf-8-sig")
    return df


def horizons():
    # 所有品种使用相同起点，按一手含双边费用计算，除息日买入没有本次分红。
    common = prices.dropna()
    rows = []
    for code in FUNDS:
        p = common[code]
        accrued = pd.Series(0.,index=p.index)
        for dt, (_, amount) in DIV[code].items():
            if dt in accrued.index:
                accrued.loc[dt] = amount
        accrued = accrued.cumsum()
        fee = np.maximum(5, p*100*.0003)+p*100*.0002
        for n in [5,20,60,120,240]:
            gross = (p.diff(n)+accrued.diff(n))*100
            valid = (gross-fee-fee.shift(n)).dropna()
            free = (gross-.02*(p+p.shift(n))).dropna()
            rows.append(dict(代码=code,持有交易日=n,样本数=len(valid),盈利占比=(valid>0).mean(),
                             最差每手=valid.min(),中位每手=valid.median(),最好每手=valid.max(),
                             最差结束日=valid.idxmin(),免佣盈利占比=(free>0).mean(),免佣中位每手=free.median()))
    write(rows,"horizons")


def main():
    rows,logs,needs,variants,windows = [],[],[],[],[]
    for plan in PLANS:
        for code in [*CASH,*FUNDS]:
            row, sleeve = simulate(plan,code)
            if code=="零息":
                baseline = row["期末资产"]
            row["相对零息"] = row["期末资产"]-baseline
            rows.append(row)
            if sleeve:
                logs.extend([(plan,code,*t) for t in sleeve.logs])
                needs.extend([(plan,code,*t) for t in sleeve.needs])
    x = write(rows,"results")
    print(x.loc[x.方案=="B2综合",["规则","期末资产","XIRR","最大回撤","相对零息","闲资ETF净贡献","闲资费用","需当日回款天数","最大单日回款需求"]].round(5).to_string(index=False),flush=True)
    ref = x.query("方案=='B2综合' and 规则=='现金2%'").iloc[0]
    assert abs(ref.期末资产-450061.60387)<.01
    write(pd.DataFrame(logs,columns=["方案","代码","交易日","份额","成交价","费用","剩余份额"]),"orders")
    write(pd.DataFrame(needs,columns=["方案","代码","交易日","所需当日回款"]),"liquidity")
    for name,opt in {"标准":{}, "免佣":dict(commission=0,minimum=0),
                     "留一万元":dict(buffer=10000),"留三万元":dict(buffer=30000),
                     "余款1%":dict(residual=.01),"余款2%":dict(residual=.02),"滑点10基点":dict(spread=.001)}.items():
        for c in FUNDS:
            variants.append(dict(假设=name,**simulate("B2综合",c,**opt)[0]))
    write(variants,"sensitivity")
    equal_rate = []
    for d in DATES[61:][~DATES[61:].to_period("M").duplicated()]:
        end = d.to_period("M")+24
        if end > DATES[-1].to_period("M"):
            break
        for c in [*CASH,*FUNDS]:
            windows.append(simulate("B2综合",c,DATES.get_loc(d),DATES.searchsorted(end.start_time))[0])
        for base in ["现金1%","现金2%"]:
            for c in FUNDS:
                trial = simulate("B2综合",c,DATES.get_loc(d),DATES.searchsorted(end.start_time),
                                 residual=CASH[base])[0]
                equal_rate.append(dict(开始=d,利率基准=base,代码=c,期末资产=trial["期末资产"]))
    rolling = write(windows,"windows")
    fair = pd.DataFrame(equal_rate)
    cash_values = rolling[rolling.规则.isin(CASH)][["开始","规则","期末资产"]].rename(
        columns={"规则":"利率基准","期末资产":"现金期末资产"})
    fair = fair.merge(cash_values,on=["开始","利率基准"],validate="many_to_one")
    assert len(fair)==33*2*len(FUNDS)
    fair["差额"] = fair.期末资产 - fair.现金期末资产
    write(fair,"matched")
    assert rolling["开始"].nunique()==33
    stats = []
    for base in CASH:
        mat = rolling.pivot(index="开始",columns="规则",values="期末资产")
        for c in FUNDS:
            diff = mat[c]-mat[base]
            stats.append(dict(基准=base,代码=c,领先=(diff>1e-6).sum(),
                              持平=(diff.abs()<=1e-6).sum(),落后=(diff< -1e-6).sum(),
                              差额中位数=diff.median(),最差差额=diff.min(),最好差额=diff.max()))
    write(stats,"rolling")
    horizons()


if __name__=="__main__":
    main()
