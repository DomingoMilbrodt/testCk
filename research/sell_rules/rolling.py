from sell_check import prices,run,out,methods,weights,pd
dates=prices.index[61:]
rows=[]
for d in dates[~dates.to_period('M').duplicated()]:
    stop=d.to_period("M")+24
    if stop>dates[-1].to_period("M"): break
    frame=prices.iloc[prices.index.get_loc(d)-61:prices.index.searchsorted(stop.start_time)]
    for plan in weights:
        for rule in methods:
            stats,_,_=run(frame,plan,rule)
            rows.append(stats)
x=pd.DataFrame(rows)
x.to_csv(out/'rolling.csv',index=False,encoding='utf-8-sig')
for plan in weights:
    y=x[x['方案']==plan]
    for col in ['XIRR','最大回撤']:
        m=y.pivot(index='起始日',columns='规则',values=col)
        dif=m.sub(m['季度5个百分点'],axis=0)
        print(plan,col,len(m),pd.DataFrame(dict(median=m.median(),delta=dif.median(),better=(dif>1e-8).sum(),tied=(dif.abs()<1e-8).sum(),worse=(dif< -1e-8).sum())).round(5).to_string())
