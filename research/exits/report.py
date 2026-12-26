"""Build the offline scenario calculator after study.py."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'results.csv')
market=pd.read_csv(root/'market.csv').iloc[-1]
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>纳指 ETF 溢价与卖出情景</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:980px;padding:30px 18px 60px;background:#f3f5f4;color:#152c36;font:16px/1.65 system-ui,sans-serif}
header,section{padding:clamp(18px,3vw,34px);border-radius:15px;margin-bottom:16px;background:white;border:1px solid #dee4e4}
header{background:#123440;color:white}h1,h2,p{margin:0 0 10px}h1{font-size:clamp(23px,4vw,34px)}h2{font-size:21px}
small,footer{font-size:14px;color:#52666e}header small{color:#99e3db}b{font-size:24px;color:#03665a;display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin:16px 0}
label,article{background:#f0f7f7;padding:12px;border-radius:9px}output{float:right;font-weight:bold}
input{width:100%;accent-color:#007569}button{border:1px solid #9cbdba;padding:7px 14px;border-radius:8px;background:white;color:#075855;cursor:pointer}
button[aria-pressed=true]{background:#075855;color:white}.scroll{overflow-x:auto}table{width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{white-space:nowrap;text-align:right;padding:9px;border-bottom:1px solid #e3eaea}td:first-child,th:first-child{text-align:left}
tbody tr:first-child{background:#e1f4ef;font-weight:bold}th{color:#52666e}#intro{font-size:15px;margin-top:14px}.warn{color:#913d24}
</style>
<header><small>ETF 策略研究　/　2022.04.01 — 2026.12.25</small><h1>纳指 ETF 的溢价回落，会损失多少？</h1>
<p>把场内价差与指数涨跌分开看。下面的计算假设基金净值、汇率和其他持仓保持不变。</p></header>
<section><h2>01　单独测算溢价风险</h2>
<small>默认采用 12 月 25 日收盘价 2.249 元和 12 月 24 日净值 1.869 元估算。可拖动滑块试算其他情景。</small>
<div class="grid">
<label>当前溢价<output id="p1"></output><input id="p" type="range" min="0" max="40" value="20.33" step=".01"></label>
<label>回落后溢价<output id="q1"></output><input id="q" type="range" min="0" max="40" value="0" step=".5"></label>
<label>纳指仓位<output id="w1"></output><input id="w" type="range" min="0" max="100" value="25" step=".5"></label>
<label>可承受损失<output id="r1"></output><input id="r" type="range" min=".5" max="8" value="2" step=".5"></label></div>
<div class="grid"><article>ETF 价格变化<b id="move"></b></article><article>组合变化<b id="hit"></b></article><article>每 10 万元盈亏<b id="loss"></b></article><article>该情景仓位上限<b id="cap"></b></article></div>
<small>ETF 价格变化 = (1 + 回落后溢价) / (1 + 当前溢价) − 1。仓位上限仅约束这一次价差变化引起的损失，不能限制组合总回撤。2% 是演示值。</small></section>
<section><h2>02　卖出规则与期末压力测试</h2>
<button id="b2" onclick="selectPlan('B2')">B2 · 含人工智能</button> <button id="b" onclick="selectPlan('B')">B · 原配置</button>
<p id="intro"></p><label style="display:block">重估期末溢价<output id="end1"></output><input id="end" type="range" min="0" max="40" value="0" step=".5"></label>
<div class="scroll"><table><thead><tr><th>季度再平衡上叠加</th><th>资金年化</th><th>最大回撤</th><th>期末资产</th><th>重估资产</th><th>重估后比基准</th></tr></thead><tbody id="body"></tbody></table></div>
<small>金额单位为元。滑块只改变最后两列，仅按持有的 513100 份额重估期末市值，不改变历史交易。资金年化和回撤均按原历史价格计算。</small></section>
<section><h2>03　如何读这些结果</h2>
<p>初始 10 万元，每月追加 3000 元，共投入 26.8 万元。月初用可用资金补低配，季度首个交易日按目标调仓。计入整手、最低佣金、滑点与 2% 现金年化。</p>
<p>估值规则用 QQQ 估算市盈率和中证人工智能滚动市盈率，达到过去 60 个月第 90 百分位时相应目标减半，回到第 70 百分位或以下恢复。信号间隔一个完整月后使用。</p>
<p>溢价按滞后净值估算，取 5 日中位数，达到 15% 停买并按各行设定减仓，回到 5% 或以下解除。月度风险规则独立计算，按月初估算溢价归零的情景限制纳指目标。</p>
<p class="warn">样本只有一次 15% 溢价触发，结束时仍未解除。人工智能和纳指估值减仓各触发两次。历史结果对执行日敏感，不能推断未来收益或保证成交。</p></section>
<footer>本地离线计算 · 数据快照截止 2026-12-25 · 详细来源和限制见研究包 README.md</footer>
<script>
const rows=DATA, el=id=>document.getElementById(id), v=id=>Number(el(id).value)/100,
pct=x=>(x*100).toFixed(2)+'%',money=x=>Math.round(x).toLocaleString('zh-CN');
let plan='B2';
function calc(){
 for(const id of ['p','q','w','r','end'])el(id+'1').textContent=pct(v(id));
 const change=(v('q')-v('p'))/(1+v('p')),hit=v('w')*change;
 for(const [k,n] of Object.entries({move:pct(change),hit:pct(hit),loss:money(hit*100000)+' 元',cap:change<0?pct(Math.min(1,-v('r')/change)):'无损失约束'}))el(k).textContent=n;
 const group=rows.filter(x=>x.方案===plan), priceDiff=NAV*(1+v('end'))-LAST;
 const mark=x=>x.期末资产+x.纳指份额*priceDiff;
 el('body').innerHTML=group.map(x=>'<tr>'+[x.规则==='季度'?'基准':x.规则.replace('AI_PE','人工智能PE'),pct(x.XIRR),pct(x.最大回撤),money(x.期末资产),money(mark(x)),money(mark(x)-mark(group[0]))].map(d=>'<td>'+d+'</td>').join('')+'</tr>').join('');
}
function selectPlan(x){
 plan=x;
 el('b2').setAttribute('aria-pressed',String(x==='B2'));el('b').setAttribute('aria-pressed',String(x==='B'));
 el('intro').textContent=(x==='B2'?'纳指 25%，人工智能 10%':'纳指 35%')+'，红利低波 35%，黄金 30%。';
 calc();
}
document.querySelectorAll('input').forEach(x=>x.addEventListener('input',calc));selectPlan('B2')
</script></html>"""
(root/'premium.html').write_text(html.replace('DATA',df.to_json(orient='records',force_ascii=False)).replace('NAV',str(market.nav513100)).replace('LAST',str(market['513100'])),encoding='utf-8')
