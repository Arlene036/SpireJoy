<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpireJoy · V5 抓牌复盘</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--gold:#ffd087;--mint:#a6e4c3;--muted:#b2c9c4;--line:#33534f}
body{background:#0e211f;color:#fff5df;font:16px/1.65 system-ui,sans-serif;margin:0 auto;padding:26px;max-width:1270px}
header,nav,.bar{display:flex;align-items:center;gap:12px;justify-content:space-between;flex-wrap:wrap}
header{color:var(--gold);font-weight:650;letter-spacing:.06em;border-bottom:1px solid var(--line);padding-bottom:13px}
a,b,strong{color:var(--gold)}a{text-decoration:none}h1,h2,p{margin:.5em 0}h1{font-size:clamp(28px,4vw,40px)}
h2{font-size:23px}h3{font-size:16px;margin:1.2em 0 .4em}
small,.sub{color:var(--muted);font-size:14px}
button,select{background:#203f3a;color:inherit;border:1px solid #41645e;border-radius:9px;padding:8px 13px;font:inherit;cursor:pointer}
button[aria-pressed=true],button:hover,select:focus{border-color:var(--gold);color:var(--gold)}
button:disabled{opacity:.4;cursor:default}
main{display:grid;grid-template-columns: minmax(350px, .95fr) minmax(0,1.2fr);gap:24px;margin:22px 0}
section{background:#162f2c;border-radius:16px;padding:20px;align-self:start;min-width:0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:9px 4px;border-bottom:1px solid var(--line)}
th{font-size:14px;color:var(--muted)}th:first-child,td:first-child{text-align:left}
td small{display:block;font-size:12px}td button{background:transparent;border-color:transparent;padding:4px}
tr.active{background:#24453e}td:nth-child(3){color:var(--mint)}
.tag{background:#284a44;padding:3px 8px;display:inline-block;margin:0 5px 7px 0;border-radius:5px}
.up{color:var(--mint)}.selected{outline:1px solid var(--gold);color:var(--gold)}
details{padding-top:8px}summary{cursor:pointer}details div{padding-top:10px}
#filter{width:100%}#pager{margin:16px 0} .muted{color:var(--muted)}
@media(max-width:880px){main{grid-template-columns:1fr}body{padding:14px}section{padding:14px}}
@media(max-width:450px){body{font-size:14px}th,td{padding:7px 2px}section{padding:10px}th{font-size:12px}}
#priorBox{border:1px solid #557d71;background:#102824;padding:14px;border-radius:10px;margin:18px 0}
#priorBox h3{margin:0 0 8px}#strength{accent-color:var(--gold);width:100%;margin:12px 0}
#priorBox button{font-size:14px;padding:5px 10px}
#first{color:var(--mint);font-weight:700;font-size:19px}
#priorBox p{margin-bottom:0}
</style>
<header><span>SPIREJOY　/　V5　·　A10</span>__LINK__<a href="blind.html">胜局盲评 ↗</a></header>
<nav><h1>这张牌，什么时候拿？</h1><div><button id="Silent">猎人</button> <button id="Ironclad">战士</button></div></nav>
<p id="caption" class="sub"></p>
<main><section><table><thead><tr><th>选牌</th><th>原版</th><th>V5</th><th>社区</th></tr></thead><tbody id="rates"></tbody></table>
<p class="sub">分子是抓取次数。分母对 AI 是出现过这张牌的奖励界面，对社区是非商店记录里的出现次数。社区数据来自 Spire Codex，只用于对照。</p>
<p class="sub">复盘选取每幕“拿了”和“没拿”各自最先遇到的 4 个案例，包含败局。上表使用全部样本。</p>
</section><section id="detail"></section></main>
<script>
const data=__REPORT__, $=id=>document.getElementById(id)
let role='Silent',index=0,i=0,filter=location.hash==='#picks'?'yes':'all'
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const group=xs=>xs.map(([k,n])=>'<span class="tag '+(k.endsWith('+')?'up':'')+'">'+esc(k)+(n>1?' ×'+n:'')+'</span>').join('')
const metric=(r,k)=>r[k+'_offered']!=='0'?((Number(r[k+'_pick_rate'])*100).toFixed(1)+'%<small>'+r[k+'_taken']+' / '+r[k+'_offered']+'</small>'):'—'
function draw(){
 for(const id of Object.keys(data.by_role))$(id).setAttribute('aria-pressed',id===role)
 const cards=data.by_role[role],card=cards[index],name=esc(card.name)
 $('caption').textContent='每个角色 '+data.n+' 个配对起点 · 点击牌名，查看选牌前的牌组、遗物、候选项和后续抓牌。'
 $('rates').innerHTML=cards.map(({name,rates},j)=>'<tr class="'+(j===index?'active':'')+'"><td><button aria-pressed="'+(j===index)+'" onclick="choose('+j+')">'+esc(name)+'</button></td>'+['instinct','v5','community'].map(k=>'<td>'+metric(rates,k)+'</td>').join('')+'</tr>').join('')
 const rows=card.cases.filter(x=>filter==='all'||x.picked===(filter==='yes'))
 let html='<h2>'+name+' · V5 实战</h2><select id="filter" aria-label="抓牌筛选"><option value="all">全部案例</option><option value="yes">只看拿了的局面</option><option value="no">只看没拿的局面</option></select>'
 const x=rows[i]
 if(!x) html+='<p>这组没有符合条件的局面。</p>'
 else{
  html+='<div class="bar" id="pager"><button onclick="move(-1)" '+(i===0?'disabled':'')+'>← 上一例</button><span>'+(i+1)+' / '+rows.length+'</span><button onclick="move(1)" '+(i+1===rows.length?'disabled':'')+'>下一例 →</button></div>'
  html+='<h2>第 '+x.act+' 幕 · 第 '+x.floor+' 层　<b>'+x.size+' 张</b></h2><p>生命 '+x.hp+' / '+x.max+'　金币 '+x.gold+'　Boss '+esc(x.boss.join('、')||'未记录')+'</p>'+group(x.deck)
  html+='<p class="sub">遗物　'+esc(x.relics.join('、')||'无')+'<br>药水　'+esc(x.potions.join('、')||'无')+'</p><h3>可选动作 · 金框是 V5 的选择</h3>'
  html+=x.alternatives.map((a,j)=>'<span class="tag '+(j===x.chosen?'selected':'')+'">'+esc(a)+'</span>').join('')
  html+='<p>原版在这个局面会选 <b>'+esc(x.alternatives[x.teacher])+'</b>。<br><small>这是在 V5 当前牌组上重新打分，原版独立爬塔可能不会走到这里。</small></p>'
  if(x.gain){
   html+='<div id="priorBox"><h3>同一局面，各选项如何打分？</h3><table><thead><tr><th>选项</th><th>原有头</th><th>续局增量</th><th>原版项</th><th>总分</th></tr></thead><tbody>'
   const num=v=>v.toFixed(3)
   for(let k=0;k<x.raw.length;k++){
    const score=x.raw[k]+x.gain[k]+x.bound[k]
    html+='<tr class="'+(k===x.chosen?'active':'')+'"><td>'+esc(x.alternatives[k])+'</td>'+[x.raw[k],x.gain[k],x.bound[k],score].map(v=>'<td>'+num(v)+'</td>').join('')+'</tr>'
   }
   const without=x.raw.map((v,k)=>v+x.bound[k])
   const alt=without.indexOf(Math.max(...without))
   html+='</tbody></table><p class="sub">总分取最高项。关闭续局增量时，首选为 <b>'+esc(x.alternatives[alt])+'</b>。此处仅重算本次选择。分数经过四舍五入，不能当作胜率。</p></div>'
  }
  if(x.own)html+='<div id="priorBox"><h3>同一局面，改变原版权重会怎样？</h3><div class="bar"><label for="strength">原版抓牌分数权重 <b id="alpha"></b></label><output id="first" aria-live="polite"></output></div><input type="range" min="0" max="1" step="any" id="strength"><div class="bar"><button type="button" id="off">独立打分</button><button type="button" id="actual">还原实战</button><button type="button" id="full">完整叠加</button></div><p class="sub">固定新网络的分数，改变原版分数的系数。100% 时两者相加。下方仍展示实战记录，不会重跑后续对局。</p></div>'
  if('discard_count' in x){
   html+='<h3>谋划专家与弃牌</h3><p>拿牌前带弃牌标记的牌　<b>'+x.discard_count+' / '+x.size+'</b>（'+(100*x.discard_count/x.size).toFixed(1)+'%）</p>'
   if(x.picked)html+='<p>打出谋划专家后，同场观察到弃牌自动出牌匹配 <b>'+x.links+'</b> 次。</p><p class="sub">匹配只能说明事件顺序。无法确定都由这张牌触发，结束战斗时也可能漏记。</p>'
  }
  html+='<h3>之后的奖励选牌</h3>'+(x.next.map(([f,k])=>'<span class="tag">'+f+' 层 '+esc(k)+'</span>').join('')||'没有后续记录')
  html+='<p><b>'+(x.won?'通关':'止步第 '+x.end+' 层')+'</b>　'+(x.won?esc(x.tags.join(' · ')||'无规则高光'):'')+'</p>'
  html+='<p>'+name+' 后续见手 '+x.hands+' 回合，主动打出 '+x.plays+' 次，其中 Boss 战 '+x.boss_plays+' 次。</p><p class="sub">按同名牌统计，包括原有或之后获得的副本。主动打出次数无法衡量所有被动效果。</p>'
  html+='<details><summary>终局牌组 · '+x.final.reduce((n,p)=>n+p[1],0)+' 张</summary><div>'+group(x.final)+'</div></details>'
 }
 $('detail').innerHTML=html
 if(x&&x.own){
  const slider=$('strength')
  function update(a){
   slider.value=a
   const values=x.own.map((v,j)=>Math.fround(v+Math.fround(Math.fround(a)*x.prior[j])))
   const choice=values.indexOf(Math.max(...values))
   $('alpha').textContent=(a*100).toFixed(2)+'%'
   $('first').textContent='首选　'+x.alternatives[choice]
   $('first').dataset.match=String(choice===x.chosen)
  }
  slider.oninput=()=>update(+slider.value)
  $('off').onclick=()=>update(0)
  $('actual').onclick=()=>update(data.scale)
  $('full').onclick=()=>update(1)
  update(data.scale)
 }
 $('filter').value=filter
 $('filter').onchange=e=>{filter=e.target.value;i=0;draw()}
}
function choose(j){index=j;i=0;filter='all';draw()}
function move(step){i+=step;draw()}
for(const id of Object.keys(data.by_role))$(id).onclick=()=>{role=id;choose(0)}
draw()
</script></html>
