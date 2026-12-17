<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpireJoy · 同局面分叉复盘</title>
<style>
:root{color-scheme:dark;--paper:#f1f0de;--amber:#f7c474;--tint:#a4c1b6;--green:#aff2b1;--stroke:#34544d}
*{box-sizing:border-box}body{margin:0;color:var(--paper);background:#0f2220;font:16px/1.6 system-ui,"PingFang SC",sans-serif}
main{max-width:1040px;padding:30px clamp(12px,4vw,45px) 100px;margin:auto}
header,nav,.wrap{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
header{justify-content:space-between;letter-spacing:.06em;font-size:15px;color:var(--amber)}
h1{margin:.45em 0 0;font-size:clamp(28px,4vw,40px)}h2{font-size:21px;margin:12px 0}
p,small{color:var(--tint)}p{margin:5px 0 13px}small{font-size:14px}b{color:var(--amber)}
select,input,button{background:#1d3832;font:inherit;color:inherit;padding:10px 12px;border:1px solid #52746b;border-radius:9px;min-width:0;max-width:100%}
select,button,summary{cursor:pointer}input{flex:1;min-width:145px}select#list{width:100%;margin:10px 0}
button:hover{background:#385649}button[aria-pressed=true]{background:var(--amber);color:#1e302a;border-color:var(--amber)}
section{border:1px solid var(--stroke);border-radius:16px;padding:clamp(13px,2.4vw,23px);background:#19332d;margin:16px 0}
.chip{display:inline-block;padding:3px 9px;border-radius:6px;background:#284941}.up{color:var(--green)}.rel{color:var(--amber);background:#3b4634}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid var(--stroke);padding:10px 4px}
th{font-weight:500;font-size:14px;color:var(--tint)}td:first-child,th:first-child{text-align:left}
summary{color:var(--paper);padding:9px 1px}details{margin-top:10px;border-top:1px solid var(--stroke)}
.line{display:grid;grid-template-columns:44px 1fr;gap:4px;padding:8px 2px;border-top:1px dotted #48665d;overflow-wrap:anywhere}
.line span{display:inline-block}h3{font-size:15px;color:var(--tint);font-weight:500;margin:15px 0 7px}
#repeats{margin:14px 0;gap:6px}#repeats button{flex:1;padding:7px 3px}#empty{margin:25px 0}
:focus-visible{outline:2px solid var(--amber);outline-offset:2px}
@media(max-width:570px){body{font-size:14px}table button{font-size:14px;padding:6px 9px}td,th{font-size:13px;padding:7px 2px}small{font-size:13px}nav{gap:5px}nav select{padding:9px 7px}}
</style>
<main>
<header><span>◆　SPIREJOY　 /　A10</span><span>V9.1　探索复盘</span></header>
<h1>同一个局面，换张牌会怎样？</h1>
<p>每个选项都试 4 次。第一次选择由实验指定，后续由更新前的 AI 自主抓牌、删牌和战斗。结果只代表这个局面。</p>
<nav>
<select id="role" aria-label="角色"><option value="">两个角色</option><option value="Silent">猎人</option><option value="Ironclad">战士</option></select>
<select id="source" aria-label="数据来源"><option value="">全部分叉</option><option value="train">训练</option><option value="probe">补测</option></select>
<input id="search" type="search" placeholder="搜索候选牌名" aria-label="搜索候选牌名">
</nav>
<select id="list" aria-label="选择抓牌局面"></select>
<small id="info"></small>
<div id="content"></div>
<small>训练分叉与补测分开展示，补测没有参与训练。牌数为永久牌组张数。自动分 WS 在失败时为 0，通关时取第三幕 Boss 战的构筑兑现分。4 条分支共享一个起点。后续路线可能改变，分差不能直接归因给一张牌。</small>
</main>
<script>
const bank=__DATA__,names={Silent:"猎人",Ironclad:"战士"},src={train:"训练",probe:"补测"},$=k=>document.getElementById(k)
const el=(tag,content="",cls="")=>{let d=document.createElement(tag);d.textContent=content;d.className=cls;return d}
const size=d=>d.reduce((s,[_,n])=>s+n,0)
const chips=(lst,rel=false)=>{let d=el("div","","wrap");for(const [x,n] of lst)d.append(el("span",x+(n>1?" ×"+n:""),"chip "+(rel?"rel":x.endsWith("+")?"up":"")));return d}
const basic=r=>names[r.role]+"　"+src[r.source]+" · 第 "+r.act+" 幕　"+r.floor+" 层"

let id=0,choice=0,rep=0,check=false
function render(){
 const item=bank[id],r=check?{...item,actions:item.confirm}:item,box=$("content"),head=el("section")
 box.replaceChildren(head)
 head.append(el("h2",basic(r)+"　"+size(r.before)+" 张"),chips(r.before),el("h3","拿牌前的遗物"),chips(r.relics.map(x=>[x,1]),true))
 if(item.confirm){
  const tabs=el("nav");tabs.id="verify"
  for(const [k,label] of [[false,"训练 · 4 次"],[true,"复测 · 4 次"]]){
    const b=el("button",label);b.setAttribute("aria-pressed",check===k)
    b.onclick=()=>{check=k;rep=0;render()};tabs.append(b)
  }
  box.append(tabs,el("small","复测使用相同游戏起点和模型，重新采样后续操作。复测结果未参与训练。"))
 }
 const t=el("table"),tr=el("tr")
 for(const c of ["点选分支","胜场","平均 WS","打出过","自动出牌"])tr.append(el("th",c))
 t.append(tr)
 r.actions.forEach((a,i)=>{
   const line=el("tr"),first=el("td"),b=el("button",a.card)
   b.setAttribute("aria-pressed",i===choice);b.onclick=()=>{choice=i;render()};first.append(b)
   const count=a.runs.filter(x=>x.casts>0).length,auto=a.runs.reduce((s,x)=>s+x.auto_after,0)
   const skip=a.card==="跳过"
   line.append(first,el("td",a.runs.filter(x=>x.won).length+"/4"),el("td",(a.runs.reduce((s,x)=>s+x.value,0)/4).toFixed(3)),el("td",skip?"—":count+"/4"),el("td",skip?"—":auto))
   t.append(line)
 })
 const section=el("section");section.append(el("h2","自然采样选了 "+r.actions[r.natural].card),t,el("p","打出过按第三幕 Boss 日志中出现同名牌的续局数统计。自动出牌列统计打出后，同战中弃牌后自动打出的累计次数，包含其他组件触发的情况。"))
 const a=r.actions[choice],run=a.runs[rep],nav=el("nav","","wrap")
 nav.id="repeats"
 a.runs.forEach((x,i)=>{const b=el("button","第 "+(i+1)+" 次 · "+(x.won?"胜":"败"));b.setAttribute("aria-pressed",i===rep);b.onclick=()=>{rep=i;render()};nav.append(b)})
 section.append(nav,el("h2",a.card+"　·　"+(run.won?"通关":"止于 "+run.floor+" 层")+"　·　WS "+run.value.toFixed(3)),el("small",(a.card==="跳过"?"":("第三幕 Boss 战同名牌　抽到 "+run.draws+" 次　·　弃掉 "+run.discards+" 次　·　打出 "+run.casts+" 次　｜　"))+"后续商店删牌 "+run.removals+" 次"),el("h3","后续抓牌"),el("div",run.later.map(([f,n])=>f+" 层 "+n).join("　/　")||"未再遇到奖励菜单"),el("h3","终局牌组 · "+size(run.deck)+" 张"),chips(run.deck))
 if(a.card!=="跳过"){
  const retention=el("p",run.retained?"终局仍有同名牌。":"终局没有同名牌。")
  if(run.audit){
   const au=run.audit
   if(au.removed_at.length)retention.append(el("b","第 "+au.removed_at.join("、")+" 层商店删掉了同名牌。"))
   retention.append("第三幕 Boss 战有 "+au.playable_turns+" 个回合可以主动打出，实际主动打出 "+au.manual_plays+" 次。")
  }
  nav.parentNode.querySelector("small").after(retention)
 }
 for(const [boss,turns] of run.bosses){
  const d=el("details");d.append(el("summary",boss+"　·　逐回合记录"))
  for(const [t,events] of turns){
   const line=el("div","","line"),seq=el("div")
   line.append(el("b","T"+t),seq)
   events.forEach((name,n)=>{if(n)seq.append(" › ");seq.append(el(name.includes("·")?"small":"span",name))})
   d.append(line)
  }
  section.append(d)
 }
 if(!run.bosses.length)section.append(el("p","本次没有第三幕 Boss 记录。"))
 box.append(section)
}
function select(){
 if(!$("list").options.length)return
 id=Number($("list").value)
 const r=bank[id],q=$("search").value.trim()
 choice=q?r.actions.findIndex(a=>a.card.includes(q)):r.natural
 rep=0;check=false;render()
}
function filter(){
 const list=$("list"),role=$("role").value,source=$("source").value,q=$("search").value.trim()
 list.replaceChildren()
 bank.forEach((r,i)=>{
  if((role&&role!==r.role)||(source&&source!==r.source)||!r.actions.some(a=>a.card.includes(q)))return
  const opt=el("option",basic(r)+"　"+r.actions.map(a=>a.card).join(" / "));opt.value=i;list.append(opt)
 })
 const n=list.options.length
 $("info").textContent="找到 "+n+" / "+bank.length+" 个局面"
 if(!n){$("content").replaceChildren(el("p","当前筛选条件下没有记录。"));return}
 select()
}
$("search").value=new URLSearchParams(location.search).get("card")||decodeURIComponent(location.hash.slice(1))
$("role").onchange=$("source").onchange=$("search").oninput=filter
$("list").onchange=select
filter()
</script>
</html>
