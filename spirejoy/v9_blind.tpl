<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpireJoy · A10 胜局盲评</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#f1f2e5;background:#102220;font:16px/1.64 system-ui,-apple-system,"PingFang SC",sans-serif}
main{max-width:1030px;margin:auto;padding:28px clamp(14px,4vw,44px) 65px}header,nav,footer,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,footer{justify-content:space-between}header{color:#f2c77d}h1{font-size:clamp(27px,4vw,40px);margin:.7em 0 .2em;letter-spacing:.01em}
h2{margin:0;font-size:22px}h3{font-size:15px;margin:18px 0 8px;color:#afcac3}p{margin:5px 0 12px;color:#abc0ba}
small{color:#a9c2ba;font-size:14px}b{color:#fed08a;font-weight:600}button,textarea{font:inherit;color:inherit;border:1px solid #50736b;border-radius:9px;background:#203d37;padding:9px 14px}button{cursor:pointer}button:hover{background:#31584d}button[aria-pressed=true],#next{color:#12251f;background:#f5ca82;border-color:#f5ca82;font-weight:600}button:disabled{opacity:.45;cursor:default}button:focus-visible,summary:focus-visible,textarea:focus{outline:2px solid #f8cd8c;outline-offset:3px}
section{background:#19332d;border:1px solid #2a4840;border-radius:16px;padding:clamp(15px,3vw,26px);margin:18px 0}
.set{display:flex;gap:6px;flex-wrap:wrap}.chip{padding:3px 9px;background:#27473f;border-radius:6px}.up{color:#acf0b0}.relic{color:#f1cd90;background:#3c4633}
summary{cursor:pointer;padding:11px 0;color:#d9e6df}details{margin-top:10px;border-top:1px solid #335149}details details{margin:0 0 0 14px}
.turn{display:grid;grid-template-columns:56px 1fr;padding:10px 0;border-top:1px dotted #456258}.turn span{display:inline-block}#rates{display:grid;gap:8px;grid-template-columns:repeat(6,1fr)}#rates button{padding:12px 4px;font-size:14px}#rates strong{display:block;font-size:22px}
textarea{width:100%;resize:vertical;min-height:88px;margin:6px 0}progress{width:100%;accent-color:#f1c781;height:6px}
#note{min-height:24px}.step{margin-left:auto}.sub{margin:0 0 14px 14px}#meter{display:flex;gap:5px;margin:10px 0}#meter button{font-size:13px;padding:5px 0;flex:1}#meter .rated{border-color:#8dc5ac;color:#b8ebcb}#meter [aria-pressed=true]{background:#efcf8e;color:#18312b}
@media(max-width:620px){#rates{grid-template-columns:repeat(3,1fr)}header{font-size:14px}#meter{gap:3px}nav button{font-size:14px}footer button{font-size:14px;padding:9px}footer small{order:3;width:100%}.turn{grid-template-columns:44px 1fr}body{font-size:15px}.step{font-size:13px}}
</style>
<main>
<header><span>◆　SPIREJOY　 /　A10 胜局盲评</span><button id="save">导出评分</button></header>
<h1>这局有多想自己打？</h1>
<p>两种策略各随机抽取 6 场胜局，每个角色共 12 局。只看构筑和实战，3 分起算爽局，另计 4 分及以上。评分和备注仅作验收。</p>
<nav><button id="Ironclad"></button><button id="Silent"></button><small class="step" id="count"></small></nav>
<div id="meter"></div>
<section id="round"></section>
<section><h2>你的感受</h2>
<p>按这局实际打出来的体验评分，也可以先跳过。</p>
<div id="rates"></div>
<h3><label for="memo">备注 · 可选</label></h3><textarea id="memo" placeholder="最想自己打的地方，或者哪一步让你看不懂？"></textarea>
<footer><button id="prev">← 上一局</button><small id="note"></small><button id="next">下一局 →</button></footer></section>
<small>存储在本机浏览器中。换浏览器或清理数据前请导出 JSON。页面不会上传评分，也不会将反馈交给训练程序。</small>
</main>
<script>
const cases=__CASES__,cohort="__COHORT__",names={Ironclad:"战士",Silent:"猎人"},$=id=>document.getElementById(id)
let role="Ironclad",index=0,answers={},storeOK=true
try{answers=JSON.parse(localStorage.getItem(cohort)||"{}")}catch{storeOK=false}
const current=()=>cases[role][index], rated=r=>Number.isInteger(answers[r.id]?.score)
const total=()=>Object.values(cases).flat().filter(rated).length
const field=(t,value,cls)=>{let el=document.createElement(t);el.textContent=value??"";if(cls)el.className=cls;return el}
function count(){for(let k in names){
 $(k).textContent=names[k]+"　"+cases[k].filter(rated).length+" / 12"
 $(k).setAttribute("aria-pressed",role===k)
}
$("save").textContent="导出评分与备注 · "+total()
$("count").textContent="已评 "+total()+" / 24"
$("meter").replaceChildren(...cases[role].map((r,i)=>{const b=field('button',i+1,rated(r)?'rated':'');b.setAttribute("aria-pressed",i===index);b.onclick=()=>go(role,i);return b}))
for(const [i,b] of [...$("rates").children].entries())b.setAttribute("aria-pressed",answers[current().id]?.score===i)
$("note").textContent=storeOK?(total()===24?"已评完，记得导出":rated(current())?"已选 "+answers[current().id].score+" 分 · 已保存":"本局待评分"):"浏览器存储不可用，请在关闭前导出"
}
function change(obj){const k=current().id;answers[k]={...answers[k],...obj}
try{localStorage.setItem(cohort,JSON.stringify(answers))}catch{storeOK=false}count()}
function chips(entries,relic=false){let el=field("div","","set")
for(let [name,n] of entries)el.append(field("span",name+(n>1?" ×"+n:""),"chip "+(relic?"relic":name.endsWith("+")?"up":"")))
return el}
const size=deck=>deck.reduce((s,x)=>s+x[1],0)
function detail(title){const el=field('details');el.append(field('summary',title));return el}
function go(k,i){role=k;index=i;render();window.scrollTo(0,0)}
function render(){
 const r=current(),el=$("round"),last=r.menus.at(-1)
 el.replaceChildren(field("h2",names[role]+" · 第 "+(index+1)+" 局　"+size(r.deck)+" 张"))
 el.append(field("small","终局永久牌组　·　绿色加号表示升级　·　商店删牌 "+r.removals+" 次"),field("h3","牌组"),chips(r.deck))
 if(last)el.append(field("h3","遗物 · 第 "+last[1]+" 层最后一次选牌前"),chips(last[5].map(x=>[x,1]),true))
 el.append(field("h3","第三幕 Boss 实战"),field("small","按日志顺序列出出牌、额外抽牌、能量增加、弃牌和消耗。未记录的触发和伤害来源不推断。"))
 for(const [boss,turns] of r.bosses){
   const d=detail(boss+"　·　"+turns.length+" 个有记录的回合")
   for(const [num,events] of turns){
     const row=field("div","","turn"),seq=field("div")
     row.append(field("b","T"+num),seq)
     events.forEach((item,n)=>{if(n)seq.append("  ›  ");seq.append(field(item.includes("·")?'small':'span',item))})
     d.append(row)
   }
   el.append(d)
 }
 el.append(field("h3","抓牌记录"),field("small","展开每次选择可看当时的整副牌与遗物。商店只记录删牌次数。"))
 for(let a=1;a<=3;a++){
   const rows=r.menus.filter(x=>x[0]===a)
   const d=detail("第 "+a+" 幕　·　跳过 "+rows.filter(x=>x[2][x[3]]==="跳过").length+" / "+rows.length+" 次")
   for(const [,f,opts,pick,deck,relics] of rows){
     const m=detail(f+" 层 · "+size(deck)+" 张　")
     m.firstChild.append(field("b",opts[pick]),field("small","　"+opts.filter((_,i)=>i!==pick).join(" / ")))
     const inner=field('div','','sub');inner.append(chips(deck),field("h3","当时的遗物"),chips(relics.map(x=>[x,1]),true));m.append(inner);d.append(m)
   }
   el.append(d)
 }
 $("memo").value=answers[r.id]?.memo||""
 $("prev").disabled=!index&&role==="Ironclad"
 $("next").textContent=index===11?(role==="Ironclad"?"切换猎人 →":total()===24?"导出评分":"下个未评分"):"下一局 →"
 count()
}
for(let [i,t] of ["普通通关","有些联动","构筑成型","精彩连招","想分享","想投稿"].entries()){
 const b=field("button");b.append(field("strong",i),t);b.onclick=()=>{change({score:i});if(total()===24&&role==="Silent"&&index===11)$("next").textContent="导出评分"};$("rates").append(b)
}
$("memo").oninput=e=>change({memo:e.target.value})
for(let k in names)$(k).onclick=()=>go(k,Math.max(0,cases[k].findIndex(r=>!rated(r))))
$("prev").onclick=()=>index?go(role,index-1):go("Ironclad",11)
$("next").onclick=()=>{if(index<11)return go(role,index+1)
if(role==="Ironclad")return go("Silent",0)
for(let k in names){let j=cases[k].findIndex(r=>!rated(r));if(j>=0)return go(k,j)}
$("save").click()}
$("save").onclick=()=>{const a=field("a");a.download="spirejoy-v9-audit.json";a.href=URL.createObjectURL(new Blob([JSON.stringify({cohort,responses:answers},null,2)],{type:"application/json"}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
render()
</script>
</html>
