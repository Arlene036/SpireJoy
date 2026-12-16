<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpireJoy · 爽局盲评</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#102421;color:#faf1de;font:16px/1.55 system-ui}main{max-width:1050px;margin:auto;padding:24px}h1{font-size:26px;margin:12px 0}h2{font-size:18px;margin:8px 0}p,summary{color:#b5d0c8;font-size:14px}small,a,strong{color:#efc783}a{text-decoration:none}header,nav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}button{font:inherit;cursor:pointer;background:#213e39;color:inherit;border:1px solid #42625a;border-radius:9px;padding:8px 14px}button:hover,button:focus-visible,.active{border-color:#edc77f;background:#37564b}article,aside{background:#18332e;padding:14px 18px;border-radius:12px;margin:16px 0}span{background:#254640;display:inline-block;padding:3px 8px;border-radius:5px;margin:3px}span.up{color:#ace7aa}section{display:grid;grid-template-columns:minmax(0,1fr) 275px;gap:18px;align-items:start}aside{position:sticky;top:10px}aside button{font-size:14px;display:block;width:100%;text-align:left;padding:9px;margin:5px 0}aside b{font-size:18px;color:#ffd181;margin-right:12px}summary{cursor:pointer}details{padding:8px 0;border-bottom:1px solid #37544c}details:last-child{border:none}.line{font-size:14px;padding:6px 0}.line em{font-style:normal;color:#a4bfb8}progress{width:100%;accent-color:#e7c183;height:7px}.sub{font-size:13px;color:#a4beb6}.buttons{display:flex;flex-wrap:wrap;gap:6px}.on{color:#ffdc9b;border-color:#edc77f}
.relics{margin:12px 0;font-size:14px;color:#c1d8d1;line-height:1.8;overflow-wrap:anywhere}
.pick{padding:4px 0 4px 8px}.pick[open]{background:#102421;padding:8px;border-radius:8px;margin:6px 0}.pick span{font-size:14px}.pick summary:hover{color:#ffd181}
label{display:block;font-weight:600;font-size:15px}
textarea{display:block;resize:vertical;margin:6px 0 3px;padding:10px;font:inherit;font-size:16px;line-height:1.5;width:100%;border-radius:8px;border:1px solid #567970;background:#102421;color:inherit}
textarea:focus{outline:2px solid #edc77f;outline-offset:1px}textarea::placeholder{color:#9fbdb4}
#saved{min-height:20px}#saved.error{color:#ffd181}
@media(max-height:730px){aside{position:static}}
@media(max-width:750px){main{padding:14px}section{display:block}aside{position:static}article,aside{padding:12px}button{font-size:14px;padding:8px}span{font-size:14px}}
table{width:100%;font-size:14px;text-align:left;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #42645e}.buttons{flex-wrap:wrap}.line{overflow-wrap:anywhere}</style><main><header><small>SPIREJOY　/　A10 · 构筑盲评</small><small>第二轮　·　开发集</small></header><div id="app"></div><p>每个角色各抽取原版和候选策略的 12 场胜利，可能出现相同种子。请按你想不想亲自玩这副牌评分。开发集只用于校准。评分和备注保留在当前浏览器，不上传。导出的选牌、评分和备注仅用于评估与设计复盘，不进入训练。</p></main>
<script>
const cases=__CASES__,app=document.getElementById('app'),labels=['普通均卡过关','有点联动，打得舒服','构筑明显成型','精彩操作或强力 Combo','想截图、录视频给朋友','离谱到想专门投稿 B 站']
const key='spirejoy-v2-__RUN__',chosenHeros={Ironclad:'战士',Silent:'猎人'}
const noteKey=key+'-notes'
let feedback={}
try{feedback=JSON.parse(localStorage.getItem(key+'-choices')||'{}')}catch{}
function react(node,n,a){
 const id=cases[chosenHero][i].id+'-'+n
 if(feedback[id]===a)delete feedback[id];else feedback[id]=a
 try{localStorage.setItem(key+'-choices',JSON.stringify(feedback))}catch{notesFailed=true;noteStatus(cases[chosenHero][i].id)}
 Array.from(node.parentNode.children).forEach((b,j)=>b.classList.toggle('on',feedback[id]===j))
}
function choice(x,n,y){return '<p>如果是你，这里选哪项？再点一次可取消。</p><div class="buttons">'+y[3].map((s,j)=>'<button class="'+(feedback[x.id+'-'+n]===j?'on':'')+'" onclick="react(this,'+n+','+j+')">'+s+'</button>').join('')+'</div>'}
function usage(x){return '<details><summary>第三幕 Boss · 逐牌使用与滞留</summary><p>见手和留手按回合计，打出按次数计。同名牌合并。留在手里也可能是主动保留。</p><table><thead><tr><th>卡牌</th><th>见手</th><th>打出</th><th>结束留手</th></tr></thead><tbody>'+x.usage.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></details><details><summary>购买、删牌与升级记录</summary><p>“+ 数量”记录相邻两次构筑选择前，同名牌总张数不变但升级版变少的情况。中间可能经历事件或换牌。</p>'+x.shops.map(t=>'<div class="line">'+t+'</div>').join('')+'</details>'}
let votes={},notes={},chosenHero='Ironclad',i=0
try{votes=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
try{notes=JSON.parse(localStorage.getItem(noteKey)||'{}')}catch{}
let notesFailed=false
function noteStatus(id){
 const status=document.getElementById('saved')
 status.classList.toggle('error',notesFailed)
 status.textContent=notesFailed?'本地保存失败，关闭前请导出评分和备注。':notes[id]?'备注已保存在本机':'自动保存，随评分一起导出'
}
function writeNote(id,value){
 if(value.trim())notes[id]=value
 else delete notes[id]
 try{localStorage.setItem(noteKey,JSON.stringify(notes));notesFailed=false}catch{notesFailed=true}
 noteStatus(id)
}
const has=q=>Object.hasOwn(votes,q.id),complete=r=>cases[r].filter(has).length
function start(r){chosenHero=r;i=cases[r].findIndex(q=>!has(q));if(i<0)i=0;draw()}
function move(n){const total=cases[chosenHero].length;i=(i+n+total)%total;draw()}
function mark(n){const x=cases[chosenHero][i];votes[x.id]=n;let failed=false;try{localStorage.setItem(key,JSON.stringify(votes))}catch{failed=true}
if(complete(chosenHero)===cases[chosenHero].length){app.innerHTML='<h1>'+chosenHeros[chosenHero]+' · 本组已完成</h1><p>评分为 3–5 分的有 '+cases[chosenHero].filter(q=>votes[q.id]>=3).length+' 局。导出文件会包含两名角色当前已有的全部标注。</p><div class="buttons"><button onclick="save()">导出评分</button><button onclick="draw()">回看</button><button onclick="start(chosenHero===\'Silent\'?\'Ironclad\':\'Silent\')">切换角色</button></div>';window.scrollTo(0,0)}else{do{i=(i+1)%cases[chosenHero].length}while(has(cases[chosenHero][i]));draw()}
if(failed||notesFailed)alert('浏览器无法持久保存，请在关闭前导出评分。')}
function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({version:key,ratings:votes,notes,choices:feedback},null,2)],{type:'application/json'}));a.download='spirejoy-v2-__RUN__.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)}
function deckChips(deck){
 return deck.map(([k,n])=>'<span class="'+(k.endsWith('+')?'up':'')+'">'+k+(n>1?' ×'+n:'')+'</span>').join('')
}
function inventory(relics){
 return '<div class="relics"><strong>遗物 · '+relics.length+' 件</strong><br>'+relics.join(' · ')+'</div>'
}
function historyPanel(x,act){
 const rows=x.story.map((row,n)=>({row,n,at:x.before?.[n]})).filter(({row})=>row[0]===act)
 return '<details><summary>第 '+act+' 幕 · 跳过 '+rows.filter(({row})=>row[2]==='跳过').length+' / '+rows.length+' 次</summary>'+rows.map(({row:y,n,at})=>{
  const line=y[1]+' 层　<strong>'+y[2]+'</strong>　<em>'+y[3].join(' / ')+'</em>'
  if(!at)return '<div class="line">'+line+'</div>'
  return '<details class="pick"><summary class="line">'+line+'</summary><div class="sub">选牌前 · '+at.deck.reduce((n,v)=>n+v[1],0)+' 张</div>'+'<p>HP '+at.hp+' / '+at.max+'　金币 '+at.gold+'<br>Boss　'+at.boss.join('、')+'　药水　'+(at.potions.join('、')||'无记录')+'</p>'+deckChips(at.deck)+inventory(at.relics)+choice(x,n,y)+'</details>'
 }).join('')+'</details>'
}
function draw(){
 const x=cases[chosenHero][i],size=x.deck.reduce((n,p)=>n+p[1],0),turns=x.turns,peak=Math.max(...turns.map(t=>t[1])),count=complete(chosenHero)
 const group=key==='spirejoy-v2-audit'?'<small>第 '+(Math.floor(i/8)+1)+' 组 · '+(i%8+1)+'/8</small>':''
 app.innerHTML='<h1>这局有多想自己打？　'+group+'</h1><nav><div class="buttons">'+Object.entries(chosenHeros).map(([r,l])=>'<button class="'+(r===chosenHero?'on':'')+'" onclick="start(\''+r+'\')">'+l+' '+complete(r)+'/'+cases[r].length+'</button>').join('')+'</div><button onclick="save()">导出评分与备注 · '+Object.keys(votes).length+'</button></nav><progress max="'+cases[chosenHero].length+'" value="'+count+'"></progress>'+
 '<section><div><article><h2>'+chosenHeros[chosenHero]+' · 第 '+(i+1)+' 局　<strong>'+size+' 张</strong></h2><p>终局永久牌组。绿色加号表示升级。遗物取自第 '+x.floor+' 层最后一次记录的构筑选择前。</p>'+deckChips(x.deck)+
 (x.before?inventory(x.relics)+usage(x)+'<p class="sub">展开幕次，再点楼层，查看那一抓前的状态，或直接点你想选的牌。</p>':'')+
 [1,2,3].map(a=>historyPanel(x,a)).join('')+'</article>'+
 '<article><h2>最终 Boss · '+turns.length+' 个可见回合</h2><p>按顺序列出主动打出的牌。净掉血为当回合首末决策前敌方总血量之差，可能漏掉最后一击或包含其他伤害。消耗区包含临时牌。</p>'+turns.map(([t,h,e,plays,hp])=>'<details '+(h===peak||t===turns[0][0]||t===turns.at(-1)[0]?'open':'')+'><summary>回合 '+t+' · '+plays.length+' 张 · 净掉血 '+h+' · 消耗区 '+e+'</summary><div class="line">'+(plays.join(' → ')||'未记录主动打牌')+'</div><div class="sub">首次决策前自身 HP '+hp+'</div></details>').join('')+'</article></div>'+
 '<aside><h2>你的评分</h2><p>选分后进入下一局。</p><label for="note">这局你怎么看？<small>（选填）</small></label><textarea id="note" rows="3" placeholder="哪一抓你会换？你想围绕哪张牌来打？"></textarea><div class="sub" id="saved" role="status"></div>'+labels.map((s,n)=>'<button class="'+(votes[x.id]===n?'active':'')+'" onclick="mark('+n+')"><b>'+n+'</b>'+s+'</button>').join('')+'<button class="'+(votes[x.id]===null?'active':'')+'" onclick="mark(null)">信息不足，不计分</button><nav><button style="width:auto" onclick="move(-1)">上一局</button><button style="width:auto" onclick="move(1)">下一局</button></nav></aside></section>'
 const note=document.getElementById('note')
 note.value=notes[x.id]||''
 note.oninput=()=>writeNote(x.id,note.value)
 noteStatus(x.id)
 try{history.replaceState(null,'','#'+chosenHero+'/'+(i+1))}catch{}
 window.scrollTo(0,0)
}
function openCase(){
 const [r,n]=location.hash.slice(1).split('/')
 if(Object.hasOwn(cases,r)&&Number.isInteger(+n)&&cases[r][n-1]){
  chosenHero=r;i=n-1;draw()
 }else start(chosenHero)
}
window.addEventListener('hashchange',openCase)
openCase()
</script></html>
