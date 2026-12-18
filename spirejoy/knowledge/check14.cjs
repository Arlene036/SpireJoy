const assert = require('node:assert/strict')
const fs = require('node:fs')
const script=fs.readFileSync('runs/g14/menus.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'raw',where:'offered'})[id]||''}}}
const location={hash:''}
const counts=JSON.parse(fs.readFileSync('results/graph14-probe.json','utf8'))
eval(script+`
assert.equal(rows.length,941)
const extra=JSON.parse(fs.readFileSync('results/graph14-dose-probe.json','utf8')).fixed
el('mode').value='large';filter()
assert.equal(subset.length,extra.Ironclad.switch.off.changed+extra.Silent.switch.off.changed)
for(const [mode,name] of [["strong", "strong-soff"], ["live", "split-off"], ["gain", "strong-split"], ["up", "up-split"], ["train", "strong-up"], ["eight", "eight-off"], ["reverse", "split-reversed"], ["shuffle", "split-left"], ["ar", "strong-sreverse"], ["al", "strong-sleft"], ["reward", "split-win"], ["aw", "strong-strongW"], ["flat", "split-flat"], ["transfer", "off-zero"], ["zero", "split-zero"], ["parent", "split-parent"]]){
 el('mode').value=mode;filter()
 assert.equal(subset.length,counts.Ironclad.moves[name].changed+counts.Silent.moves[name].changed)
}
assert(rows.every(x=>(win(x.actors.strong)===3)===(win(x.actors.soff)===3)))
el('mode').value='all';filter();assert.equal(subset.length,941)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
el('scale').value='gap';el('scale').onchange()
assert(!el('results').innerHTML.includes('%'))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,18)
assert(el('state').innerHTML.includes('张牌'))
assert(el('evidence').innerHTML.includes('候选需求'))
el('search').value='腐蚀波';filter();assert.equal(subset.length,9)
console.log("Verified menus",rows.length)
`)
const review=fs.readFileSync('runs/g14/forks.html','utf8').split('<script>')[1].split('</script>')[0]
const first=JSON.parse(fs.readFileSync('results/graph14-first.json','utf8')).roles
elReset()
function elReset(){for(const k of Object.keys(nodes))delete nodes[k];document.getElementById('mode').value='all'}
eval(review+`
assert.equal(rows.length, Object.values(first).reduce((n,v)=>n+v.roots,0))
for(const [role,h] of [['Ironclad','战士'],['Silent','猎人']]){
 el('hero').value=h;filter()
 assert.equal(set.length,first[role].roots)
 for(const mode of ['both','miss','bad','paid','good']){
  el('mode').value=mode;filter()
  if(mode==='both')assert.equal(set.length,(first[role].all_win||0))
  if(mode==='miss')assert.equal(set.length,first[role].alternative_high)
  if(mode==='bad')assert.equal(set.length,first[role].high_worse)
  if(mode==='good')assert.equal(set.length,first[role].high_better)
 }
 el('mode').value='all'
}
el('hero').value='';filter()
for(const r of rows){
 assert.notEqual(r.on,r.off)
 assert.equal(r.options[r.on].full,Math.max(...r.options.map(o=>o.full)))
 assert.equal(r.options[r.off].plain,Math.max(...r.options.map(o=>o.plain)))
 assert(el('state').innerHTML.includes('张牌'))
 assert(el('cases').innerHTML.includes('开图首选'))
 assert(el('cases').innerHTML.includes('关图首选'))
 assert.equal(el('cases').innerHTML.match(/class="option"/g).length,r.options.length)
 el('next').onclick()
}
console.log("Verified first-fork reviews", rows.length)
`)
