const assert = require('node:assert/strict')
const fs = require('node:fs')
const script=fs.readFileSync('runs/g13/menus.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'1',where:'offered'})[id]||''}}}
const location={hash:''}
const counts=JSON.parse(fs.readFileSync('results/graph13-probe.json','utf8'))
eval(script+`
assert.equal(rows.length,941)
for(const [mode,name] of [['live', 'paired-off'], ['gain', 'amp-paired'], ['up', 'up-paired'], ['strong', 'amp-aoff'], ['reverse', 'paired-reversed'], ['shuffle', 'paired-left'], ['ar', 'amp-areverse'], ['al', 'amp-aleft'], ['reward', 'paired-binary'], ['aw', 'amp-awin'], ['ranking', 'paired-heavy'], ['transfer', 'off-aoff']]){
 el('mode').value=mode;filter()
 assert.equal(subset.length,counts.Ironclad.moves[name].changed+counts.Silent.moves[name].changed)
}
el('mode').value='late';filter()
const doses=JSON.parse(fs.readFileSync('results/graph13-dose.json','utf8'))
assert.equal(subset.length,doses.Ironclad.paired_1_4.movement.changed+doses.Silent.paired_1_4.movement.changed)
el('mode').value='skip';filter()
assert(subset.every(x=>(win(x.actors.off)===3)!==(win(x.actors.paired)===3)))
el('mode').value='all';filter();assert.equal(subset.length,941)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
assert(el('results').innerHTML.includes('%'))
el('scale').value='raw';el('scale').onchange()
assert(!el('results').innerHTML.includes('%'))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,16)
assert(el('state').innerHTML.includes('张牌'))
assert(el('evidence').innerHTML.includes('候选需求'))
el('search').value='腐蚀波';filter();assert.equal(subset.length,9)
console.log("Verified menus",rows.length)
`)
const review=fs.readFileSync('runs/g13/forks.html','utf8').split('<script>')[1].split('</script>')[0]
const first=JSON.parse(fs.readFileSync('results/graph13-first.json','utf8')).roles
elReset()
function elReset(){for(const k of Object.keys(nodes))delete nodes[k];document.getElementById('mode').value='all'}
eval(review+`
assert.equal(rows.length,48)
for(const [role,h] of [['Ironclad','战士'],['Silent','猎人']]){
 el('hero').value=h;filter()
 assert.equal(set.length,first[role].roots)
 for(const mode of ['both','miss','bad','paid','good']){
  el('mode').value=mode;filter()
  if(mode==='both')assert.equal(set.length,first[role].all_win)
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
