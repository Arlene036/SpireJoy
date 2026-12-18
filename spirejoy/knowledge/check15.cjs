const assert = require('node:assert/strict')
const fs = require('node:fs')
const script=fs.readFileSync('runs/g15/menus.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'guide-off',scale:'raw',where:'offered'})[id]||''}}}
const location={hash:''}
const counts=JSON.parse(fs.readFileSync('results/graph15-probe.json','utf8'))
eval(script+`
assert.equal(rows.length,941)
for(const name of ["boost-boostOff","boost-guide","boost-boostW","guide-chronology","guide-off", "guide-learned", "guide-prior", "learned-off", "prior-off", "off-zero", "guide-zero", "guide-weak", "guide-single", "double-off", "guide-reversed", "guide-left", "guide-win", "guide-previous"]){
 const mode=name
 el('mode').value=mode;filter()
 assert.equal(subset.length,counts.Ironclad.moves[name].changed+counts.Silent.moves[name].changed)
}
assert(rows.every(x=>(win(x.actors.guide)===3)===(win(x.actors.off)===3)))
el('mode').value='all';filter();assert.equal(subset.length,941)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
el('scale').value='gap';el('scale').onchange()
assert(!el('results').innerHTML.includes('%'))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,16)
assert(el('state').innerHTML.includes('张牌'))
assert(el('evidence').innerHTML.includes('候选需求'))
el('search').value='腐蚀波';filter();assert.equal(subset.length,9)
console.log("Verified menus",rows.length)
`)
