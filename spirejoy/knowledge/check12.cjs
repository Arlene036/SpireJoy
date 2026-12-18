const assert = require('node:assert/strict')
const fs = require('node:fs')
const script=fs.readFileSync('runs/g12/menus.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'1',where:'offered'})[id]||''}}}
const location={hash:''}
const counts=JSON.parse(fs.readFileSync('results/graph12-probe.json','utf8'))
const more=JSON.parse(fs.readFileSync('results/graph12-boost-probe.json','utf8')).menus
eval(script+`
assert.equal(rows.length,941)
for(const [mode,name] of [['double','double-joint'],['twice','double-off'],['live','joint-off'],['head','joint-bypass'],['credit','joint-nocredit'],['reverse','joint-reversed'],['reward','joint-win'],['blind','joint-focus'],['transfer','off-focusoff']]){
 el('mode').value=mode;filter()
 assert.equal(subset.length,counts.Ironclad.moves[name].changed+counts.Silent.moves[name].changed)
}
el('mode').value='gain';filter()
assert.equal(subset.length,more.Ironclad.boost.vs_control.changed+more.Silent.boost.vs_control.changed)
el('mode').value='skip';filter()
assert(subset.every(x=>(win(x.actors.off)===3)!==(win(x.actors.joint)===3)))
el('mode').value='all';filter();assert.equal(subset.length,941)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
assert(el('results').innerHTML.includes('%'))
el('scale').value='raw';el('scale').onchange()
assert(!el('results').innerHTML.includes('%'))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,15)
assert(el('state').innerHTML.includes('张牌'))
assert(el('evidence').innerHTML.includes('候选需求'))
el('search').value='腐蚀波';filter();assert.equal(subset.length,9)
console.log("Verified menus",rows.length)
`)
