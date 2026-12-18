const assert = require('node:assert/strict')
const fs = require('node:fs')
const script=fs.readFileSync('runs/g11/menus.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'1',where:'offered'})[id]||''}}}
const location={hash:''}
const counts=JSON.parse(fs.readFileSync('results/graph11-probe.json','utf8'))
eval(script+`
assert.equal(rows.length,941)
for(const [mode,name] of [['live','split-swap'],['graph','split-splitoff'],['previous','joy-joyswap'],['repeat','deep-deepswap'],['coverage','deep-split'],['reward','deep-wdeep']]){
 el('mode').value=mode;filter()
 assert.equal(subset.length,counts.Ironclad.moves[name].changed+counts.Silent.moves[name].changed)
}
el('mode').value='skip';filter()
assert(subset.every(x=>(win(x.actors.swap)===3)!==(win(x.actors.split)===3)))
el('mode').value='all';filter();assert.equal(subset.length,941)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
assert(el('results').innerHTML.includes('%'))
el('scale').value='raw';el('scale').onchange()
assert(!el('results').innerHTML.includes('%'))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,12)
assert(el('state').innerHTML.includes('张牌'))
assert(el('evidence').innerHTML.includes('候选需求'))
el('search').value='腐蚀波';filter();assert.equal(subset.length,9)
console.log("Verified menus",rows.length)
`)
