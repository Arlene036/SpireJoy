const assert = require('node:assert/strict')
const fs = require('node:fs')
const script=fs.readFileSync('runs/g21/menus.html','utf8').split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'guide-off',scale:'raw',where:'offered'})[id]||''}}}
const location={hash:''}
const counts=JSON.parse(fs.readFileSync('results/graph21-probe.json','utf8'))
eval(script+`
assert.equal(rows.length,941)
for(const name of Object.keys(counts.Ironclad.moves)){
 const mode=name
 el('mode').value=mode;filter()
 assert.equal(subset.length,counts.Ironclad.moves[name].changed+counts.Silent.moves[name].changed)
}
assert(rows.every(x=>(win(x.actors.guide)===3)===(win(x.actors.off)===3)))
el('mode').value='all';filter();assert.equal(subset.length,941)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
el('scale').value='gap';el('scale').onchange()
assert(!el('results').innerHTML.includes('%'))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,15)
assert(el('state').innerHTML.includes('张牌'))
assert(el('evidence').innerHTML.includes('候选需求'))
el('search').value='腐蚀波';filter();assert.equal(subset.length,9)
el("mode").value="conflict";el("search").value="";filter()
assert(subset.length>0)
console.log("Menus with opposing shifts",subset.length)
el("mode").value="flip";filter();assert(subset.length>0)
for(const x of rows)for(const d of margins(x))assert(Math.abs(d.full-d.base-d.prior-d.residual)<1e-7)
el("case1").onclick();assert.equal(subset[n].n,718);assert(el("compare").innerHTML.includes("谋划专家"))
el("case2").onclick();assert.equal(subset[n].n,494)
el("case3").onclick();assert.equal(subset[n].n,365)
el("case4").onclick();assert.equal(subset[n].n,853)
el("case5").onclick();assert.equal(subset[n].n,712);assert(el("compare").innerHTML.includes("毒雾"))
console.log("Verified menus",rows.length)
`)
