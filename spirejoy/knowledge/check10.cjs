const assert = require('node:assert/strict')
const content = require('node:fs').readFileSync('runs/g10/menus.html','utf8')
const script = content.split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'1',where:'offered'})[id]||''}}}
const location={hash:''}
eval(script+`
assert.equal(rows.length,941)
assert.equal(subset.length,62)
el("mode").value="graph";filter();assert.equal(subset.length,137)
el("mode").value="push";filter();assert(subset.length>0)
assert(el("results").innerHTML.includes("早期连接分差"))
assert.equal(el('results').innerHTML.match(/class="win"/g).length,11)
assert(el('state').innerHTML.includes("张牌"))
assert(el('evidence').innerHTML.includes("候选需求"))
el('mode').value='learn';filter()
assert.equal(subset.length,rows.filter(x=>win(x.actors.strongoff)!==win(x.actors.lateoff)).length)
el('mode').value='ramp';filter();assert.equal(subset.length,rows.filter(x=>win(x.actors.early)!==win(x.actors.cut)).length)
el('mode').value='reverse';filter()
assert(subset.length)
console.log("Dose changes",subset.length)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
el('mode').value='all';el('search').value='腐蚀波';filter()
assert.equal(subset.length,9)
el('search').value='';filter()
for (const row of rows){
 assert.deepEqual(row.actors.boost,guide(row,2))
 assert.deepEqual(row.actors.half,guide(row,.5))
 assert.deepEqual(row.actors.early,guide(row))
}
console.log("Menus",rows.length)
`)
