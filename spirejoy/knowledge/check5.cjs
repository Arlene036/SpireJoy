const assert = require('node:assert/strict')
const content = require('node:fs').readFileSync('runs/g5/menus.html','utf8')
const script = content.split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'1',where:'offered'})[id]||''}}}
const location={hash:''}
eval(script+`
assert.equal(rows.length,941)
assert.equal(subset.length,111)
assert.equal(el('results').innerHTML.match(/class="win"/g).length,7)
assert(el('state').innerHTML.includes("张牌"))
assert(el('evidence').innerHTML.includes("候选需求"))
el('mode').value='learn';filter()
assert.equal(subset.length,44)
el('mode').value='reverse';filter()
assert(subset.length)
console.log("Reverse direction changes",subset.length)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
el('mode').value='all';el('search').value='腐蚀波';filter()
assert.equal(subset.length,9)
el('search').value='';filter()
for(const row of rows) for(const s of [1,1.5,2]){
 assert.equal(win(row.actors.both5)===3,win(guide(row,s))===3)
}
for(const row of rows.filter(x=>win(guide(x))!==win(guide(x,1,'forward'))).slice(0,3)){
 console.log(row.n,row.offers,row.offers[win(guide(row))])
}
`)
