const assert = require('node:assert/strict')
const content = require('node:fs').readFileSync('runs/g6/menus.html','utf8')
const script = content.split('<script>')[1].split('</script>')[0]
const nodes={}
const document={getElementById(id){return nodes[id]??={value:({mode:'live',scale:'1',where:'offered'})[id]||''}}}
const location={hash:''}
eval(script+`
assert.equal(rows.length,941)
assert.equal(subset.length,162)
assert.equal(el('results').innerHTML.match(/class="win"/g).length,7)
assert(el('state').innerHTML.includes("张牌"))
assert(el('evidence').innerHTML.includes("候选需求"))
el('mode').value='learn';filter()
assert.equal(subset.length,31)
el('mode').value='reverse';filter()
assert(subset.length)
console.log("Dose changes",subset.length)
el('next').onclick();el('prev').onclick();assert.equal(n,0)
el('mode').value='all';el('search').value='腐蚀波';filter()
assert.equal(subset.length,9)
el('search').value='';filter()
for(const row of rows) for(const s of [.5,1,1.5]){
 if(s===1) assert.equal(win(row.actors.strong),win(guide(row)))
 assert.equal(win(row.actors.internal)===3,win(guide(row,s))===3)
}
for(const row of rows.filter(x=>win(guide(x))!==win(guide(x,.5))).slice(0,3)){
 console.log(row.n,row.offers,row.offers[win(guide(row))])
}
`)
