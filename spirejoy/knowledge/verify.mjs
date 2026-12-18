import {strict as assert} from 'node:assert'
import {readFileSync} from 'node:fs'
import {recommend,blend} from './query.mjs'

const graph = JSON.parse(readFileSync(new URL('./graph.json',import.meta.url),'utf8'))
const by = new Map(graph.nodes.map(n=>[n.id,n]))
const lookup = (path,opts) => recommend(graph,path.split(' '),opts)
const names = (path,n) => lookup(path).slice(0,n).map(v=>v.name)
const edges = new Set()
const incoming = new Set()
const singleIncoming = new Set()
const allowed = n => ['Common','Uncommon','Rare'].includes(n.rarity)
const clips = new Set()
let transitions=0
assert.equal(by.size,183)
assert.equal(graph.nodes.length,by.size)
for(const [hero,size] of [['I',90],['S',91]]){
  assert.equal(graph.nodes.filter(n=>n.hero===hero&&n.rarity!=='Token').length,size)
}
for(const [role,ids] of Object.entries({...graph.roles,...graph.generated})) {
  assert.equal(new Set(ids).size,ids.length)
  for(const id of ids)assert.ok(by.has(id),role+' '+id)
}
for (const n of graph.nodes) {
  assert.ok(n.name && n.role && n.source && n.groups.length)
  assert.ok(['Power','Skill','Attack'].includes(n.type))
  assert.ok(n.cost!==undefined)
  for(const c of n.clips){assert.ok(graph.clips[c]);clips.add(c)}
  for(const group of n.groups){
    assert.ok(group.need && group.targets.length)
    assert.equal(group.targets.length,group.prior.length)
    for (const [i,id] of group.targets.entries()){
      const to=by.get(id)
      assert.ok(to && to.hero===n.hero && allowed(to),n.id+' -> '+id)
      assert.ok(Number.isFinite(group.prior[i]) && group.prior[i]>0 && group.prior[i]<=1)
      const key=n.id+'>'+id
      assert.ok(n.id!==id && !edges.has(key),key)
      edges.add(key);incoming.add(id)
      if(!n.coop&&!to.coop)singleIncoming.add(id)
    }
  }
  const ranked = lookup(n.id)
  assert.ok(ranked.length>=3,n.id)
  assert.ok(ranked.every((r,i)=>r.score>=0 && r.score<=1 && (!i||ranked[i-1].score>=r.score)))
  assert.ok(ranked.every(r=>n.coop||!by.get(r.id).coop))
  assert.equal(ranked.length,new Set(ranked.map(r=>r.id)).size)
  for (const r of lookup(n.id,{coop:true})) {
    const path=[n.id,r.id]
    const next=recommend(graph,path)
    assert.ok(next.length && next.every(item=>Number.isFinite(item.score)&&!path.includes(item.id)))
    assert.deepEqual(lookup(n.id,{offers:[r.id],coop:true}).map(v=>v.id),[r.id])
    transitions++
  }
}
for(const n of graph.nodes.filter(allowed)) {
  assert.ok(incoming.has(n.id),n.id)
  if(!n.coop)assert.ok(singleIncoming.has(n.id),n.id)
}
assert.equal(transitions,edges.size)
assert.equal(edges.size,1313)
assert.equal(clips.size,Object.keys(graph.clips).length)
for (const [key,c] of Object.entries(graph.clips)){
  assert.equal(c.url,'https://www.bilibili.com/video/'+key+'/?t='+c.seconds)
  for(const id of c.observed||[])assert.ok(by.get(id).clips.includes(key),key+' '+id)
}
for (const e of graph.evidence) {
  assert.ok(edges.has(e.from+'>'+e.to))
  if(e.clip)assert.ok(graph.clips[e.clip].observed.includes(e.from)&&graph.clips[e.clip].observed.includes(e.to))
}
assert.deepEqual(names('RUPTURE',3),['放血','烙印','突破'])
assert.deepEqual(names('RUPTURE BLOODLETTING',2),['旋风斩','扯碎'])
assert.ok(!names('BLOODLETTING',3).includes('撕裂'))
assert.deepEqual(names('BLOODLETTING BREAKTHROUGH',1),['撕裂'])
assert.deepEqual(names('TAUNT',1),['凶恶'])
assert.ok(names('DOMINATE',4).includes('上勾拳'))
assert.equal(names('SECOND_WIND',1)[0],'黑暗之拥')
assert.deepEqual(names('CORROSIVE_WAVE',4),['计算下注','杂技','后空翻','早有准备'])
assert.equal(names('CORROSIVE_WAVE CALCULATED_GAMBLE ACROBATICS',1)[0],'战术大师')
assert.notDeepEqual(names('CORROSIVE_WAVE ACROBATICS',3),names('ACROBATICS CORROSIVE_WAVE',3))
assert.equal(names('ACCURACY BLADE_DANCE INFINITE_BLADES',1)[0],'刀刃陷阱')
assert.deepEqual(lookup('CARD.RUPTURE+',{offers:['CARD.BLOODLETTING+','STRIKE_IRONCLAD']}).map(v=>v.id),['BLOODLETTING'])
assert.deepEqual(recommend(graph,[]),[])
assert.deepEqual(lookup('RUPTURE',{offers:[]}),[])
assert.ok(!lookup('RUPTURE').find(v=>v.id==='DEMONIC_SHIELD'))
assert.ok(lookup('RUPTURE',{coop:true}).some(v=>v.id==='DEMONIC_SHIELD'))
assert.throws(()=>lookup('RUPTURE SHIV'))
assert.throws(()=>lookup('NOT_A_CARD'))
assert.throws(()=>lookup('RUPTURE',{focus:'BASH'}))
const actions=[{id:'BLOODLETTING',logit:0},{id:'CARD.ANGER',logit:0},{id:null,logit:0}]
const base=blend(graph,['RUPTURE'],actions)
assert.ok(base.every(a=>Math.abs(a.probability-1/3)<1e-10))
const apply=t=>blend(graph,['RUPTURE'],actions,{lambda:.5,temperature:t})
const adjusted=apply(1)
assert.ok(adjusted[0].probability>base[0].probability)
assert.ok(apply(2)[0].probability<adjusted[0].probability)
assert.equal(adjusted[2].K,0)
assert.ok(Math.abs(1-adjusted.reduce((s,a)=>s+a.probability,0))<1e-10)
assert.throws(()=>apply(0))
assert.throws(()=>blend(graph,['RUPTURE'],[{id:null,logit:NaN}]))
console.log('Passed.',by.size,'nodes,',edges.size,'distinct directed transitions,',incoming.size,'eligible targets,',clips.size,'video references,',graph.nodes.filter(n=>n.clips.length).length,'related nodes. All ordered cases and policy adapter checks passed.')
