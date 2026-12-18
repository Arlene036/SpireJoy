// One public card selection per line. No lookahead or access to the reward log.
import { createInterface } from 'node:readline'
import { readFileSync } from 'node:fs'
import { blend, recommend } from './query.mjs'

const graph=JSON.parse(readFileSync(new URL('./graph.json',import.meta.url),'utf8'))
const lines=createInterface({input:process.stdin,crlfDelay:Infinity})
for await(const line of lines) {
  if(!line.trim())continue
  try {
    const {deck,focus,coop,actions,lambda=0,temperature=1}=JSON.parse(line)
    if (!Array.isArray(deck)||!deck.every(id=>typeof id==='string')) throw Error('Expected ordered deck IDs')
    if (coop!==undefined&&typeof coop!=='boolean') throw Error('coop must be boolean')
    const opts={focus,coop,lambda,temperature}
    if(actions!==undefined) {
      if(!Array.isArray(actions)||!actions.every(a=>a&&(a.id===null||typeof a.id==='string')&&Number.isFinite(a.logit)))
        throw Error('Expected valid action IDs or null for skip, and finite logits')
      const result=blend(graph,deck,actions.map(({id,logit})=>({id,logit})),opts)
      console.log(JSON.stringify({actions:result}))
    } else {
      console.log(JSON.stringify({suggestions:recommend(graph,deck,opts)}))
    }
  } catch(error) {
    console.log(JSON.stringify({error:error.message}))
  }
}
