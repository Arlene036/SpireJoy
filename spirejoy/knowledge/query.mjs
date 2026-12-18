// Spire Joy · build graph v1. No training, inference or filesystem dependencies.
// graph = JSON.parse(...). ordered = a chronological list of card ids.
// focus = optional earliest focal card of the chosen plan. Other cards still contribute.
// offers = optional legal actions. Omit to explore cards not already owned.
// Scores are bounded heuristics. Only the policy should decide whether to take or skip.
export function recommend(graph, ordered, options = {}) {
  const clean = id => id.replace(/^CARD[.]/, '').replace(/[+]$/, '')
  const by = new Map(graph.nodes.map(n => [n.id, n]))
  const ids = ordered.map(clean)
  if (!ids.length) return []
  const first = clean(options.focus || ids[0])
  if (!ids.includes(first)) throw Error("Focus must belong to the current deck")
  for (const id of ids) if (!by.has(id)) throw Error('Unknown card ' + id)
  const hero = by.get(first).hero
  if (ids.some(id => by.get(id).hero !== hero)) throw Error('Use one character pool at a time')
  const offered = options.offers ? new Set(options.offers.map(clean)) : null
  const coop = options.coop ?? ids.some(id => by.get(id).coop)
  const set = new Set(ids)
  const has = id => set.has(id)
  const inRole = (id, role) => graph.roles[role].includes(id)
  const count = role => ids.filter(id => inRole(id,role)).length
  const loss = count('loss'), power = count('strength'), multi = count('multi')
  const vuln = count('vulnerable'), draw = count('draw'), discard = count('discard')
  const wave = has('CORROSIVE_WAVE'), knives = count('knives'), poison = count('poison')
  const active = power || (has('RUPTURE') && loss)
  const pool = new Map()
  // Index directional candidates. A second copy strengthens role coverage but is not
  // another independent vote for all of the same neighbors.
  for (const from of set) {
    const n = by.get(from)
    const influence = (from === first ? 1 : from === ids.at(-1) ? .91 : .72)
      * (n.rarity === 'Basic' && ids.length > 1 && from !== first ? .38 : 1)
    for (const group of n.groups) group.targets.forEach((to, i) => {
      const target = by.get(to)
      if (offered ? !offered.has(to) : has(to)) return
      if ((target.coop && !coop) || ['Token','Basic','Ancient'].includes(target.rarity)) return
      if (!pool.has(to)) pool.set(to, [])
      pool.get(to).push({from, need:group.need, base:group.prior[i], value:group.prior[i]*influence})
    })
  }
  const results = []
  for (const [id, via] of pool) {
    via.sort((a,b) => b.value-a.value)
    const fits = role => inRole(id,role)
    const lead = via[0]
    let raw = lead.value + Math.min(.19, via.slice(1).reduce((a,b)=>a+b.value*.14,0))
    const mods = []
    function change(delta, why) { raw += delta; mods.push({delta,why}) }
    if (has('RUPTURE') && fits('loss')) {
      if (!loss) change(.29,'撕裂还缺稳定的失血触发')
      else change(-Math.min(.48,.22*loss),'已有失血手段，降低重复投入')
    }
    if (id === 'RUPTURE') {
      if (loss >= 2) change(.48,'多个失血来源能连续供给力量')
      else if (!loss) change(-.22,'还缺主动失血手段')
    }
    if (fits('multi') && active && multi < 3) change(.33-.11*multi,'已有力量，优先增加受益段数')
    if (id === 'DOMINATE') {
      if (vuln >= 2) change(.34,'已有多张易伤牌可先叠层')
      else if (!vuln) change(-.14,'只能先依赖主宰自身的易伤')
    }
    if ((has('DOMINATE') || has('VICIOUS') || has('BULLY')) && fits('vulnerable') && vuln < 2)
      change(.21,'补持续易伤来源')
    if (fits('burn') && count('mass') && count('burn') > 0) change(-.16,'已有批量和单次消耗，优先找消耗收益')
    if (fits('mass') && count('exhaustPay') && !count('mass'))
      change(.24,'缺一次处理多张牌的手段')
    if (fits('exhaustPay') && count('mass')) change(.16,'已有批量消耗来源')
    if (id === 'PACTS_END' && !count('mass')) change(-.28,'少量消耗未必达到门槛')
    if (wave || has('SPEEDSTER')) {
      if (fits('draw')) {
        if (draw < 2) change(.24-draw*.07,'补同回合抽牌')
        else change(-.12,'已有多张抽牌，考虑回费或结算')
      }
      if (id === 'BULLET_TIME') change(-.46,'提前禁抽会截断后续抽牌')
      if (draw >= 2 && (id === 'ADRENALINE' || (id === 'TACTICIAN' && discard)))
        change(.29,'给连续过牌补能量')
      if (wave && draw >= 2 && fits('poisonPay')) change(.25,'已有抽牌供毒，可以补结算')
    }
    if (id === 'CORROSIVE_WAVE' && draw >= 2) change(.3,'已有足够抽牌起步')
    if (fits('discard') && count('sly') && !discard) change(.2,'补主动弃牌')
    if (fits('sly') && discard && count('sly') < 2) change(.17,'让已有弃牌手段触发奇巧')
    if (['REFLEX','TACTICIAN','UNTOUCHABLE','MEMENTO_MORI'].includes(id) && !discard)
      change(-.28,'尚缺主动弃牌')
    if (fits('knives') && (count('knifePay') || has('KNIFE_TRAP')) && knives < 2)
      change(.24,'补小刀来源')
    if (fits('knifePay') && knives >= 2) change(id === 'KNIFE_TRAP' ? .41 : .19,'已有多处产刀，放大刀量收益')
    if (fits('knives') && knives >= 3 && !fits('knifePay')) change(-.22,'产刀已有余量')
    if (fits('poisonPay') && poison >= 2) change(.2,'有多个毒源可兑现')
    if (fits('poisonPay') && !poison) change(-.24,'缺稳定毒源')
    if (id === 'TRACKING' && count('weak') >= 2) change(.24,'已有持续虚弱')
    if (has(id)) change(-.24*ids.filter(x=>x===id).length,'牌组已有同名组件')
    const score = Math.round(Math.max(0,Math.min(1,raw/1.8))*10000)/10000
    results.push({id,name:by.get(id).name,score,from:lead.from,need:lead.need,via,mods,evidence:(graph.evidence||[]).filter(e=>e.to===id && via.some(v=>v.from===e.from))})
  }
  return results.sort((a,b)=>b.score-a.score)
}

// Optional §7 adapter. The caller supplies legal, masked actions and the policy's real logits.
// A null or unrelated action (e.g. skip) gets no graph bonus. No automatic choice is made.
export function blend(graph, ordered, actions, {lambda=0,temperature=1,...opts}={}) {
  if (!Number.isFinite(temperature)||temperature<=0||!Number.isFinite(lambda)||lambda<0)
    throw Error('Invalid lambda or temperature')
  if (!actions.length) return []
  if(actions.some(a=>!Number.isFinite(a.logit) && a.logit!==-Infinity)) throw Error("Invalid logit")
  const key = id => id?.replace(/^CARD[.]/,'').replace(/[+]$/,'')
  const ranked = recommend(graph,ordered,{...opts,offers:actions.map(a=>a.id).filter(Boolean)})
  const K = new Map(ranked.map(a=>[a.id,a.score]))
  const logits = actions.map(a => (a.logit+lambda*(K.get(key(a.id))||0))/temperature)
  const top = Math.max(...logits)
  if (!Number.isFinite(top)) throw Error('A finite logit is required')
  const ex = logits.map(x=>Math.exp(x-top))
  const sum = ex.reduce((x,y)=>x+y,0)
  return actions.map((a,i)=>({...a,K:K.get(key(a.id))||0,probability:ex[i]/sum}))
}
