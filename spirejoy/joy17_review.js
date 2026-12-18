// Raw terms, their linear coefficients before clipping, and the nonlinear
// marginal payment on the recorded run are deliberately kept distinct.
const coefficients = {
  output: 0.15, engine: 0.125, synergy: 0.125, realization: 0.10,
  conversion: 0.25, reuse: 0.25
}
const playStyle = {
  strength: '看能转成多少额外伤害。有可比命中时配对，缺少匹配时用有来源的留存力量折半估计。单看战末面板不给分。',
  burst: '看联动直接伤害最集中的回合，占本战有效伤害的份额超过四分之一开始计分，达到四分之三计满。',
  exhaust_cycle: '取两条路线中较高的一项。主动消耗带来战果，或消耗后有效重抽并复用。原牌消耗比例参与计算，剩余张数只供复盘。',
  sly_cycle: '看主动弃掉的可触发目标里有多少实际生效，能否反复触发并继续产生战果。',
  poison: '看有来源且已结算的毒伤所占份额。未结算的毒层不给分。',
  shiv: '看有额外联动或能追溯到先前安装的能力的小刀战果。仅生成一把小刀并打出不足以计分。'
}
function annotateReward(g, current) {
  const mode = $('set').value === 'examples' ? 'example' : $('actor').value
  const description = mode === 'example'
    ? '规则样例，独立于两组策略的评测。'
    : mode === 'win17'
      ? '这组按胜负训练，本局胜负回报为 1。下方用同一套 JoyRM 规则事后评分。'
      : '这组按 JoyRM 训练。下方展示规则对这一局的评分。'
  const box = document.createElement('p')
  box.textContent = description + ' 每行右侧小字表示单独关闭这一项会少拿多少回报。各项影响不可直接相加。'
  document.querySelector('.hero').before(box)
  const guide = document.createElement('details')
  guide.innerHTML = '<summary>六种玩法如何得分？</summary>' + styles.map(key =>
    '<p><b>' + names[key] + '</b>　' + playStyle[key] + '</p>').join('')
  document.querySelector('.grid').after(guide)
  for (const key of [...terms, ...styles]) {
    const weight = document.createElement('span')
    weight.style.cssText = 'display:block;font-size:.74rem;color:var(--muted)'
    weight.textContent = terms.includes(key)
      ? '权重 ' + (100 * coefficients[key]) + '%'
      : current.top === key ? '按 15% 计入' : '未计入加分'
    $('b_' + key).append(weight)
    const cell = $('b_' + key).parentElement.lastElementChild
    const detail = document.createElement('small')
    if (off.has(key)) {
      detail.textContent = '已关闭'
    } else {
      off.add(key)
      const loss = Math.max(0, current.r - recalc(g.q).r)
      off.delete(key)
      detail.textContent = loss === 0 ? '不变' : loss < 0.0005 ? '少于 0.001' : '−' + fmt(loss)
      detail.title = '关闭后减少 ' + loss.toFixed(6)
    }
    cell.append(detail)
  }
}
