# SpireJoy · Graph 8

SpireJoy trains one joint A10 policy for the Ironclad and Silent. The build tower reads directed card relationships before its final attention layer. A separate rule model scores combat evidence at the end of each run. There is no payout for following the graph.

**The ramped policy won 54 of 80 matched starts, with 16 proxy highlights.** Highlights accounted for 29.6% of wins, below the 70% target. The win-only update produced 51 wins with 15 highlights. The ramp's difference in highlights per start was +1.25 percentage points with a paired 95% interval from −7.50 to +10.00. The data do not establish an improvement.

## Policy architecture

```text
BUILD INPUT TOKENS (one box per visible entity or legal action)
[run • role, act, floor, HP, gold] [boss] [map] [potion] [relic] ...
[deck card A] [deck card A] [deck card B+] ... [offer A] [offer B+] [offer C] [skip]

COMBAT INPUT TOKENS
[run] [player] [enemy] [power] [hand A] [hand B+] [pile C] ...
[play A → target] [play B] [end turn]

            ID + section + category embeddings
            + MLP(numeric fields, static features)
                  [x₀] [x₁] ... [xₙ]   width 256
                              │
          ┌──── Shared frozen Transformer × 3 ────┐
          │ U = RMSNorm(X)                         │
          │ Q = U Wq     K = U Wk     V = U Wv    │
          │ Y = X + SelfAttention(Q,K,V)  4 × 64  │
          │ X′= Y + SwiGLU(RMSNorm(Y)) 256→704→256│
          └───────────────────┬────────────────────┘
                 ┌────────────┴─────────────────────┐
           BUILD TOWER                        COMBAT TOWER
  [held → gap → offer]  [offer → need → held]       │
     [x_A] [x_B] [x_C] [0] • 10 per action          │
       │                │                           │
    Linear A       gate [x_i, x_i − mean(x)]        │
    10 → 256       20 → 1 → 1 + tanh                │
       └─────────────── × base gain                 │
     add RMS × gated projection to A/B/C            │
              ↓   ↓   ↓                             │
     [state] [A] [B] [C] [skip]                     │
               │                                    │
               ↓                                    ↓
     Block 4B + RMSNorm                    Block 4C + RMSNorm
     Q from state and options              Q from state and actions
     K,V from visible tokens               K,V from visible tokens
     SiLU(option + kind + state)           SiLU(option + kind + state)
       ┌───────┴─────────────┐                       │
 Draft 256→1         Other build 256→1        Combat 256→1
 [logit A] [logit B] [logit C] [skip]           [logit per action]

 Independent terminal JoyRM • outcome and boss events only
 Loss • clipped PPO + KL on three routes + 0.05 × fork ranking on draft
```

Each card offer has ten bounded features for the current deck's unmet needs, support for the offer, acquisition order, duplicates and act. The policy compares the offer with the legal menu mean. The shared gate has 20 learned coefficients and the shared projection has 2,560.

$$
g_i=g(1+\tanh(x_i u+(x_i-\bar x)v)),\qquad h'_i=h_i+g_i\,\mathrm{RMS}(h_i)\,x_i A .
$$

Skip and unmapped cards have no direct increment. The final attention layer can still change their scores. All graph features vanish for an unsupported menu. The graph covers v0.115.0 and the local simulator uses v0.111.0. The single-player mapping retains 165 context sources and 161 candidate targets. Matching names do not guarantee identical mechanics.

[JoyRM 16](spirejoy/JOYRM16.md) uses output, engine, synergy, realization, conversion, reuse and the strongest of six play-style signals. A loss pays zero and a win pays $0.10+0.90J^2$. Human actions and ratings stay out of training. No card-specific preference, skip, small-deck or remaining-health bonus is applied.

## Training and evaluation

All actors start from the same checkpoint with prior exposure to JoyRM and the graph. Each update uses the same 64 fresh simulator runs, 32 per role. On each of 64 menus, two matched continuations cover every legal action including skip, for 512 suffixes. The sampler prioritizes menus with a low-probability supported offer. The training distribution mixes a temperature-1.5 draft softmax with 16% uniform exploration. PPO recomputes that mixture exactly. Four full-batch updates optimize clipped PPO with a KL penalty and a 0.05-weighted pairwise loss over continuation returns.

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Initial 4× | 54/80 (67.50%) | 11/54 (20.37%) | 11/80 (13.75%) | 31 · 7 | 23 · 4 | 0 |
| Win reward 4× | 51/80 (63.75%) | 15/51 (29.41%) | 15/80 (18.75%) | 30 · 9 | 21 · 6 | 0 |
| JoyRM fixed 4× | 52/80 (65.00%) | 12/52 (23.08%) | 12/80 (15.00%) | 30 · 7 | 22 · 5 | 0 |
| Fixed actor off | 49/80 (61.25%) | 11/49 (22.45%) | 11/80 (13.75%) | 31 · 7 | 18 · 4 | 0 |
| Adaptive 4× | 54/80 (67.50%) | 14/54 (25.93%) | 14/80 (17.50%) | 32 · 8 | 22 · 6 | 0 |
| Adaptive actor off | 50/80 (62.50%) | 10/50 (20.00%) | 10/80 (12.50%) | 30 · 6 | 20 · 4 | 0 |
| Inference only 8× | 54/80 (67.50%) | 13/54 (24.07%) | 13/80 (16.25%) | 32 · 8 | 22 · 5 | 0 |
| Ramp to 8× | 54/80 (67.50%) | 16/54 (29.63%) | 16/80 (20.00%) | 33 · 10 | 21 · 6 | 0 |
| Ramp actor off | 50/80 (62.50%) | 10/50 (20.00%) | 10/80 (12.50%) | 30 · 6 | 20 · 4 | 0 |

Every row uses the same 40 starts per character and greedy actions. H denotes a winning run above a frozen simulator highlight threshold. Human enjoyment was not measured. The win-only control uses binary rewards for this update. Graph-off rows retain their trained weights. The 8× inference and ramp arms are exploratory.

## Graph dependence

On 941 identical menus the adaptive policy changed 48, 96 and 162 first choices at base gains 2, 4 and 8 relative to the same network with graph input disabled. With all queries disabled, the adaptive and ramp models differed from the starting network on 12 and 11 menus. The ramp reached a base gain of 8 with a median effective gain of 5.33 among connected candidates during training.

On 1,584 connected offers the median RMS of the injected vector relative to its token rose from 15.7% to 18.5% during the ramp comparison. Inference-only doubling produced 31.4%. Across 425 matched changes to the graph-side deck alone, the adaptive margin moved toward the new gap 327 times and the miswired control did so 129 times. With a single choice replaced at 33 first disagreements and all subsequent decisions held to the same policy, both graph-on and graph-off recommendations yielded 24 wins.

The adaptive actor recorded 31 wins with a traced resource transfer between early picks and subsequent complements. The ramp recorded 22. Its additional highlights came from the Ironclad. Recorded combat links are incomplete. [Training coverage](spirejoy/results/graph8-coverage.json) and [effective residual size](spirejoy/results/graph8-strength.json) distinguish underexplored actions from weak graph injection.

## Reproduction

[Research report and commands](spirejoy/GRAPH8.md) · [Policy training](spirejoy/g8_fit.py) · [Ramp](spirejoy/g8_ramp.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Matched results](spirejoy/results/graph8.json) · [Graph input tests](spirejoy/results/graph8-probe.json) · [Query-free tests](spirejoy/results/graph8-context.json) · [First disagreements](spirejoy/results/graph8-fork.json) · [All candidate continuations](spirejoy/results/graph8-credit.json) · [Per-card margins](spirejoy/results/graph8-margins.json)

The local Apple Silicon bundle contains the offline simulator, tower weights, scorer and a searchable decision viewer. This repository contains the code and aggregate reports. Reproduction requires the local simulator build, parent checkpoint and evaluation fixtures. The in-game assistant is unchanged.
