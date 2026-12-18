# SpireJoy · Graph 7

An experimental joint A10 policy for the Ironclad and Silent. The build tower reads directional relationships between cards. A separate terminal rule model scores realized play. **Graph inputs change choices, but the 2× policy did not outperform the win-only control.** In 80 matched starts it won 54 runs with 10 proxy highlights. The control won 59 with 14. Fixed 4× training recorded 57 wins and 17 highlights, tying the projection-off arm. The in-game assistant is unchanged.

## Architecture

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
     graph features per offer • 10 → 256            │
     add RMS × gain × projection to A/B/C           │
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

A shared zero-initialized matrix adds ten bounded graph features to each mapped reward-card token before the final build attention block. They measure missing support, support already present, acquisition order, duplicates and stage. The skip token receives no direct update. Attention can still change its relative rank. Missing links give zero input. An empty graph query leaves all original logits unchanged.

The terminal [JoyRM 16](spirejoy/JOYRM16.md) uses output, engine, synergy, realization, conversion, reuse and the strongest of six measured play styles. A loss pays zero and a win pays $0.10 + 0.90 J^2$. Human actions, individual card bonuses, agreement with the graph, deck size, skips and remaining health receive no direct reward.

## How much does the graph matter?

On 941 identical menus, switching on the graph changed 37, 78 and 128 top decisions at gains of 1, 2 and 4. In a separate 425-pair test, only the deck sent to the graph changed. All policy tensors stayed fixed. At 2× the preferred candidate margin moved in the direction of the new gap in 308 pairs and the top action changed in 34. Reassigning the features to other options reduced directional agreement to 159 pairs. These probes test sensitivity to the graph's own definitions.

With the projection disabled, the trained network differed from the no-graph control on only 17 of 941 menus. In 13 first-disagreement states, 53 branches covered every legal option. The graph choice produced 10 wins and three highlights. The unassisted choice produced 13 wins and nine highlights. Both arms continued under the same 2× policy. Each action had a single continuation.

## Matched evaluation

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Win only | 59/80 (73.8%) | 14/59 (23.7%) | 14/80 (17.5%) | 31 · 8 | 28 · 6 | 0 |
| JoyRM without graph | 58/80 (72.5%) | 14/58 (24.1%) | 14/80 (17.5%) | 30 · 9 | 28 · 5 | 0 |
| Projection off | 57/80 (71.2%) | 17/57 (29.8%) | 17/80 (21.2%) | 31 · 11 | 26 · 6 | 0 |
| Projection 2× | 54/80 (67.5%) | 10/54 (18.5%) | 10/80 (12.5%) | 31 · 8 | 23 · 2 | 0 |
| Inference 4× | 53/80 (66.2%) | 17/53 (32.1%) | 17/80 (21.2%) | 31 · 12 | 22 · 5 | 0 |
| Fixed 4× training | 57/80 (71.2%) | 17/57 (29.8%) | 17/80 (21.2%) | 31 · 12 | 26 · 5 | 0 |
| Miswired inference | 56/80 (70.0%) | 11/56 (19.6%) | 11/80 (13.8%) | 31 · 9 | 25 · 2 | 0 |
| Miswired training | 57/80 (71.2%) | 15/57 (26.3%) | 15/80 (18.8%) | 30 · 9 | 27 · 6 | 0 |
| Legacy off | 58/80 (72.5%) | 13/58 (22.4%) | 13/80 (16.2%) | 29 · 10 | 29 · 3 | 0 |
| Legacy on | 54/80 (67.5%) | 14/54 (25.9%) | 14/80 (17.5%) | 29 · 8 | 25 · 6 | 0 |

Every row uses the same 40 starts per character. W counts wins and H counts wins above a frozen gameplay threshold. Human enjoyment was not measured. The target of over 70% highlights among wins remains unmet. The fixed 4× training arm is exploratory. Miswiring rotates features among mapped cards in a menu. It preserves menu-level information.

## Reproduction

Each primary arm starts from the same JoyRM-trained checkpoint. The update uses 64 shared simulator runs, three full-batch PPO steps and a common ranking set of 510 parent-policy continuations across all 255 legal actions at 64 training states. The graph is from v0.115.0 and the simulator uses v0.111.0. Names alone cannot establish matching card mechanics.

[Research report and commands](spirejoy/GRAPH7.md) · [Training](spirejoy/g7_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Evaluation](spirejoy/results/graph7.json) · [Fixed menus](spirejoy/results/graph7-probe.json) · [Isolated graph intervention](spirejoy/results/graph7-isolate.json) · [Forks](spirejoy/results/graph7-fork.json) · [Per-card margins](spirejoy/results/graph7-margins.json) · [Fixed 4× training](spirejoy/results/graph7-extra.json)

The local Apple Silicon bundle includes tower weights, an offline simulator, an independent scorer and a searchable decision viewer. The repository contains code and aggregate reports. Reproduction requires local simulator builds, checkpoints and rollout caches.
