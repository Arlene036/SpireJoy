# SpireJoy · Graph 9

SpireJoy trains one joint A10 policy for the Ironclad and Silent. The build tower reads directed card relationships before its final attention layer. A separate rule model scores combat evidence at the end of each run. There is no payout for following the graph.

**Increasing graph gain changed more choices without improving the highlight rate.** The ordinary and stronger suffix policies both produced 9 proxy highlights per 96 starts. Their paired difference had a 95% interval of −5.21 to +5.21 percentage points. The stronger policy won 72 times, leaving highlights at 12.5% of wins, below the 70% target. The matched ordinary win-only update produced 14 highlights in 69 wins.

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

The training batch contains 64 starts across both characters. Four draft menus per run produce 256 forks and 1,030 legal options. Every option gets two rollouts on paired policy RNG streams. The 2,060 branches share their starting runs. Coverage sampling uses anonymous offer identities and current support to allocate simulation effort.

All actors train for four full-batch Adam steps from one graph-exposed parent. The two win controls use binary rewards during this update. PPO uses the actual draft sampler with temperature 1.5 and a 16% uniform mixture. Each tower has a KL budget. The auxiliary ranking loss compares mean terminal returns for all options at the same fork and has weight 0.05.

The suffix update uses the earliest added fork in each run. Half the PPO weight goes to decisions after an intervention. Their advantages compare two continuations after the *same* forced pick. The intervention itself receives no PPO gradient from these branches. Ranking still covers all four forks. The graph gain starts at 4 and proposes increments of 1 or 3, subject to joint KL backtracking. The double-at-inference row uses the ordinary suffix weights unchanged.

## Matched A10 results

Each actor plays the same 48 seeds per character with greedy actions. H is a win above a fixed, role-specific [Pulse](spirejoy/pulse_reward.py) threshold. This simulator proxy shares evidence with the training reward. There are no human judgments on these runs.

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| One fork per run | 73/96 (76.04%) | 12/73 (16.44%) | 12/96 (12.50%) | 42 · 10 | 31 · 2 | 0 |
| Four forks · win only | 78/96 (81.25%) | 9/78 (11.54%) | 9/96 (9.38%) | 43 · 8 | 35 · 1 | 0 |
| Four forks | 70/96 (72.92%) | 12/70 (17.14%) | 12/96 (12.50%) | 41 · 10 | 29 · 2 | 0 |
| Four forks · off | 73/96 (76.04%) | 18/73 (24.66%) | 18/96 (18.75%) | 42 · 15 | 31 · 3 | 0 |
| Suffix · win only | 69/96 (71.88%) | 14/69 (20.29%) | 14/96 (14.58%) | 40 · 11 | 29 · 3 | 0 |
| Suffix · JoyRM | 71/96 (73.96%) | 9/71 (12.68%) | 9/96 (9.38%) | 43 · 9 | 28 · 0 | 0 |
| Suffix · off | 68/96 (70.83%) | 13/68 (19.12%) | 13/96 (13.54%) | 41 · 11 | 27 · 2 | 0 |
| Suffix · double at inference | 71/96 (73.96%) | 11/71 (15.49%) | 11/96 (11.46%) | 44 · 11 | 27 · 0 | 0 |
| Larger training steps | 72/96 (75.00%) | 9/72 (12.50%) | 9/96 (9.38%) | 44 · 7 | 28 · 2 | 0 |
| Larger steps · off | 69/96 (71.88%) | 13/69 (18.84%) | 13/96 (13.54%) | 41 · 11 | 28 · 2 | 0 |

## Does the model use graph information?

The training log measures top-choice changes with the graph switched off at every step. Separate interventions remove queries, rotate relations between actions, and vary gain on 941 fixed menus. A second probe changes only the deck history presented to the graph on 425 pairs. A third probe disables all queries and measures how the learned policy reacts to the full visible state.

The combat audit checks whether an altered pick relates to a held card, whether the pair survives to the final deck and whether a resource transfer reaches a play that deals damage or absorbs a hit. This narrow test misses some indirect effects. The all-action audit keeps the continuation actor fixed at 33 historical disagreement points, so its results describe the draft intervention in isolation.

Removing queries changed 100 of 941 choices after ordinary suffix training and 118 after stronger training. In the stronger model, 95 of those changes occurred where the original lead was below one logit. On the 425 paired inputs, the ordinary policy moved scores toward the changed need 333 times, compared with 137 when relation features were assigned to the wrong offers. With queries disabled, the stronger actor changed only 27 of the parent’s 941 choices. These tests demonstrate input sensitivity. Durable knowledge transfer remains unproven.

## Reproduction

[Research report and commands](spirejoy/GRAPH9.md) · [Training](spirejoy/g9_fit.py) · [Graph encoder](spirejoy/knowledge/README.md) · [Results](spirejoy/results/graph9.json) · [Coverage](spirejoy/results/graph9-coverage.json) · [Graph interventions](spirejoy/results/graph9-probe.json) · [Query-free tests](spirejoy/results/graph9-context.json) · [Combat audit](spirejoy/results/graph9-use.json) · [All-action audit](spirejoy/results/graph9-credit.json) · [Fixed-menu gaps](spirejoy/results/graph9-gaps.json) · [Card margins](spirejoy/results/graph9-margins.json)

The local Apple Silicon bundle contains the offline simulator, weights, independent scorer and a searchable draft viewer. The public repository contains code and aggregate results. Reproduction requires the local simulator build, parent checkpoint and evaluation fixtures. The in-game assistant is unchanged.
