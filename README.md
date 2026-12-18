# SpireJoy · Graph 10

SpireJoy trains one A10 policy for the Ironclad and Silent. A directed knowledge graph connects the cards in the deck to each offer. A separate rule model scores what happened in combat. The policy can pick any legal option, including skip.

**The graph influences draft choices.** Removing both graph inputs changed 137 of 941 choices for the policy trained with an early message coefficient of 32. With the same weights and 256 matched starts, enabling both inputs raised highlight wins from 32 to 55 at 168 wins each. Keeping just the later summary produced 57 highlight wins and 175 wins. The early message alone has no clear advantage on these starts.

## Model

```text
BUILD INPUT • visible tokens at the reward menu
[run / hero, act, floor, A10, HP, gold] [boss] [map] [relic A] [potion B]
[deck A × 2] [deck B+] [deck C] ... [offer A] [offer B+] [offer C] [skip]

COMBAT INPUT • visible tokens at a play decision
[run] [player] [enemy A] [power] [hand A] [hand B+] [pile C] ...
[play A → enemy A] [play B] [end turn]

  IDs + section + category embeddings + MLP(numerical fields, static features)
                    [x₀] [x₁] ... [xₙ]   width 256
                                    │
           ┌── Frozen shared Transformer blocks 1 and 2 ───┐
           │ U = RMSNorm(X)                                │
           │ Q = U Wq    K = U Wk    V = U Wv              │
           │ Y = X + SelfAttention(Q,K,V)    4 heads × 64  │
           │ X′ = Y + SwiGLU(RMSNorm(Y))    256 → 704 → 256│
           └─────────────┬────────────────────────────┬────┘
                         │                            │
    DRAFT ONLY           │                            │
    [held B+] → [offer A]│   forward mean             │
    [offer A] → [held C] │   reverse mean             │
          └───────────→  +  shared vectors × gain     │
            [A′] [B′] [C′] [skip]                     │
                         │                            │
             Frozen block 3 • same weights on both paths
                         │                            │
              BUILD TOWER                       COMBAT TOWER
    [gap] [supply] [order] ...                        │
      10 fields per offer                             │
    linear + learned gate → +                         │
            [A″] [B″] [C″] [skip]                     │
                         │                            │
               Block 4B + RMSNorm           Block 4C + RMSNorm
               Q ← state, options           Q ← state, actions
               K,V ← visible tokens         K,V ← visible tokens
               SiLU(option + kind + state) on each tower
                 ┌───────┴────────┐                   │
             Draft 256→1    Other build 256→1   Combat 256→1
               one logit per legal option or action

   Independent JoyRM 16 • score recorded combat evidence at run end
   Training • clipped PPO + KL per route + 0.05 × draft fork ranking
```

Deck tokens retain identity, count and upgrade state. The third block reads an extra message for each draft option. It averages the normalized embeddings of connected deck tokens separately for incoming and outgoing edges. The graph covers 183 nodes in v0.115.0. The single-player mapping for the v0.111.0 simulator supports 165 sources and 161 offers. Both ends of an early edge must have an offer mapping.

$$
h'_i = h_i + \lambda\,\mathrm{RMS}(h_i)
\sum_{d\in\{+,-\}}m_{i,d}\odot(a_d+b_d\odot\hat h_i)
$$

Each direction has a mean message $m_{i,d}$ and two learned vectors $a_d,b_d$. These 1,024 parameters are shared across both characters and all cards. The coefficient $\lambda$ scales the message. A zero coefficient keeps the later summary. Before block four, a gated projection adds ten fields per offer covering gaps, existing support, duplication, acquisition order and act. Removing both inputs preserves the learned weights. No edges means no change to the menu.

## Training

The three shared Transformer blocks are frozen. Gradients reach the early message through block three. Four full-batch Adam updates train the draft, other build and combat routes together. Each update uses the same 64 simulated runs, 1,340 draft menus, 768 other build decisions and 1,536 combat decisions. At 256 draft states, every legal option has two simulated continuations. Those 2,060 outcomes supervise pairwise ranking. Forced actions stay out of PPO.

$$
L = L_{\mathrm{clipped\ PPO}} + \sum_b w_b \beta_b D_{\mathrm{KL}}(p_{old}\Vert p) + .05L_{\mathrm{fork}}
$$

The sampler and the loss both use draft temperature 1.5 and 16% uniform exploration. The other routes use temperature 1. The starting checkpoint has prior graph and JoyRM exposure. The W controls use binary wins for both PPO and ranking during this update. [JoyRM 16](spirejoy/JOYRM16.md) uses combat output, engine support, synergy, realization, resource conversion, reuse and one strongest style bonus. It receives no graph logs. Terminal reward is $W(.10+.90J^2)$. No reward depends on card identity, following a graph recommendation, skipping, deck size or remaining HP. Training excludes human actions, ratings, video and community pick rates.

## What the policy uses

On 941 fixed menus, removing the early message changes 39 choices for the model trained at 16 and 62 for the model trained at 32. Turning both graph paths off changes 146 and 137 respectively. Once both paths are off, these two policies differ from the summary-trained policy with its graph also off on only 5 and 10 menus. Query-time influence is clear. Transfer into the policy weights remains uncertain.

In 425 synthetic state pairs with the same menu and different graph gaps, the relative score moved toward the new gap 303 times for the 32 model, 221 with both paths off and 306 with the early directions reversed. The direction test keeps the later summary intact. These observations give little evidence that the early path distinguishes the two roles of an edge.

## Matched A10 evaluation

Each configuration plays the same 128 seeds per character using greedy actions. The ten configurations share seeds. H denotes a win reaching the fixed role-specific [Pulse threshold](spirejoy/pulse_reward.py) from a separate simulation reference. It is a proxy with partial event overlap with JoyRM. No test run has a human rating.

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Summary only · W | 173/256 (67.58%) | 48/173 (27.75%) | 48/256 (18.75%) | 96 · 30 | 77 · 18 | 0 |
| Summary only · JoyRM | 171/256 (66.80%) | 49/171 (28.65%) | 49/256 (19.14%) | 93 · 29 | 78 · 20 | 0 |
| 16 · W | 182/256 (71.09%) | 52/182 (28.57%) | 52/256 (20.31%) | 104 · 28 | 78 · 24 | 0 |
| 16 · JoyRM | 173/256 (67.58%) | 46/173 (26.59%) | 46/256 (17.97%) | 101 · 32 | 72 · 14 | 0 |
| 16 · early off | 177/256 (69.14%) | 46/177 (25.99%) | 46/256 (17.97%) | 97 · 29 | 80 · 17 | 0 |
| 16 · graph off | 171/256 (66.80%) | 40/171 (23.39%) | 40/256 (15.62%) | 97 · 22 | 74 · 18 | 0 |
| 16 · inference doubled | 173/256 (67.58%) | 50/173 (28.90%) | 50/256 (19.53%) | 98 · 30 | 75 · 20 | 0 |
| 32 · JoyRM | 168/256 (65.62%) | 55/168 (32.74%) | 55/256 (21.48%) | 94 · 34 | 74 · 21 | 0 |
| 32 · early off | 175/256 (68.36%) | 57/175 (32.57%) | 57/256 (22.27%) | 94 · 32 | 81 · 25 | 0 |
| 32 · graph off | 168/256 (65.62%) | 32/168 (19.05%) | 32/256 (12.50%) | 94 · 16 | 74 · 16 | 0 |

The full graph at 32 gained 8.98 percentage points in H per start versus disabling both graph inputs (95% paired bootstrap interval 4.30 to 14.06). Against the same weights with only the summary enabled, the change was −0.78 points (−5.08 to 3.52). All seven lost wins in the aggregate came from Silent. The summary-only inference setting for these weights, strongcut, is an exploratory offline candidate selected after evaluation.

Reward comparisons remain inconclusive. With the early coefficient fixed at 16, training with JoyRM yielded six fewer highlight wins than the matched W control. The coefficient of 32 lacks a matching W training run. No configuration reached 70% H among wins. The next validation needs fresh starts and more independent continuations for high-margin alternatives.

[Full report and reproduction](spirejoy/GRAPH10.md) · [Training](spirejoy/g10_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Paired statistics](spirejoy/results/graph10.json) · [First different draft](spirejoy/results/graph10-pairs.json) · [Direction checks](spirejoy/results/graph10-direction.json)

The offline package runs the simulator locally. The repository contains source and aggregate counts. Local model weights, original trajectories, recordings and game files are excluded. No live assistant was changed.
