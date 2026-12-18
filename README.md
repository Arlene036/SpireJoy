# SpireJoy · Graph 13

SpireJoy trains one A10 policy for the Ironclad and Silent. A directed knowledge graph connects the cards in the deck to each offer. A separate rule model scores what happened in combat. The policy can pick any legal option, including skip.

**Increasing graph weight changed more decisions and did not establish an improvement in highlights.** Training at gain 128 produced 46 highlights in 193 wins. With the same weights and both graph paths off, the model produced 46 in 186 wins. The matched binary-reward control produced 53 in 192 wins. The 70% target remains unmet.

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
    separate weights   → +  gain × messages           │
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
                 │
    [routed score]  [same tower with both graph inputs off]
          └─────┬─────────────┘
     [10 graph fields] [10 centered fields] [deficit] [graph shift]
                │     22 → 2 shared linear weights + tanh
                ├── adjust the graph shift
                └── adjust a fraction of the deficit
               [A] [B] [C] [skip] → masked softmax for draft only

    Early gain 64 or 128 • same parameters across the two heroes
    Independent JoyRM 16 • score actual combat events at run end
    Training • clipped PPO + KL + 0.40 × relative draft ranking
```

Deck tokens retain identity, count and upgrade state. The third block reads an extra message for each draft option. It averages the normalized embeddings of connected deck tokens separately for incoming and outgoing edges. The graph covers 183 nodes in v0.115.0. The single-player mapping for the v0.111.0 simulator supports 165 sources and 161 offers. Both ends of an early edge must have an offer mapping.

$$
h'_i = h_i + \lambda\,\mathrm{RMS}(h_i)
\sum_{d\in\{+,-\}}m_{i,d}\odot(a_d+b_d\odot\hat h_i)
$$

Each direction has a mean message $m_{i,d}$ and two learned vectors $a_d,b_d$. These 1,024 parameters are shared across both characters and all cards. The early graph gain is 64 or 128 during training. Before block four a gated projection adds ten fields per offer covering gaps, existing support, duplication, acquisition order and act. The same model also computes $z^0$ with both graph paths disabled. If $z^G$ is the score with both paths enabled, the draft score is

$$
z_i=z_i^0+(1+\alpha_i)(z_i^G-z_i^0)+.8\gamma_i\min(10,\max_j z_j^0-z_i^0).
$$

A shared [44-parameter mixer](spirejoy/g12_model.py) reads the ten fields, their deviations from the menu mean, the clipped deficit and the scaled graph shift. Two tanh outputs start at zero. They can amplify or dampen the graph effect and recover or widen a score deficit. Offers with an empty summary receive zero adjustment. The other two routes do not use the mixer.

## Training

The three shared Transformer blocks are frozen. Gradients reach the early message through block three. Four full-batch Adam updates train the draft, other build and combat routes together. Each update uses the same 64 simulated runs, 1,340 draft menus, 768 other build decisions and 1,536 combat decisions. At 256 draft states, every legal option has two simulated continuations. Those 2,060 outcomes supervise pairwise ranking. At two of the four states per run all legal actions receive two additional draws. The first state prioritizes confident decisions and directional edges. The second targets disagreements in relative binary outcomes. This yields 3,092 training continuations. A separate 514 continuations on the second set test new policy randomness on known states. Forced actions stay out of PPO. Training splits ranking credit equally between graph-on and graph-off scores.

The model learns how far to move each pair of draft logits from its initial margin. Each path uses its own frozen reference. The parent sampling probabilities assign more comparison weight to options that are plausible at the start. Uniform exploration keeps low-probability options in the comparison.

$$
\begin{aligned}
d_{ij}&=[\bar R_i-\bar R_j]_+ (p^{old}_i+p^{old}_j)\\
m_i^a&=(z_i^a-z_{i,0}^a)/1.5\\
L_{a}&=\frac{\sum_{s,i,j} d_{ij}\log(1+\exp(m_j^a-m_i^a))}{\sum_{s,i,j}d_{ij}}\\
L&= L_{\rm clipped\ PPO}+\sum_b w_b\beta_b D_{\rm KL}(p_{old}\Vert p)+.20(L_{on}+L_{off}).
\end{aligned}
$$

The sampler and the loss both use draft temperature 1.5 and 16% uniform exploration. The other routes use temperature 1. The starting checkpoint has prior graph and JoyRM exposure. The W controls use binary wins for both PPO and ranking during this update. [JoyRM 16](spirejoy/JOYRM16.md) uses combat output, engine support, synergy, realization, resource conversion, reuse and one strongest style bonus. It receives no graph logs. Terminal reward is $W(.10+.90J^2)$. No reward depends on card identity, following a graph recommendation, skipping, deck size or remaining HP. Training excludes human actions, ratings, video and community pick rates.

## What the policy uses

| Policy | Ironclad flips | Silent flips | Total / 941 | Card swaps | Net skips | Aligned on / off | Miswired A / B | Both top on / off |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference JoyRM | 65 | 39 | 104 | 49 | 19 | 264 / 224 | — | 30 / 21 |
| 64 | 33 | 24 | 57 | 24 | -15 | 246 / 217 | 218 / 219 | 26 / 12 |
| 128 | 45 | 25 | 70 | 23 | -33 | 218 / 219 | 235 / 236 | 23 / 14 |

These tests keep the offered cards fixed. Flips compare graph on and off. Alignment counts how often switching the context moves relative scores in the direction predicted by the graph across 425 paired examples. The two placebo columns rotate both sets of graph features among the three card options, leaving skip untouched. The final column requires the graph-favored card to be the top action in both contexts. Matching the graph is a diagnostic. It never enters the reward.

## Matched A10 evaluation

Each configuration plays the same 128 seeds per character using greedy actions. H denotes a win reaching the fixed role-specific [Pulse threshold](spirejoy/pulse_reward.py) from a separate simulation reference. It is a proxy with partial event overlap with JoyRM. No test run has a human rating.

Reference models use absolute logit ranking at weight .05. Absolute ranking increases that weight to .40. The 64 and 128 rows use the relative objective. Off disables both graph inputs on the corresponding trained actor. The inference-only row takes the 64 actor and doubles its early gain without changing its late gain or parameters. The 4× late projection is an exploratory intervention chosen on the fixed panel and reserved continuations. It uses the same test seeds.

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Reference W | 180/256 (70.31%) | 46/180 (25.56%) | 46/256 (17.97%) | 99 · 28 | 81 · 18 | 0 |
| Reference JoyRM | 182/256 (71.09%) | 46/182 (25.27%) | 46/256 (17.97%) | 98 · 24 | 84 · 22 | 0 |
| Reference off | 190/256 (74.22%) | 45/190 (23.68%) | 45/256 (17.58%) | 100 · 26 | 90 · 19 | 0 |
| Absolute ranking | 180/256 (70.31%) | 40/180 (22.22%) | 40/256 (15.62%) | 93 · 23 | 87 · 17 | 0 |
| 64 W | 185/256 (72.27%) | 51/185 (27.57%) | 51/256 (19.92%) | 99 · 35 | 86 · 16 | 0 |
| 64 | 194/256 (75.78%) | 49/194 (25.26%) | 49/256 (19.14%) | 104 · 31 | 90 · 18 | 0 |
| 64 off | 189/256 (73.83%) | 46/189 (24.34%) | 46/256 (17.97%) | 104 · 28 | 85 · 18 | 0 |
| 128 at inference | 189/256 (73.83%) | 53/189 (28.04%) | 53/256 (20.70%) | 103 · 38 | 86 · 15 | 0 |
| 128 W | 192/256 (75.00%) | 53/192 (27.60%) | 53/256 (20.70%) | 106 · 39 | 86 · 14 | 0 |
| 128 | 193/256 (75.39%) | 46/193 (23.83%) | 46/256 (17.97%) | 103 · 33 | 90 · 13 | 0 |
| 128 off | 186/256 (72.66%) | 46/186 (24.73%) | 46/256 (17.97%) | 101 · 30 | 85 · 16 | 0 |
| 64 with 4× late projection | 171/256 (66.80%) | 44/171 (25.73%) | 44/256 (17.19%) | 93 · 31 | 78 · 13 | 0 |

The 64 model is the offline default. Its 194 wins include 49 highlights. Turning the early gain up to 128 at inference produced 53 highlights in 189 wins, a change of +1.56 percentage points per start (paired 95% interval −2.34 to +5.47). The Ironclad gained seven highlights and the Silent lost three. Quadrupling the late projection aligned the model with 337 of 425 graph probes and reduced the win rate by 8.98 points. No trained JoyRM condition beat its matched W-only control on highlights per start.

The Silent still skipped Master Planner as a pick in all 29 offers on the 64 model. Seven offers occurred with at least two supporting discard cards already held. The policy also passed up all 42 Corrosive Wave offers. Support indicates a possible interaction. Only actual combat events can establish that an interaction occurred.

The offline bundle includes a 941-menu policy comparison and 48 first-disagreement reviews. The latter replay all 194 legal actions under one continuation policy. Use `--policy paired` for early gain 64, `amp` for training at 128, `up` for inference at 128, `aoff` to disable the graph on the 128 model and `late` for the exploratory 4× projection.

[Full report and reproduction](spirejoy/GRAPH13.md) · [Training](spirejoy/g13_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Paired statistics](spirejoy/results/graph13.json) · [First different draft](spirejoy/results/graph13-pairs.json) · [Direction checks](spirejoy/results/graph13-probe.json) · [Reserved continuations](spirejoy/results/graph13-branches.json) · [Graph gain sweep](spirejoy/results/graph13-dose.json) · [Late projection](spirejoy/results/graph13-late.json) · [All legal alternatives](spirejoy/results/graph13-first.json)

The offline package runs the simulator locally. The repository contains source and aggregate counts. Local model weights, original trajectories, recordings and game files are excluded. No live assistant was changed.
