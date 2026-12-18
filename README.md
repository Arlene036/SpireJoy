# SpireJoy · Graph 12

SpireJoy trains one A10 policy for the Ironclad and Silent. A directed knowledge graph connects the cards in the deck to each offer. A separate rule model scores what happened in combat. The policy can pick any legal option, including skip.

**The graph changes the draft. Its effect on successful runs depends on how it is weighted.** With early gain 64, disabling the graph changes at least one draft in 212 of 256 paired runs. Keeping it on yields 58 proxy highlights in 182 wins, versus 44 in 184 wins without it. This exploratory comparison needs a fresh panel. The 31.87% highlight share of wins is below the 70% goal.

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

    Early gain 32 or 64 • same parameters across the two heroes
    Independent JoyRM 16 • score actual combat events at run end
    Training • clipped PPO + KL + 0.05 × paired draft ranking
```

Deck tokens retain identity, count and upgrade state. The third block reads an extra message for each draft option. It averages the normalized embeddings of connected deck tokens separately for incoming and outgoing edges. The graph covers 183 nodes in v0.115.0. The single-player mapping for the v0.111.0 simulator supports 165 sources and 161 offers. Both ends of an early edge must have an offer mapping.

$$
h'_i = h_i + \lambda\,\mathrm{RMS}(h_i)
\sum_{d\in\{+,-\}}m_{i,d}\odot(a_d+b_d\odot\hat h_i)
$$

Each direction has a mean message $m_{i,d}$ and two learned vectors $a_d,b_d$. These 1,024 parameters are shared across both characters and all cards. The main early gain is 32. Two supplementary arms use 64 throughout training. Before block four a gated projection adds ten fields per offer covering gaps, existing support, duplication, acquisition order and act. The same model also computes $z^0$ with both graph paths disabled. If $z^G$ is the score with both paths enabled, the draft score is

$$
z_i=z_i^0+(1+\alpha_i)(z_i^G-z_i^0)+.8\gamma_i\min(10,\max_j z_j^0-z_i^0).
$$

A shared [44-parameter mixer](spirejoy/g12_model.py) reads the ten fields, their deviations from the menu mean, the clipped deficit and the scaled graph shift. Two tanh outputs start at zero. They can amplify or dampen the graph effect and recover or widen a score deficit. Offers with an empty summary receive zero adjustment. The other two routes do not use the mixer.

## Training

The three shared Transformer blocks are frozen. Gradients reach the early message through block three. Four full-batch Adam updates train the draft, other build and combat routes together. Each update uses the same 64 simulated runs, 1,340 draft menus, 768 other build decisions and 1,536 combat decisions. At 256 draft states, every legal option has two simulated continuations. Those 2,060 outcomes supervise pairwise ranking. At two of the four states per run all legal actions receive two additional draws. The first state prioritizes confident decisions and directional edges. The second targets disagreements in relative binary outcomes. This yields 3,092 training continuations. A separate 514 continuations on the second set test new policy randomness on known states. Forced actions stay out of PPO. Joint and matched W, including their early gain 64 variants, split the ranking loss equally between graph-on and graph-off scores.

$$
L = L_{\mathrm{clipped\ PPO}} + \sum_b w_b \beta_b D_{\mathrm{KL}}(p_{old}\Vert p) + .05L_{\mathrm{fork}}
$$

The sampler and the loss both use draft temperature 1.5 and 16% uniform exploration. The other routes use temperature 1. The starting checkpoint has prior graph and JoyRM exposure. The W controls use binary wins for both PPO and ranking during this update. [JoyRM 16](spirejoy/JOYRM16.md) uses combat output, engine support, synergy, realization, resource conversion, reuse and one strongest style bonus. It receives no graph logs. Terminal reward is $W(.10+.90J^2)$. No reward depends on card identity, following a graph recommendation, skipping, deck size or remaining HP. Training excludes human actions, ratings, video and community pick rates.

## What the policy uses

The joint actor changes its top choice on 111 of 941 fixed menus when the graph is removed. Doubling both gains at inference raises that count to 192. Of 425 matched context changes, the relative score moves with the graph-defined need in 222 cases without the graph, 294 with it and 333 at double gain. The learned mixer attenuates the graph shift for 1,581 of 1,584 nonempty candidate summaries at normal gain.

The supplementary early gain 64 actor changes 104 of 941 decisions when the graph is removed and responds to 264 of 425 context changes. Its KL check reduces two updates. Higher training gain does not guarantee greater reliance on the graph. The context probes measure directional agreement. Gameplay quality is evaluated separately.

## Matched A10 evaluation

Each configuration plays the same 128 seeds per character using greedy actions. H denotes a win reaching the fixed role-specific [Pulse threshold](spirejoy/pulse_reward.py) from a separate simulation reference. It is a proxy with partial event overlap with JoyRM. No test run has a human rating.

Two draws uses the original continuation budget. More draws adds both batches of extra samples. The mixer control uses all ranking weight on graph-on scores. Joint uses both paths for ranking. The next three rows change inference only. The 2× setting doubles the early and late graph gains together. The early gain 64 rows cover two training runs followed by a graph removal test on the JoyRM actor. These supplementary tests reuse the same seeds and are exploratory.

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Two draws · W | 193/256 (75.39%) | 43/193 (22.28%) | 43/256 (16.80%) | 106 · 25 | 87 · 18 | 0 |
| Two draws · JoyRM | 190/256 (74.22%) | 59/190 (31.05%) | 59/256 (23.05%) | 107 · 33 | 83 · 26 | 0 |
| More draws | 202/256 (78.91%) | 55/202 (27.23%) | 55/256 (21.48%) | 113 · 32 | 89 · 23 | 0 |
| More draws + mixer | 183/256 (71.48%) | 51/183 (27.87%) | 51/256 (19.92%) | 99 · 27 | 84 · 24 | 0 |
| Matched W | 173/256 (67.58%) | 50/173 (28.90%) | 50/256 (19.53%) | 97 · 26 | 76 · 24 | 0 |
| Joint | 187/256 (73.05%) | 50/187 (26.74%) | 50/256 (19.53%) | 107 · 29 | 80 · 21 | 0 |
| Joint without mixer | 187/256 (73.05%) | 49/187 (26.20%) | 49/256 (19.14%) | 107 · 27 | 80 · 22 | 0 |
| Joint without graph | 190/256 (74.22%) | 43/190 (22.63%) | 43/256 (16.80%) | 106 · 26 | 84 · 17 | 0 |
| Joint at 2× | 176/256 (68.75%) | 48/176 (27.27%) | 48/256 (18.75%) | 98 · 27 | 78 · 21 | 0 |
| Early gain 64 · W | 177/256 (69.14%) | 46/177 (25.99%) | 46/256 (17.97%) | 99 · 24 | 78 · 22 | 0 |
| Early gain 64 · JoyRM | 182/256 (71.09%) | 58/182 (31.87%) | 58/256 (22.66%) | 101 · 33 | 81 · 25 | 0 |
| Early gain 64 · graph off | 184/256 (71.88%) | 44/184 (23.91%) | 44/256 (17.19%) | 104 · 24 | 80 · 20 | 0 |

With early gain 64 the matched binary-reward actor records 46 highlights and 177 wins. The JoyRM actor gains 4.69 percentage points in highlights per start, with a paired 95% interval of −0.39 to +9.77. Against graph removal the corresponding difference is +5.47 points [−0.39, +11.33]. Intervals use 5,000 stratified paired resamples and are unadjusted for multiple comparisons. The two-draw JoyRM actor still has 59 highlights. No new actor has established an improvement over it.

The offline bundle defaults to `joint`. Select `--policy boost` to test the higher training gain, `--policy boff` to disable its graph, `--policy bwin` for its matched win control or `--policy prior` for the two-draw JoyRM actor.

[Full report and reproduction](spirejoy/GRAPH12.md) · [Training](spirejoy/g12_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Paired statistics](spirejoy/results/graph12.json) · [First different draft](spirejoy/results/graph12-pairs.json) · [Direction checks](spirejoy/results/graph12-probe.json) · [Early gain trial](spirejoy/results/graph12-boost.json) · [All legal alternatives](spirejoy/results/graph12-first.json)

The offline package runs the simulator locally. The repository contains source and aggregate counts. Local model weights, original trajectories, recordings and game files are excluded. No live assistant was changed.
