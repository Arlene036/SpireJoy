# SpireJoy · Graph 11

SpireJoy trains one A10 policy for the Ironclad and Silent. A directed knowledge graph connects the cards in the deck to each offer. A separate rule model scores what happened in combat. The policy can pick any legal option, including skip.

**Offline experiment.** The extra-stream JoyRM policy reaches 185 wins and 44 rule-defined highlight wins in 256 starts. Its matched win-only control reaches 191 and 49. Neither figure measures human enjoyment. The target of more than 70% highlight wins among victories remains unmet.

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
    common + directed →  +  16× sum + 48× difference  │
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

Each direction has a mean message $m_{i,d}$ and two learned vectors $a_d,b_d$. These 1,024 parameters are shared across both characters and all cards. For direction $d\in\{+1,-1\}$, the factorized adapter learns $a_d=.5c_a+1.5d v_a$ and $b_d=.5c_b+1.5d v_b$. With $\lambda=32$, the sum of the two mean messages receives a coefficient of 16 and the difference receives 48. The direct control learns two independent rows for each term. Both can express the same functions. The parameterization changes the gradient and Adam updates. A zero coefficient keeps the later summary. Before block four, a gated projection adds ten fields per offer covering gaps, existing support, duplication, acquisition order and act. Removing both inputs preserves the learned weights. No edges means no change to the menu.

## Training

The three shared Transformer blocks are frozen. Gradients reach the early message through block three. Four full-batch Adam updates train the draft, other build and combat routes together. Each update uses the same 64 simulated runs, 1,340 draft menus, 768 other build decisions and 1,536 combat decisions. At 256 draft states, every legal option has two simulated continuations. Those 2,060 outcomes supervise pairwise ranking. The extra-stream arms add two policy draws per legal option at one of the four states per run, selected before seeing outcomes. The ranking target averages four draws at those 64 states. Forced actions stay out of PPO.

$$
L = L_{\mathrm{clipped\ PPO}} + \sum_b w_b \beta_b D_{\mathrm{KL}}(p_{old}\Vert p) + .05L_{\mathrm{fork}}
$$

The sampler and the loss both use draft temperature 1.5 and 16% uniform exploration. The other routes use temperature 1. The starting checkpoint has prior graph and JoyRM exposure. The W controls use binary wins for both PPO and ranking during this update. [JoyRM 16](spirejoy/JOYRM16.md) uses combat output, engine support, synergy, realization, resource conversion, reuse and one strongest style bonus. It receives no graph logs. Terminal reward is $W(.10+.90J^2)$. No reward depends on card identity, following a graph recommendation, skipping, deck size or remaining HP. Training excludes human actions, ratings, video and community pick rates.

## What the policy uses

Reversing only the early messages changes 12 of 941 draft choices for the direct policy, 52 for the factorized policy and 50 with extra streams. The direct and factorized policies differ on just three menus with both graph inputs disabled. Doubling both graph coefficients on the extra-stream policy raises its disagreements with its graph-off counterpart from 107 to 196. In 425 synthetic pairs with the same offers but different deck needs, the relative score moves toward the newly favored alternative in 278 pairs at the nominal setting and 309 at double strength. Other state features can differ in this test.

A separate replay changes only the first pick on 32 openings where the factorized and reversed policies disagree, then uses the same factorized policy for every continuation. The original choices lead to 29 wins and six highlights. Reversed choices lead to 25 wins and seven highlights. This selected sample does not establish the value of either direction across all drafts.

## Matched A10 evaluation

Each configuration plays the same 128 seeds per character using greedy actions. H denotes a win reaching the fixed role-specific [Pulse threshold](spirejoy/pulse_reward.py) from a separate simulation reference. It is a proxy with partial event overlap with JoyRM. No test run has a human rating.

| Policy | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| Direct · W | 191/256 (74.61%) | 54/191 (28.27%) | 54/256 (21.09%) | 102 · 29 | 89 · 25 | 0 |
| Direct · JoyRM | 185/256 (72.27%) | 52/185 (28.11%) | 52/256 (20.31%) | 105 · 30 | 80 · 22 | 0 |
| Direct · W · early off | 189/256 (73.83%) | 48/189 (25.40%) | 48/256 (18.75%) | 104 · 28 | 85 · 20 | 0 |
| Direct · JoyRM · early off | 190/256 (74.22%) | 42/190 (22.11%) | 42/256 (16.41%) | 105 · 25 | 85 · 17 | 0 |
| Direct · JoyRM · graph off | 187/256 (73.05%) | 47/187 (25.13%) | 47/256 (18.36%) | 101 · 30 | 86 · 17 | 0 |
| Factorized | 187/256 (73.05%) | 39/187 (20.86%) | 39/256 (15.23%) | 103 · 20 | 84 · 19 | 0 |
| Factorized · reversed | 175/256 (68.36%) | 42/175 (24.00%) | 42/256 (16.41%) | 97 · 24 | 78 · 18 | 0 |
| Extra streams · W | 191/256 (74.61%) | 49/191 (25.65%) | 49/256 (19.14%) | 108 · 31 | 83 · 18 | 0 |
| Extra streams · JoyRM | 185/256 (72.27%) | 44/185 (23.78%) | 44/256 (17.19%) | 101 · 24 | 84 · 20 | 0 |

The extra-stream policy loses 1.95 percentage points in highlights per start against its matched W control. The paired 95% interval spans −6.25 to +2.34 points. All nine primary configurations completed without capped runs.

[Exploratory inference test](spirejoy/results/graph11-weight.json) on the same 256 starts with the same extra-stream weights

| Graph inputs | Wins | Highlights / wins | Highlights / starts | Ironclad W · H | Silent W · H |
|---|---|---|---|---|---|
| Both off | 191/256 | 45/191 (23.56%) | 45/256 (17.58%) | 106 · 29 | 85 · 16 |
| Trained strength | 185/256 | 44/185 (23.78%) | 44/256 (17.19%) | 101 · 24 | 84 · 20 |
| Both doubled | 173/256 | 44/173 (25.43%) | 44/256 (17.19%) | 98 · 29 | 75 · 15 |

With both graph inputs disabled, 230 of 256 runs diverge from the nominal model at a draft. Doubling both coefficients adds five Ironclad highlights and loses five Silent highlights. The larger fraction of highlights among victories comes from fewer wins. The paired difference in highlights per start is 0.00 percentage points with a 95% interval of −5.08 to +5.08. This is an exploratory comparison on reused seeds.

The local bundle defaults to the experimental extra-stream policy. After extracting it, open `menus.html` for 941 paired decisions or run a complete simulation. Use `--policy dark`, `--policy double` or `--policy wdeep` to compare disabled graph inputs, doubled inputs and the matched binary-win policy.

```sh
uv run --no-project python play.py Silent 101143000 --policy deep
```

[Full report and reproduction](spirejoy/GRAPH11.md) · [Training](spirejoy/g11_fit.py) · [Knowledge graph](spirejoy/knowledge/README.md) · [Paired statistics](spirejoy/results/graph11.json) · [First different draft](spirejoy/results/graph11-pairs.json) · [Direction checks](spirejoy/results/graph11-probe.json) · [All legal alternatives](spirejoy/results/graph11-first.json)

The offline package runs the simulator locally. The repository contains source and aggregate counts. Local model weights, original trajectories, recordings and game files are excluded. No live assistant was changed.
