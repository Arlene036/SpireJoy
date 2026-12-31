# SpireJoy · Scratch 119

A self-play agent for Ironclad and Silent uses a shared Transformer encoder, separate Build and Combat towers, a directed knowledge graph and a rule-based terminal reward model. Training starts from random policy weights. Human card picks and demonstrations do not enter the training set.

**A10 results.** In 1,000 paired starts per hero, the joint actor cleared Act 1 in 239 and 144 runs and Act 2 in 12 and 2 runs respectively. Neither hero completed a run. Rule-qualified wins per start were zero. The share among wins is undefined. This checkpoint is for offline research. The game advisor is unchanged.

[Study and replication](spirejoy/GRAPH119.md) · [Protocol](spirejoy/GRAPH119_PLAN.md) · [Training checks](spirejoy/results/graph119-training.json) · [Paired results](spirejoy/results/graph119.json) · [Draft choices](spirejoy/results/graph119-choices.json) · [Fixed decisions](spirejoy/results/graph119-effects.json) · [Closed-loop validation](spirejoy/results/graph119-rollouts.json)

## Model architecture

Each token belongs to the current decision. Both attention layers use queries, keys and values projected from the same normalized token sequence. The graph assigns a soft bias to relationships available in the current deck. It preserves total take probability. The policy can skip or switch direction.

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [Run] [Boss] [Deck pool] [Relic pool] [Deck card × count] [Relic]
         [Deck card+] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 State includes hero, act and contextual resources.
 Card tokens carry entity ID, location and available state such as upgrades.
 Take tokens also receive the matching deck multiplicity divided by five.

        Section + ID + categorical embeddings + optional pooled IDs
                                     +
        210 numeric fields and 48 static features per token
                   symlog → Linear(48) → SiLU → Linear(32)
                                     │
                  [x0] [x1] [x2] ... [xn]   width 32
                                     │
                   Shared Transformer block 1
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset
              │            + graph bias            │
              │            softmax(T=.35)       softmax(T=.30)
              ╰──────────────┘                     │
            [P(A)] [P(B+)] [P(C)] [P(skip)]     [P(X)] [P(Y)] ...

 EACH BLOCK   U = RMSNorm(X)           Q = UWq    K = UWk    V = UWv
              Y = X + SelfAttention(Q,K,V)         two heads of width 16
              H = Y + SwiGLU(RMSNorm(Y))           32 → 80 → 32
 EACH HEAD    one logit per action, using the option, state and action kind
              score = wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c

 MAP         [Run] [Boss] [Deck cards ...] [Relics ...] [Route A] [Route B]
 CAMP        [Run] [Boss] [Deck cards ...] [Relics ...] [Rest] [Smith] ...
               └─ Copy of the build encoder, blocks 1 + 2B and action head
                  Rank each legal option with paired simulated outcomes
                  Freeze this copy during joint updates on other decisions

 UPDATE       From a common natural Act 2 start, choose an early combat
              menu and the first eligible reward menu when available
                    │
              [Option 1]  [Option 2]  ...  [Option n]
                    │          │                 │
              1 replay check + 3 new continuations per legal option
              The same parent policy acts after each intervention
                    │
              Delayed labels from JoyRM and battle / run outcomes
                    │
              Return-weighted target probabilities q for this menu
                    │
              KL(q ‖ π) on the private block, norm and action head
              Build and Combat use separate optimizers
              Freeze the shared encoder, navigation and graph
~~~

## Learning signal

[JoyRM](spirejoy/joyrm/settled30.py) measures peak effective output $B$, connected resource use $L$, productive extra draws $F$ and reuse $E$. $J$ is the mean of the battle scores, including lost battles. $W$ is one for a complete victory. $K$ sums the four highest scores from cleared fights per act, divided by twelve.

$$
J_b=0.35B_b+0.30L_b+0.20F_b+0.15E_b
$$

The two-stage run uses $J/2$ for 64 batches and $(W+J)/2$ through batch 152. Later joint PPO uses $(W+0.9K+0.1J)/2$. Graph compliance, particular cards, deck size, skipping and remaining health carry no explicit bonus. A [matched initialization check](spirejoy/results/graph115-start.json) found no full victories in the first 64 batches. Introducing the win term earlier therefore produced identical updates on those samples.

The parent has 200 self-play batches. On natural Act 2 entries, each eligible menu is replayed once to check continuity and rolled forward on three fresh streams per legal action. The target uses equally weighted terminal return and cleared-fight quality over the next three encounters. With $t$ the standardized, menu-centered action value clipped to $[-2,2]$, use

$$
q_a=0.2p_a+0.8\frac{p_a\exp(t_a)}{\sum_c p_c\exp(t_c)},\qquad
L=\mathbb{E}_{s}D_{\rm KL}(q_s\parallel\pi_\theta(\cdot\mid s)).
$$

Each active tower gets 144 Adam updates on 16 menus per hero per step. Joint updates cover both private blocks and heads. Shared and navigation weights remain fixed. The two private parameter sets match their single-tower controls exactly.

## Paired A10 results

Each arm uses the same 1,000 openings per hero. The binary reward control and two-stage practice control use 128 batches. Bridge starts with victory alone and then switches to mixed returns. The incremental treatment is measured against parent. Off and boost change the inference graph multiplier from 1 to 0 and 4. Raw disables combat search. Exit size includes defeats. A rule-qualified win needs both a full victory and a score of at least 0.70. No human enjoyment score is available.

| Arm | Hero | Act 1 | Act 2 | Wins | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Exit size | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | Ironclad | 79 | 3 | 0 | 0.0% | 0.0% | — | 0.1925 | 16.9 | 0 |
| binary | Silent | 44 | 0 | 0 | 0.0% | 0.0% | — | 0.2165 | 18.3 | 0 |
| practice | Ironclad | 185 | 6 | 0 | 0.0% | 0.0% | — | 0.2350 | 19.2 | 0 |
| practice | Silent | 62 | 0 | 0 | 0.0% | 0.0% | — | 0.2778 | 19.9 | 0 |
| bridge | Ironclad | 124 | 4 | 0 | 0.0% | 0.0% | — | 0.2022 | 17.7 | 0 |
| bridge | Silent | 42 | 1 | 0 | 0.0% | 0.0% | — | 0.2292 | 18.4 | 0 |
| parent | Ironclad | 264 | 17 | 0 | 0.0% | 0.0% | — | 0.2405 | 20.6 | 0 |
| parent | Silent | 156 | 4 | 0 | 0.0% | 0.0% | — | 0.2761 | 20.7 | 0 |
| build_only | Ironclad | 250 | 9 | 0 | 0.0% | 0.0% | — | 0.2382 | 20.1 | 0 |
| build_only | Silent | 144 | 4 | 0 | 0.0% | 0.0% | — | 0.2724 | 20.4 | 0 |
| combat_only | Ironclad | 270 | 17 | 0 | 0.0% | 0.0% | — | 0.2396 | 20.4 | 0 |
| combat_only | Silent | 153 | 1 | 0 | 0.0% | 0.0% | — | 0.2762 | 20.6 | 0 |
| joint | Ironclad | 239 | 12 | 0 | 0.0% | 0.0% | — | 0.2378 | 20.0 | 0 |
| joint | Silent | 144 | 2 | 0 | 0.0% | 0.0% | — | 0.2717 | 20.3 | 0 |
| off | Ironclad | 221 | 8 | 0 | 0.0% | 0.0% | — | 0.2366 | 20.0 | 0 |
| off | Silent | 136 | 1 | 0 | 0.0% | 0.0% | — | 0.2695 | 20.4 | 0 |
| boost | Ironclad | 249 | 11 | 0 | 0.0% | 0.0% | — | 0.2365 | 20.0 | 0 |
| boost | Silent | 147 | 1 | 0 | 0.0% | 0.0% | — | 0.2713 | 20.4 | 0 |
| raw | Ironclad | 74 | 0 | 0 | 0.0% | 0.0% | — | 0.1985 | 17.7 | 0 |
| raw | Silent | 20 | 0 | 0 | 0.0% | 0.0% | — | 0.2358 | 18.6 | 0 |

## What the policy learned

Both towers fit the training menus more closely. On unseen menus, the paired 95% bootstrap intervals included zero for both towers and both heroes. Removing the graph changed 35 of 79 Ironclad and 45 of 80 Silent top picks. Raising its weight to four changed just two picks per hero relative to the standard setting. The graph materially affects inference. This test does not show that its conditional ranking transferred into the unaided network.

On 36 natural Master Planner offers, the joint actor picked it once in 21 menus with no listed discard support, five times in 11 with one, and four times in four with at least two. All ten runs drew it. Only three used it. The disaggregated [diagnostics](spirejoy/results/graph119-fit.json) and [timing probes](spirejoy/results/graph119-activation.json) are evaluation only.

## Held Act 2 starts

These starts condition on reaching Act 2. The actor controls every subsequent decision. Pairing uses three new random streams per entry, grouped by opening for 95% bootstrap intervals. Any capped continuation excludes its full matched entry. These trials are separate from the main results.

| Hero | Actor | Entries | Trials | First clear | Three or win | Act 2 | Wins | Δ Act 2 pp | Δ H ×100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 80 | 240 | 237 | 182 | 12 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Ironclad | build_only | 80 | 240 | 237 | 183 | 11 | 0 | -0.42 [-4.17, +2.92] | +0.19 [-0.46, +0.86] |
| Ironclad | combat_only | 80 | 240 | 237 | 187 | 14 | 0 | +0.83 [-0.83, +2.50] | +0.25 [-0.40, +0.96] |
| Ironclad | joint | 80 | 240 | 237 | 186 | 8 | 0 | -1.67 [-5.42, +1.25] | +0.32 [-0.58, +1.20] |
| Silent | parent | 80 | 240 | 240 | 183 | 4 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Silent | build_only | 80 | 240 | 240 | 177 | 4 | 0 | +0.00 [-1.25, +1.25] | -0.65 [-1.45, +0.11] |
| Silent | combat_only | 80 | 240 | 240 | 184 | 2 | 0 | -0.83 [-2.50, +0.83] | +0.10 [-0.45, +0.67] |
| Silent | joint | 80 | 240 | 240 | 179 | 2 | 0 | -0.83 [-2.08, +0.00] | -0.38 [-1.34, +0.55] |

Across the held starts, the parent won 237 of 240 Ironclad and 240 of 240 Silent opening fights. A [separate paired execution test](spirejoy/results/graph119-depth.json) on later normal fights, elites and bosses found three losses converted to wins and seven wins converted to losses in 612 paired replays.

## Draft distribution

Pick counts use observed offers as denominators. The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent runs. Difficulty, versions, offered choices and survival differ. These frequencies are diagnostics only.

| Card | Community | binary | practice | parent | joint | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 30.5% (61/200) | 55.2% (128/232) | 46.8% (108/231) | 42.4% (95/224) | 24.6% (60/244) | 46.5% (101/217) |
| Juggling | 11.1% | 26.8% (48/179) | 13.0% (30/230) | 18.5% (46/248) | 19.8% (49/247) | 17.4% (43/247) | 24.0% (59/246) |
| Stoke | 49.7% | 3.2% (1/31) | 21.3% (10/47) | 25.4% (18/71) | 18.5% (12/65) | 35.8% (19/53) | 17.9% (12/67) |
| Thrash | 39.7% | 15.6% (5/32) | 41.7% (20/48) | 24.0% (12/50) | 23.2% (13/56) | 38.8% (19/49) | 22.2% (14/63) |
| Ironclad skip | — | 23.5% (1564/6661) | 7.6% (594/7799) | 5.4% (472/8760) | 8.0% (678/8475) | 8.0% (669/8384) | 8.1% (685/8502) |
| Acrobatics | 45.0% | 34.8% (62/178) | 51.4% (107/208) | 45.7% (100/219) | 41.8% (97/232) | 31.0% (72/232) | 44.6% (103/231) |
| Adrenaline | 76.0% | 20.8% (5/24) | 47.1% (8/17) | 38.1% (16/42) | 35.3% (12/34) | 35.3% (12/34) | 30.6% (11/36) |
| Corrosive Wave | 13.0% | 50.0% (10/20) | 50.0% (11/22) | 52.2% (24/46) | 52.8% (19/36) | 31.6% (12/38) | 65.0% (26/40) |
| Envenom | 28.1% | 61.1% (11/18) | 56.5% (13/23) | 38.6% (17/44) | 41.0% (16/39) | 24.3% (9/37) | 45.0% (18/40) |
| Grand Finale | 3.7% | 26.1% (6/23) | 18.5% (5/27) | 12.5% (4/32) | 14.0% (6/43) | 32.4% (12/37) | 17.1% (7/41) |
| Master Planner | 15.2% | 16.7% (3/18) | 20.0% (7/35) | 17.9% (7/39) | 27.8% (10/36) | 22.7% (10/44) | 23.7% (9/38) |
| Prepared | 37.7% | 32.6% (177/543) | 56.7% (337/594) | 50.2% (312/621) | 42.2% (277/656) | 39.0% (254/651) | 45.3% (297/656) |
| Silent skip | — | 24.0% (1417/5893) | 6.2% (402/6480) | 7.8% (560/7222) | 11.0% (787/7147) | 10.8% (765/7105) | 10.7% (770/7194) |

## What actually occurred in combat

The combat audit follows card instances and event order. Reusing a redrawn instance after exhaust or using new draws after a discard is observational evidence. The logs cannot establish that the first action caused the payoff. The live policy receives no footage or human choices.

| Actor | Fights | Burn | Hit after burn | Repeat name | Same instance | With redraw | Runs | Two consecutive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 9219 | 8644 | 8577 | 8026 | 6278 | 6144 | 1000 | 952 |
| build_only | 9014 | 8445 | 8366 | 7843 | 6217 | 6079 | 1000 | 940 |
| combat_only | 9197 | 8634 | 8577 | 8049 | 6312 | 6174 | 1000 | 948 |
| joint | 8929 | 8375 | 8302 | 7765 | 6193 | 6074 | 1000 | 939 |

| Silent | Discard turns | Draw ≥2 after | Used | Linked hit | ≥2 linked | Runs | ≥2 fights | Fights | Clears |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parent | 13131 | 1076 | 765 | 574 | 223 | 273 | 120 | 535 | 408 |
| build_only | 13047 | 1013 | 717 | 529 | 197 | 253 | 113 | 489 | 361 |
| combat_only | 13070 | 1047 | 745 | 558 | 229 | 262 | 119 | 526 | 384 |
| joint | 13026 | 1026 | 708 | 512 | 188 | 248 | 110 | 479 | 367 |

The repository contains the source and aggregate results. Rebuilding the study requires the local simulator, archived self-play trajectories and policy checkpoints described in the [replication notes](spirejoy/GRAPH119.md).
