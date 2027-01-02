# SpireJoy · Scratch 131

A two-tower A10 research policy for Ironclad and Silent. It learns on matched legal-action continuations from opening and mid-run states. The directed graph ranks draft options. A separate deterministic reward model scores observed combat effects at the end of a run.

**Research checkpoint.** No full victories in 22,000 rollouts across 11 configurations. The primary model cleared Act 1 on 243/1,000 Ironclad and 140/1,000 Silent starts. Only 12 and 1 reached Act 3. No configuration reached the proxy joy-win target. The model has not been deployed.

An exploratory [tower swap](spirejoy/results/graph131-swap.json) at the same 105 Ironclad and 48 Silent Act 2 entries found a decrease of 0.20 and 0.32 fights cleared on average when switching to the updated combat tower, averaging over both build towers. On 152 held-out draft menus, removing the graph changed 83 top choices. This measures decision sensitivity. It does not establish a better outcome or internalization of the graph.

[Study](spirejoy/GRAPH131.md) · [Training](spirejoy/results/graph131-training.json) · [Paired runs](spirejoy/results/graph131.json) · [Act 2 restarts](spirejoy/results/graph131-entry.json) · [Draft](spirejoy/results/graph131-choices.json) · [Fixed states](spirejoy/results/graph131-diagnostics.json)

## Policy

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
                   Shared Transformer block 1 (frozen)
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
                  Frozen during the current update

 TRAINING     all actions at sampled decisions, paired continuations
                   │                                      │
         Draft target from rollouts           Combat target from rollouts
                   │                                      │
           KL with graph bias                    KL before search  ──────┐
                   │                                      │              │
           Build block + head                    Combat block + head     │
                                                                         │
                            Frozen parent search on 30,720 states ── KL ─┘
~~~

The 47 starting tensors were randomly initialized. The training lineage used terminal J/2 for 64 batches and (J + W)/2 for 64 batches before additional self-play. W denotes full victory. J averages capped effective burst (35%), realized resource chains (30%), productive extra draw (20%) and supported reuse (15%). Neither the author’s weights nor human action labels are used. There is no reward for particular cards, graph agreement, skipping, small decks or remaining HP.

## Learning

The shared block and route policy stay frozen. The two private blocks, final norms and action heads train jointly. Each of 276 Adam updates uses 16 draft and 8 combat decisions. Half come from the common training bank. The other half sample four continuations per option. Combat training also distills search on 30,720 additional decisions. Loss weights are 50% draft KL, 25% combat KL and 25% search distillation KL. The combat student sees no search term during optimization.

| Actor | Role |
| --- | --- |
| binary | Randomly founded victory-only reference with a different effective optimization budget |
| practice | Two-stage self-play reference |
| parent | Common pre-update policy |
| dense | Six-stream fork and search-distillation reference |
| early | Common bank only, with four streams for the second half |
| solo | Act 2 samples in the second half, parent continuations |
| mixed | Primary policy, Act 2 samples with two self-trained continuation policies |
| progress | Same states and mixed continuations, omitting combat quality from branch returns |

## Independent A10 outcomes

Each row uses the same 1,000 new openings for that hero. Boss columns are arrivals. Act columns are clears. A proxy joy win requires a full win and J ≥ 0.70. The share among wins is undefined with zero wins. These are simulator measures. No human preference evaluation was conducted.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 316 | 85 | 8 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1891 |
| Ironclad | practice | 457 | 167 | 26 | 6 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2303 |
| Ironclad | parent | 582 | 249 | 54 | 14 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2530 |
| Ironclad | dense | 614 | 258 | 54 | 11 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2525 |
| Ironclad | early | 602 | 232 | 45 | 10 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2515 |
| Ironclad | solo | 617 | 237 | 50 | 14 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2495 |
| Ironclad | mixed | 608 | 243 | 49 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2489 |
| Ironclad | progress | 596 | 220 | 45 | 10 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2419 |
| Silent | binary | 196 | 34 | 4 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2140 |
| Silent | practice | 314 | 75 | 10 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2793 |
| Silent | parent | 464 | 132 | 13 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2883 |
| Silent | dense | 449 | 132 | 16 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2842 |
| Silent | early | 449 | 129 | 9 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2866 |
| Silent | solo | 440 | 139 | 14 | 2 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2876 |
| Silent | mixed | 446 | 140 | 18 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2887 |
| Silent | progress | 456 | 139 | 19 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2803 |

### Combat search disabled

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent_net | 297 | 72 | 8 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2090 |
| Ironclad | dense_net | 244 | 44 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1959 |
| Ironclad | mixed_net | 224 | 32 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1897 |
| Silent | parent_net | 205 | 33 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2473 |
| Silent | dense_net | 147 | 13 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2376 |
| Silent | mixed_net | 129 | 9 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2277 |

### Same Act 2 entry, two paired continuations

Replays start at the first battle of Act 2 from matched, held-out parent histories. Averages give each opening equal weight. They never contribute to the full-run win rate.

| Hero | Actor | Entries | First-win | ≥3-wins | Mean-clears | Boss | Pass | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 105 | 99.5% | 84.3% | 4.424 | 21.4% | 6.2% | 0.4354 |
| Ironclad | dense | 105 | 99.5% | 83.8% | 4.319 | 16.7% | 4.8% | 0.4422 |
| Ironclad | early | 105 | 99.5% | 83.8% | 4.276 | 16.2% | 3.8% | 0.4416 |
| Ironclad | solo | 105 | 99.5% | 83.3% | 4.257 | 19.5% | 2.4% | 0.4364 |
| Ironclad | mixed | 105 | 99.5% | 82.4% | 4.229 | 18.1% | 3.3% | 0.4385 |
| Ironclad | progress | 105 | 99.5% | 83.3% | 4.319 | 19.5% | 5.7% | 0.4379 |
| Ironclad | mixed_net | 105 | 99.0% | 47.1% | 2.619 | 2.9% | 0.0% | 0.3691 |
| Silent | parent | 48 | 100.0% | 71.9% | 3.698 | 10.4% | 3.1% | 0.4973 |
| Silent | dense | 48 | 100.0% | 70.8% | 3.510 | 8.3% | 2.1% | 0.4809 |
| Silent | early | 48 | 100.0% | 70.8% | 3.490 | 10.4% | 3.1% | 0.4779 |
| Silent | solo | 48 | 100.0% | 68.8% | 3.344 | 7.3% | 0.0% | 0.4718 |
| Silent | mixed | 48 | 100.0% | 66.7% | 3.333 | 9.4% | 1.0% | 0.4770 |
| Silent | progress | 48 | 100.0% | 64.6% | 3.375 | 9.4% | 2.1% | 0.4770 |
| Silent | mixed_net | 48 | 96.9% | 24.0% | 2.177 | 1.0% | 0.0% | 0.4373 |

## Draft distribution

Offers are counted only where a card appeared. The [community reference](spirejoy/V8_FORK_RESULTS.md) is observational, with different survival and offer selection. Skip uses all card rewards.

| Reward menu | Community | binary | practice | parent | dense | early | solo | mixed | progress |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 39.0% (82/210) | 54.4% (129/237) | 54.1% (138/255) | 46.2% (114/247) | 47.7% (124/260) | 46.6% (116/249) | 45.7% (116/254) | 44.8% (108/241) |
| Ironclad · Juggling | 11.1% (1571/14151) | 26.4% (51/193) | 23.0% (54/235) | 17.9% (47/263) | 19.4% (55/283) | 17.9% (45/251) | 20.5% (54/264) | 16.4% (42/256) | 18.1% (45/248) |
| Ironclad · Stoke | 49.7% (2782/5602) | 26.5% (9/34) | 27.1% (16/59) | 26.8% (15/56) | 14.1% (10/71) | 20.6% (13/63) | 9.4% (6/64) | 17.4% (12/69) | 14.8% (9/61) |
| Ironclad · Thrash | 39.7% (2213/5572) | 13.3% (4/30) | 24.6% (14/57) | 29.5% (18/61) | 26.4% (14/53) | 25.0% (13/52) | 26.4% (14/53) | 30.4% (14/46) | 27.7% (13/47) |
| Ironclad · Skip | — | 23.6% (1538/6516) | 8.5% (664/7793) | 7.1% (614/8645) | 10.6% (933/8790) | 9.9% (848/8559) | 10.9% (949/8677) | 11.6% (1003/8656) | 10.4% (878/8460) |
| Silent · Acrobatics | 45.0% (4977/11060) | 47.9% (81/169) | 52.5% (96/183) | 40.9% (90/220) | 37.3% (82/220) | 35.6% (77/216) | 35.1% (78/222) | 37.2% (84/226) | 34.7% (74/213) |
| Silent · Adrenaline | 76.0% (3707/4877) | 37.5% (6/16) | 45.8% (11/24) | 61.8% (21/34) | 47.1% (16/34) | 54.1% (20/37) | 43.3% (13/30) | 33.3% (10/30) | 35.5% (11/31) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 34.8% (8/23) | 40.0% (10/25) | 51.5% (17/33) | 35.7% (10/28) | 34.3% (12/35) | 36.4% (12/33) | 55.0% (22/40) | 47.4% (18/38) |
| Silent · Envenom | 28.1% (1372/4886) | 20.0% (4/20) | 40.0% (8/20) | 55.6% (25/45) | 45.7% (16/35) | 51.3% (20/39) | 39.5% (17/43) | 41.5% (17/41) | 38.3% (18/47) |
| Silent · Grand Finale | 3.7% (183/4907) | 19.0% (4/21) | 33.3% (10/30) | 31.0% (13/42) | 20.5% (9/44) | 28.6% (12/42) | 25.0% (12/48) | 23.9% (11/46) | 18.9% (10/53) |
| Silent · Master Planner | 15.2% (736/4847) | 33.3% (8/24) | 31.0% (9/29) | 21.6% (8/37) | 17.9% (7/39) | 23.3% (10/43) | 18.6% (8/43) | 19.0% (8/42) | 17.1% (7/41) |
| Silent · Prepared | 37.7% (12205/32390) | 35.5% (193/544) | 60.7% (352/580) | 49.6% (333/671) | 46.2% (315/682) | 47.8% (314/657) | 46.1% (311/675) | 46.9% (320/682) | 43.9% (299/681) |
| Silent · Skip | — | 23.4% (1360/5805) | 6.6% (426/6458) | 9.6% (695/7231) | 11.7% (839/7167) | 11.3% (809/7150) | 13.0% (939/7198) | 12.7% (918/7248) | 12.8% (922/7226) |

## Verification

See the [protocol](spirejoy/GRAPH131_PLAN.md), [actor audit](spirejoy/results/graph131-audit.json) and [event evidence](spirejoy/results/graph131-events.json). Reproduction needs local self-play banks, the simulator and exported weights. No live game changes.
