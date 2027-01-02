# SpireJoy · Scratch 132

An offline A10 policy for Ironclad and Silent. The build and combat towers share a Transformer block. The directed knowledge graph reorders draft candidates without changing total take mass. A separate rule-based reward model scores recorded combat after each run.

**Research checkpoint.** The primary policy (aligned) cleared Act 1 on 270/1,000 Ironclad starts and 136/1,000 Silent starts. Neither hero finished a run. Disabling combat search reduced both Act 1 counts to zero. The only full victory across 26,000 paired simulations came from the initial two-stage Silent control. Its mean rule score was 0.487, below the 0.70 threshold. None of the configurations produced a proxy joy win.

On 64 matched Silent Act 2 entries, aligned cleared 0.25 fewer fights on average than mixed (paired 95% interval −0.49 to −0.03). The main risk is search dependence. Keep this checkpoint offline.

[Model and results](spirejoy/GRAPH132.md) · [Victory replay](spirejoy/GRAPH132_WINS.md) · [Study plan](spirejoy/GRAPH132_PLAN.md) · [Factorial estimates](spirejoy/results/graph132-factor.json) · [Paired outcomes](spirejoy/results/graph132.json) · [Training](spirejoy/results/graph132-training.json)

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

 TRAINING    same legal-action outcomes, independent rule-based JoyRM
                        │                            │
              Draft target KL (50%)        Branch target KL (25%)
                        │                  Replay teacher KL (25%)
                        │                            │
               Build logits + graph           Combat student logits
                                                  z + switch × b
                                      switch separately for each KL
~~~

All 47 initial tensors were randomized. The first 64 batches used J/2, then 64 used (J + W)/2. W denotes full victory. J averages effective burst (35%), realized resource chains (30%), productive extra draw (20%) and supported reuse (15%) over fights. No third-party policy weights, human actions or card-specific incentives. Remaining HP, deck size, skipping and graph agreement are excluded from reward.

## Combat objectives

The shared block and navigation remain frozen. The two private blocks, final norms and action heads train jointly. All four cells use the same paired outcomes, 30,720 extra search distributions, 276 Adam steps and identical minibatches. The build tensors match exactly after training. Search changes the distribution used to fit the student. A logged offset b comes from the parent search. At inference, search runs again at the current state.

| Actor | Fork student | Replay student | Evaluation role |
| --- | --- | --- | --- |
| binary | — | — | Victory-only baseline, different effective update count |
| practice | — | — | Initial two-stage policy |
| parent | — | — | Common self-trained starting point |
| fixed | — | — | Updated build with unchanged parent combat |
| mixed | z | z | Matched control |
| branch | z + b | z | Fork adjustment only |
| replay | z | z + b | Replay adjustment only |
| aligned | z + b | z + b | Primary treatment |

## Independent evaluation

Each row represents 1,000 new starts per hero, paired across configurations. Boss columns count arrivals. Act columns count clears. A proxy joy win requires full victory and mean J ≥ 0.70. A dash denotes an undefined share. No human ratings were collected.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 314 | 87 | 11 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1891 |
| Ironclad | practice | 471 | 180 | 38 | 4 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2345 |
| Ironclad | parent | 600 | 259 | 57 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2560 |
| Ironclad | fixed | 610 | 286 | 59 | 16 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2601 |
| Ironclad | mixed | 577 | 243 | 55 | 4 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2496 |
| Ironclad | branch | 582 | 241 | 40 | 6 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2508 |
| Ironclad | replay | 595 | 249 | 50 | 10 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2526 |
| Ironclad | aligned | 589 | 270 | 52 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2528 |
| Silent | binary | 245 | 49 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2154 |
| Silent | practice | 289 | 66 | 9 | 1 | 1 | 1/1,000 | 0.1% | 0.0% | 0.0% | 0.2773 |
| Silent | parent | 455 | 137 | 18 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2970 |
| Silent | fixed | 465 | 132 | 14 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2976 |
| Silent | mixed | 467 | 142 | 14 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2894 |
| Silent | branch | 461 | 134 | 18 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2910 |
| Silent | replay | 461 | 129 | 9 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2907 |
| Silent | aligned | 463 | 136 | 11 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2957 |

### Without combat search

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent_net | 334 | 71 | 7 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2160 |
| Ironclad | mixed_net | 240 | 33 | 4 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1982 |
| Ironclad | branch_net | 228 | 30 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1983 |
| Ironclad | replay_net | 267 | 40 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2021 |
| Ironclad | aligned_net | 5 | 0 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1259 |
| Silent | parent_net | 226 | 31 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2496 |
| Silent | mixed_net | 129 | 9 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2310 |
| Silent | branch_net | 154 | 15 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2399 |
| Silent | replay_net | 161 | 11 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2370 |
| Silent | aligned_net | 7 | 0 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1599 |

### Matched Act 2 starts

All reached Act 2 entries from 512 independent parent openings per hero, two streams per entry. These results are separate from full-run wins.

| Hero | Actor | Entries | First-win | ≥3-wins | Mean-clears | Boss | Pass | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent | 111 | 100.0% | 86.0% | 4.662 | 26.1% | 7.7% | 0.4156 |
| Ironclad | fixed | 111 | 100.0% | 85.6% | 4.532 | 25.7% | 8.1% | 0.4091 |
| Ironclad | mixed | 111 | 100.0% | 86.0% | 4.486 | 23.0% | 6.8% | 0.4043 |
| Ironclad | branch | 111 | 100.0% | 86.5% | 4.459 | 19.8% | 7.2% | 0.4100 |
| Ironclad | replay | 111 | 100.0% | 86.0% | 4.563 | 23.0% | 7.2% | 0.4081 |
| Ironclad | aligned | 111 | 100.0% | 85.1% | 4.450 | 22.5% | 6.3% | 0.4041 |
| Ironclad | mixed_net | 111 | 100.0% | 41.9% | 2.797 | 5.0% | 0.5% | 0.3438 |
| Ironclad | aligned_net | 111 | 40.5% | 0.5% | 0.477 | 0.0% | 0.0% | 0.1112 |
| Silent | parent | 64 | 99.2% | 77.3% | 3.695 | 7.0% | 1.6% | 0.4875 |
| Silent | fixed | 64 | 99.2% | 76.6% | 3.695 | 9.4% | 2.3% | 0.4841 |
| Silent | mixed | 64 | 100.0% | 76.6% | 3.812 | 10.2% | 0.0% | 0.4883 |
| Silent | branch | 64 | 100.0% | 72.7% | 3.797 | 14.8% | 2.3% | 0.4846 |
| Silent | replay | 64 | 100.0% | 72.7% | 3.695 | 7.8% | 0.0% | 0.4869 |
| Silent | aligned | 64 | 100.0% | 73.4% | 3.562 | 6.2% | 0.8% | 0.4815 |
| Silent | mixed_net | 64 | 95.3% | 35.9% | 2.266 | 0.8% | 0.0% | 0.4191 |
| Silent | aligned_net | 64 | 44.5% | 0.0% | 0.523 | 0.0% | 0.0% | 0.2008 |

## Draft distribution

Rates count accepted rewards over offers of each card. The [community comparison](spirejoy/V8_FORK_RESULTS.md) is descriptive. Survivorship and competing offers may differ.

| Reward menu | Community | binary | practice | parent | fixed | mixed | branch | replay | aligned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 36.2% (75/207) | 58.6% (140/239) | 54.6% (142/260) | 42.9% (111/259) | 38.0% (101/266) | 39.5% (109/276) | 38.6% (102/264) | 40.1% (105/262) |
| Ironclad · Juggling | 11.1% (1571/14151) | 27.8% (49/176) | 16.8% (39/232) | 18.7% (47/251) | 15.7% (40/254) | 12.4% (31/250) | 14.6% (36/246) | 14.0% (34/242) | 15.1% (37/245) |
| Ironclad · Stoke | 49.7% (2782/5602) | 15.8% (3/19) | 17.4% (8/46) | 22.0% (13/59) | 17.7% (11/62) | 18.9% (10/53) | 28.0% (14/50) | 17.9% (10/56) | 28.6% (20/70) |
| Ironclad · Thrash | 39.7% (2213/5572) | 23.8% (5/21) | 25.0% (11/44) | 15.5% (9/58) | 18.0% (11/61) | 13.8% (8/58) | 26.1% (12/46) | 22.0% (13/59) | 19.6% (11/56) |
| Ironclad · Skip | — | 23.9% (1572/6583) | 8.1% (639/7913) | 7.3% (638/8716) | 12.0% (1060/8856) | 12.1% (1027/8465) | 11.8% (992/8418) | 11.8% (1020/8632) | 11.3% (970/8609) |
| Silent · Acrobatics | 45.0% (4977/11060) | 39.2% (74/189) | 59.1% (117/198) | 45.1% (106/235) | 36.8% (81/220) | 36.1% (87/241) | 35.6% (79/222) | 37.7% (89/236) | 37.9% (86/227) |
| Silent · Adrenaline | 76.0% (3707/4877) | 17.6% (3/17) | 33.3% (5/15) | 51.2% (21/41) | 46.2% (18/39) | 54.3% (25/46) | 59.1% (26/44) | 58.7% (27/46) | 46.2% (18/39) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 23.5% (4/17) | 65.4% (17/26) | 50.0% (17/34) | 45.7% (16/35) | 38.2% (13/34) | 45.5% (15/33) | 41.7% (15/36) | 41.3% (19/46) |
| Silent · Envenom | 28.1% (1372/4886) | 48.1% (13/27) | 44.0% (11/25) | 38.3% (18/47) | 36.5% (19/52) | 32.6% (15/46) | 40.5% (17/42) | 48.7% (19/39) | 32.5% (13/40) |
| Silent · Grand Finale | 3.7% (183/4907) | 40.0% (6/15) | 16.7% (5/30) | 11.4% (4/35) | 28.6% (10/35) | 19.0% (8/42) | 20.5% (9/44) | 26.3% (10/38) | 30.8% (12/39) |
| Silent · Master Planner | 15.2% (736/4847) | 27.6% (8/29) | 33.3% (9/27) | 21.1% (8/38) | 27.8% (10/36) | 15.6% (7/45) | 24.0% (12/50) | 17.4% (8/46) | 19.5% (8/41) |
| Silent · Prepared | 37.7% (12205/32390) | 30.4% (151/497) | 61.1% (342/560) | 54.8% (349/637) | 47.7% (301/631) | 49.1% (302/615) | 48.6% (307/632) | 48.1% (303/630) | 48.2% (288/597) |
| Silent · Skip | — | 23.8% (1431/6011) | 6.2% (400/6445) | 9.5% (696/7293) | 12.3% (897/7281) | 12.8% (929/7272) | 12.3% (889/7238) | 12.9% (930/7222) | 11.9% (872/7318) |

## Verification

[Actor and sampling audit](spirejoy/results/graph132-audit.json) · [Action ablations](spirejoy/results/graph132-diagnostics.json) · [Entry replays](spirejoy/results/graph132-entry.json) · [Search strength](spirejoy/results/graph132-gain.json). Reproduction requires the local self-play banks and simulator exports. No changes were made to the live advisor.
