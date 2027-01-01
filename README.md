# SpireJoy · Scratch 130

An offline A10 research policy for Ironclad and Silent. A shared Transformer processes the current state. Separate build and combat blocks rank legal actions. A directed card graph adjusts draft rankings. An independent, deterministic reward model scores combat events after the run ends.

**The policy is not ready for deployment.** Eleven configurations produced zero victories on 22,000 runs, using 1,000 paired starts per hero. The fraction of wins rated high by the rules is undefined. The rate per start is zero. No human ratings were collected.

[Study and loss definitions](spirejoy/GRAPH130.md) · [Training](spirejoy/results/graph130-training.json) · [Full runs](spirejoy/results/graph130.json) · [Choices](spirejoy/results/graph130-choices.json) · [Interventions](spirejoy/results/graph130-follow.json) · [Replay checks](spirejoy/results/graph130-audit.json)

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

 TRAINING   Frozen parent • all actions at each selected menu • 6 streams
                    │                                  │
              Draft targets                      Combat targets
                    │                           ╱              ╲
                  Build               Fused student       Raw student
             KL with graph            KL after search     KL before search
                                                               │
                                                 Optional additional KL
                                        Parent search → raw network · 30,720 menus
~~~

## Learning

The initial 47 tensors were randomly initialized. The policy descends from a [two-stage self-play checkpoint](spirejoy/results/graph124-lineage.json). It received J/2 for 64 batches and (J + W)/2 for 64 batches. W is full victory. J averages battle scores from effective burst (35%), resource chains (30%), useful additional draws (20%) and supported reuse (15%). The binary reference received W. The two references differ in effective optimizer and search distillation budgets.

The matched update starts at the same self-trained parent for both heroes. Each of 1,091 draft and 472 combat menus covers every legal action with six paired continuations. Progress considers the first fight, the next three and later act or run completion. The joint rule weights that progress by observed combat quality. Build and combat minimize equal-weight KL losses for 276 optimizer steps. Only private blocks, final norms and action heads update.

| Policy | Objective and search treatment |
| --- | --- |
| binary | Full victory reference |
| practice | Two-stage reference |
| parent | Shared starting checkpoint after additional self-play |
| fused | Fit draft and combat targets with search included in combat logits |
| direct | Fit the same targets before adding the combat search term |
| dense | Direct fit and 30,720 extra parent search distributions, splitting combat loss equally |
| progress | Same as dense with progress alone in the branch return |

Training uses no author policy checkpoint or human action targets. Card identities, graph compliance, deck size, skipping and remaining HP receive no direct bonuses. The graph conserves skip probability. The search teacher can use immediate battle outcomes. Auxiliary search targets are independent of any human preferences.

## Paired outcomes

Boss columns count arrivals. Act columns count clears. Every row covers 1,000 starts. A proxy joy win requires a full win and mean J of at least 0.70.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 315 | 87 | 9 | 2 | 1 | 0/1,000 | 0% | — | 0% | 0.1898 |
| Ironclad | practice | 460 | 190 | 37 | 11 | 4 | 0/1,000 | 0% | — | 0% | 0.2309 |
| Ironclad | parent | 584 | 248 | 43 | 7 | 2 | 0/1,000 | 0% | — | 0% | 0.2500 |
| Ironclad | fused | 581 | 234 | 53 | 4 | 3 | 0/1,000 | 0% | — | 0% | 0.2519 |
| Ironclad | direct | 594 | 250 | 48 | 10 | 1 | 0/1,000 | 0% | — | 0% | 0.2522 |
| Ironclad | dense | 595 | 243 | 45 | 8 | 2 | 0/1,000 | 0% | — | 0% | 0.2514 |
| Ironclad | progress | 601 | 239 | 48 | 11 | 3 | 0/1,000 | 0% | — | 0% | 0.2457 |
| Silent | binary | 214 | 48 | 1 | 1 | 0 | 0/1,000 | 0% | — | 0% | 0.2156 |
| Silent | practice | 298 | 69 | 5 | 1 | 0 | 0/1,000 | 0% | — | 0% | 0.2781 |
| Silent | parent | 468 | 139 | 15 | 2 | 0 | 0/1,000 | 0% | — | 0% | 0.2919 |
| Silent | fused | 464 | 168 | 22 | 3 | 0 | 0/1,000 | 0% | — | 0% | 0.2913 |
| Silent | direct | 458 | 137 | 14 | 3 | 0 | 0/1,000 | 0% | — | 0% | 0.2892 |
| Silent | dense | 446 | 142 | 15 | 1 | 1 | 0/1,000 | 0% | — | 0% | 0.2903 |
| Silent | progress | 451 | 135 | 14 | 2 | 2 | 0/1,000 | 0% | — | 0% | 0.2810 |

The dense policy scored higher than progress by 0.00573 for Ironclad and 0.00931 for Silent. Both paired 95% intervals exclude zero. Neither improvement holds against the parent. Results cover a single training randomization and have no multiplicity correction.

### Combat search removed

The same weights run from floor one with only the combat search term disabled. Draft ranking, graph, navigation and temperatures stay fixed. Removing search from fused eliminated every first boss arrival. Direct fitting recovered some skill but fell short of the parent.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | parent_net | 307 | 63 | 4 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.2040 |
| Ironclad | fused_net | 0 | 0 | 0 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.0968 |
| Ironclad | direct_net | 278 | 47 | 1 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.2002 |
| Ironclad | dense_net | 252 | 44 | 0 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.1972 |
| Silent | parent_net | 176 | 18 | 0 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.2496 |
| Silent | fused_net | 0 | 0 | 0 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.0698 |
| Silent | direct_net | 138 | 12 | 0 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.2360 |
| Silent | dense_net | 158 | 14 | 0 | 0 | 0 | 0/1,000 | 0% | — | 0% | 0.2414 |

## Draft distribution

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers standard solo A10 on v0.111.0. Counts are picks over offers. Survival changes which offers each policy sees. Community choices only enter the evaluation.

| Reward menu | Community | binary | practice | parent | fused | direct | dense | progress |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 37.2% (61/164) | 54.7% (117/214) | 56.2% (123/219) | 48.8% (117/240) | 46.5% (106/228) | 47.1% (106/225) | 45.2% (104/230) |
| Ironclad · Juggling | 11.1% (1571/14151) | 26.0% (46/177) | 20.4% (44/216) | 20.3% (43/212) | 17.2% (38/221) | 19.6% (40/204) | 20.9% (43/206) | 22.2% (46/207) |
| Ironclad · Stoke | 49.7% (2782/5602) | 21.2% (7/33) | 22.2% (10/45) | 32.4% (22/68) | 18.5% (10/54) | 14.8% (9/61) | 19.3% (11/57) | 22.4% (13/58) |
| Ironclad · Thrash | 39.7% (2213/5572) | 11.1% (4/36) | 28.9% (13/45) | 30.6% (19/62) | 21.4% (12/56) | 32.1% (18/56) | 29.5% (18/61) | 25.0% (15/60) |
| Ironclad · Skip | — | 24.7% (1629/6592) | 7.9% (617/7844) | 7.5% (633/8468) | 11.2% (951/8481) | 11.8% (1013/8564) | 11.3% (968/8556) | 9.9% (849/8572) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.4% (56/158) | 46.5% (72/155) | 38.9% (74/190) | 34.2% (69/202) | 33.2% (61/184) | 36.8% (68/185) | 31.7% (59/186) |
| Silent · Adrenaline | 76.0% (3707/4877) | 25.0% (7/28) | 36.0% (9/25) | 61.8% (21/34) | 57.1% (24/42) | 65.8% (25/38) | 63.2% (24/38) | 38.9% (14/36) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 33.3% (7/21) | 51.6% (16/31) | 34.7% (17/49) | 40.0% (16/40) | 22.9% (8/35) | 27.5% (11/40) | 31.8% (14/44) |
| Silent · Envenom | 28.1% (1372/4886) | 42.3% (11/26) | 43.8% (7/16) | 65.0% (26/40) | 33.3% (13/39) | 25.6% (11/43) | 35.0% (14/40) | 42.1% (16/38) |
| Silent · Grand Finale | 3.7% (183/4907) | 16.7% (2/12) | 27.6% (8/29) | 31.4% (11/35) | 18.2% (6/33) | 20.0% (8/40) | 20.9% (9/43) | 14.3% (5/35) |
| Silent · Master Planner | 15.2% (736/4847) | 35.3% (6/17) | 25.9% (7/27) | 27.0% (10/37) | 25.0% (9/36) | 16.7% (5/30) | 17.1% (6/35) | 27.9% (12/43) |
| Silent · Prepared | 37.7% (12205/32390) | 37.1% (202/545) | 59.4% (366/616) | 53.0% (360/679) | 47.2% (321/680) | 46.8% (321/686) | 46.9% (327/697) | 42.3% (287/678) |
| Silent · Skip | — | 23.9% (1420/5945) | 6.8% (435/6373) | 10.1% (743/7373) | 11.8% (878/7457) | 12.1% (885/7340) | 12.0% (883/7372) | 11.8% (871/7352) |

## Verification

The [study](spirejoy/GRAPH130.md) documents the local prerequisites and commands. All four trained policies reproduced the saved tensors and epoch losses. Tests on additional starts checked sampled action probabilities with and without combat search. The repository contains code and aggregate results. Weights and simulation traces remain local.
