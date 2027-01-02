# SpireJoy · Scratch 133

An offline research policy for Ironclad and Silent at A10. A shared Transformer feeds separate build and combat towers. A directed knowledge graph biases the ranking of offered cards. A separate rule-based model scores realized combat after the run ends.

**Evaluation status.** The primary configuration, guard, cleared Act 1 on 244 of 1,000 Ironclad starts and 145 of 1,000 Silent starts. It cleared Act 2 on 14 and 3 starts. None of the 15 configurations finished a run. The current model is unsuitable for deployment. The live advisor is unchanged.

[Full report in Chinese](spirejoy/GRAPH133.md) · [Study plan](spirejoy/GRAPH133_PLAN.md) · [Matched results](spirejoy/results/graph133.json) · [Training code](spirejoy/g133_train.py) · [Training log](spirejoy/results/graph133-training.json)

## Policy architecture

~~~text
One bracket = one token. Build and Combat are separate decision snapshots.

 BUILD   [Run] [Boss] [Deck pool] [Relic pool] [Deck card × count] [Relic]
         [Deck card+] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT  [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
         [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE  [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 A choice token carries its own card state, including the Sly flag.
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

 TRAINING     End-of-run rule model → paired outcomes for every legal action
                       │                              │
                 Draft target                Combat target, bounded
                       │                              │
                 KL to build policy (50%)    KL to searched policy (25%)
                                             KL from frozen raw policy
                                             to raw combat policy  (25%)
~~~

The initial policy used 47 randomly initialized tensors. Both heroes share weights. The current update starts from a [self-trained checkpoint](spirejoy/results/graph124-lineage.json), freezes the shared block, navigation and graph, and jointly trains each private block and action head. No external policy checkpoint, human gameplay decisions or player ratings enter training.

The graph preserves the network's probability of skipping. Among take actions it adds a directed score based on missing support and available components before applying temperature 0.35. The combat policy adds a simulator search score to each logit before applying temperature 0.30. A separate evaluation removes combat search only.

## Rewards and training

The [rule model](spirejoy/joyrm/settled30.py) scores each battle using effective burst, linked resource use, productive draw and repeated use of supported cards. The whole-run score averages battles including losses. The initial PPO schedule uses 64 batches per stage, with full victory $W$ enabled in the second stage.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2
$$

The current update uses 276 Adam steps on paired simulations of every legal action at sampled decisions and 30,720 replay states. The [fork evaluator](spirejoy/joyrm/post127.py) combines outcomes from the next fight, the first three fights and longer progress with weights of 0.30, 0.40 and 0.30. It weights battle wins by realized quality. The [target builder](spirejoy/g129_objective.py) uses two groups of continuation samples to check whether alternatives beat the initial distribution. No bonus depends on card names, graph agreement, deck size, skipping or remaining HP.

For guard, the draft target $T_B$ trains the graph-adjusted policy. The combat target $T_C$ is bounded relative to the initial searched probabilities $p_0$ and renormalized to form $T_L$. The other combat term preserves the raw initial policy $r_0$ without search. $D$ denotes KL divergence.

$$
T_L=\mathrm{normalize}\big(\mathrm{clip}(T_C,p_0/3,3p_0)\big)
$$

$$
\mathcal L =
0.50 D(T_B\Vert\pi_\theta^{\mathrm{build}})
+0.25 D(T_L\Vert p_\theta)
+0.25 D(r_0\Vert r_\theta)
$$

The bound applies only to training targets. All legal moves remain available.

## Matched evaluation

All policies share the same 1,000 openings per hero. The full study contains 30,000 simulations. A proxy joy win requires victory and $J\ge 0.70$. The conditional rate is undefined without wins. No player ratings were collected.

The binary control uses a win-only terminal reward. Practice uses the initial two-stage training recipe. Their optimization budgets differ. Fixed retains the initial combat tower and the same draft update as guard. Branch leaves the target unbounded and distills the searched teacher on raw replay logits. The [_net controls](spirejoy/results/graph133-factor.json) turn off combat search.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 293 | 88 | 7 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1858 |
| Ironclad | practice | 439 | 159 | 26 | 6 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2293 |
| Ironclad | fixed | 580 | 242 | 54 | 12 | 7 | 0/1,000 | 0.0% | — | 0.0% | 0.2538 |
| Ironclad | branch | 581 | 255 | 35 | 8 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2522 |
| Ironclad | guard | 581 | 244 | 54 | 14 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2533 |
| Ironclad | fixed_net | 325 | 71 | 2 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2101 |
| Ironclad | branch_net | 209 | 37 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1944 |
| Ironclad | guard_net | 331 | 73 | 6 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2108 |
| Silent | binary | 225 | 35 | 2 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2107 |
| Silent | practice | 296 | 63 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2749 |
| Silent | fixed | 468 | 133 | 13 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2857 |
| Silent | branch | 449 | 128 | 21 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2873 |
| Silent | guard | 472 | 145 | 15 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2887 |
| Silent | fixed_net | 229 | 37 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2509 |
| Silent | branch_net | 149 | 13 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2375 |
| Silent | guard_net | 226 | 37 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2533 |

With combat search disabled, guard gained 3.6 percentage points on Ironclad and 2.4 on Silent in Act 1 over branch, close to fixed. With search enabled, Act 2 differences from fixed remain uncertain. Across 112 matched Ironclad and 74 Silent [Act 2 entries](spirejoy/results/graph133-entry.json), mean differences from fixed were −0.013 and +0.041 fights cleared.

## Draft behavior

Each cell shows selections over offers of the named card. Skips use all reward menus. [Community data](spirejoy/V8_FORK_RESULTS.md) are descriptive. Progress, competing offers and survival can change the distribution.

| Reward menu | Community | binary | practice | fixed | branch | guard |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 36.0% (68/189) | 58.2% (128/220) | 45.1% (106/235) | 44.8% (108/241) | 41.5% (102/246) |
| Ironclad · Juggling | 11.1% (1571/14151) | 28.8% (49/170) | 20.1% (50/249) | 19.3% (48/249) | 20.2% (52/258) | 19.7% (50/254) |
| Ironclad · Stoke | 49.7% (2782/5602) | 27.3% (9/33) | 16.7% (6/36) | 31.7% (19/60) | 39.2% (20/51) | 33.3% (21/63) |
| Ironclad · Thrash | 39.7% (2213/5572) | 19.4% (6/31) | 26.8% (11/41) | 29.9% (20/67) | 30.3% (20/66) | 21.7% (15/69) |
| Ironclad · Skip | — | 23.9% (1569/6577) | 8.7% (660/7622) | 12.0% (1041/8660) | 12.0% (1031/8593) | 11.8% (1020/8650) |
| Silent · Acrobatics | 45.0% (4977/11060) | 42.7% (70/164) | 57.9% (106/183) | 41.8% (89/213) | 42.7% (88/206) | 42.2% (95/225) |
| Silent · Adrenaline | 76.0% (3707/4877) | 11.1% (2/18) | 46.4% (13/28) | 55.9% (19/34) | 55.3% (21/38) | 48.8% (21/43) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 44.4% (8/18) | 40.0% (8/20) | 41.2% (14/34) | 25.9% (7/27) | 44.4% (16/36) |
| Silent · Envenom | 28.1% (1372/4886) | 40.0% (6/15) | 40.0% (8/20) | 50.0% (16/32) | 45.2% (19/42) | 50.0% (14/28) |
| Silent · Grand Finale | 3.7% (183/4907) | 20.8% (5/24) | 29.2% (7/24) | 23.8% (10/42) | 22.9% (11/48) | 29.2% (14/48) |
| Silent · Master Planner | 15.2% (736/4847) | 52.4% (11/21) | 27.6% (8/29) | 20.9% (9/43) | 21.1% (8/38) | 13.2% (5/38) |
| Silent · Prepared | 37.7% (12205/32390) | 32.4% (164/506) | 58.2% (319/548) | 50.8% (308/606) | 46.7% (285/610) | 50.5% (314/622) |
| Silent · Skip | — | 24.1% (1422/5894) | 6.3% (407/6480) | 13.1% (953/7298) | 12.5% (917/7338) | 13.2% (976/7393) |

Removing the graph changed the top choice on 51 of 104 Ironclad and 32 of 48 Silent [held Act 2 menus](spirejoy/results/graph133-diagnostics.json). A fourfold graph weight reduced estimated local return for Silent. This tests reliance on the graph at inference. Independent transfer to the network remains unproven.

## Limitations and checks

- Guard retained all 153 original top combat choices on the held Act 2 menus. [3,624 fresh continuations](spirejoy/results/graph133-confirm.json) suggest that bounding targets discarded some useful exploration.
- Silent acquired Master Planner in five runs, used it in one and produced no [verified activation chain](spirejoy/results/graph133-engine.json). A [separate probe](spirejoy/results/graph133-secondary.json) changed one of 114 held follow-up choices with uncertain returns. Its parameters are excluded from guard.
- [Sampling audit](spirejoy/results/graph133-audit.json) and [reproduction instructions](spirejoy/GRAPH133.md#复核说明) require the local simulator exports, self-play banks and checkpoints. The repository contains code and aggregate results.
