# SpireJoy · Scratch 140

**Offline research checkpoint.** The primary model cleared Act 1 in 260 of 1,000 Ironclad runs and 129 of 1,000 Silent runs. Eleven and three cleared Act 2, respectively. All seven configurations had zero complete wins across 14,000 runs. The proxy joy share among wins is undefined. The common starting checkpoint remains the reference and the in-game assistant is unchanged.

[Full report in Chinese](spirejoy/GRAPH140.md) · [Experiment design](spirejoy/GRAPH140_PLAN.md) · [Results](spirejoy/results/graph140.json) · [Training code](spirejoy/g140_train.py) · [Action audit](spirejoy/results/graph140-audit.json)

## What the policy observes

Ironclad and Silent use the same model. The state includes the current hero, floor, act, available resources and legal options. Card tokens include identity, zone, numeric features and available upgrades. A draft option also receives the current number of matching copies divided by five. Combat choice tokens include current card flags. The map and campfire policy is frozen.

~~~text
One bracket = one token. Two snapshots of the same policy.

 BUILD    [Run] [Boss] [Deck pool] [Deck card+] [Deck card ×2] [Relic]
          [Relic pool] [Potion] [Take A] [Take B+] [Take C] [Skip]

 COMBAT   [State] [Enemy] [Power] [Hand card] [Hand card+] [Pile summary]
          [Play X on enemy 1] [Play Y] [Drink potion] [End turn]
 CHOICE   [State] [Hand card] ... [Discard X] [Discard Y] [Done]

 Section + entity ID + categorical embeddings + optional pooled IDs
                                  +
 210 numeric fields + 48 static features → symlog → Linear(48) → SiLU → Linear(32)
                                  │
                    [x0] [x1] [x2] ... [xn]
                        Shared block 1 (frozen)
                     ╱                          ╲
      [Take A] [Take B+] [Take C] [Skip]       [Play X] [Play Y] ...
          +        +        +       0                   │
       gA · L   gB · L   gC · L                         │
          │        │        │                           │
       Build Transformer 2B                   Combat Transformer 2C
             RMSNorm                                  RMSNorm
      One score per option                   One score per action
            ╱           ╲                              │
       Take mass       Card scores              Play + b   Choice + 0.25 b
       Skip mass       + fixed graph bias       softmax(T=.30)
           │           softmax(T=.35)                  │
           └──────────────────┘                        │
    [P(A)] [P(B+)] [P(C)] [P(Skip)]            [P(X)] [P(Y)] ...

 gA ...   10 directed relation features per candidate, from the current deck
 L        Shared 10 × 32 matrix, initialized to zero, trained on draft outcomes
 Block    U = RMSNorm(X)          Q = UWq     K = UWk     V = UWv
          Y = X + SelfAttention(Q,K,V)       2 heads, 16 channels each
          H = Y + SwiGLU(RMSNorm(Y))         32 → 80 → 32
 Head     wᵀ SiLU(Wo h_option + Ws h_state + Wk e_kind + b) + c
 Map      [Run] [Boss] [Deck ...] [Relics ...] [Route A] [Route B]
 Camp     [Run] [Boss] [Deck ...] [Relics ...] [Rest] [Smith] ...
          Frozen navigation policy with paired search

 Training only
 [Every legal action at sampled menus] → 4 continuations each → independent rule scorer
                  ├─ centered card target   → KL to build policy       × .50
                  └─ combat target  → KL to policy with full search    × .25
 [Initial combat distribution]     → KL to raw combat policy  × .25
~~~

A [directed graph](spirejoy/knowledge/README.md) represents possible support between cards. Each offer has ten features covering missing components, the order of earlier acquisitions, available support, duplicates and act. Unknown links contribute zero. The [input layer](spirejoy/g138_model.py) uses one zero-initialized matrix shared by both heroes. The skip token gets no direct offset and can read every offer through attention. The graph targets v0.115.0 and the simulator targets v0.111.0. Unmapped relationships are a limitation.

A second, fixed adjustment adds 1.2 times the gap feature plus 0.8 times the supply feature before ranking cards at temperature 0.35. It preserves the total probability of taking a card. The learned input can change this total. The combat tower combines action scores and search at temperature 0.30.

## Learning signal

The [independent rule model](spirejoy/joyrm/settled30.py) scores effective burst, linked resources, productive draws and productive reuse over a completed trajectory. The policy originates from random initialization. The two-stage reference runs 64 batches with joy alone and 64 with victory plus joy. Neither player actions nor author checkpoints are used.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The initial 64 batches yielded zero full victories. At equal batch count, the win-only reference made 14 main optimizer steps and the two-stage reference made 256 plus additional search training. This comparison cannot isolate the effect of delaying victory rewards.

A frozen, self-trained policy generates four matched rollouts for every legal option on a sampled menu. Each reached act contributes at most one menu for each of reward selection, action selection and follow-up choices. A follow-up might ask which item to discard. The two private towers, their output heads and the graph projection are optimized for 256 updates per fit. Each batch has 16 drafts, 8 plays and 8 follow-up decisions split equally between the two heroes.

Let $s=0.70c_1+0.30J_1$, where $c_i$ is battle success. $H$ averages $c_i(0.70+0.30J_i)$ over the first three battles including the current one. A loss leaves the remaining slots at zero. A full victory uses the available window. $A$ denotes entering the next act relative to the first evaluated fight or winning the run.

$$
Q_{\rm short}=0.85s+0.15W,\qquad Q_{\rm forward}=0.20s+0.45H+0.20A+0.15W.
$$

The [initial target](spirejoy/g134_target.py) limits the full distribution shift to 0.12 in total variation. To correct for changes that would arise even under mismatched outcomes, the [draft trainer](spirejoy/g139_train.py) rotates returns across the offered cards and computes the conditional distribution for each rotation. It subtracts their mean from the observed conditional target and adds this residual to the starting conditional policy. A common scale keeps each result nonnegative and within 0.12 TV of the starting conditional probabilities. The original total take probability and all other targets are preserved. This second bound applies only within cards. The 256 updates fit fixed targets and retain the initial combat policy when search is removed. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_{C+search})
+0.25 D_{\rm KL}(p_0\Vert\pi_C).
$$

## Paired A10 evaluation

The four configurations cross the short and forward training returns with full or attenuated follow-up search. **Joint** was designated in advance. Both fits use full search during training. At evaluation, bridge and joint keep one quarter of the follow-up search offset. Play search stays at full strength. Local and bridge share weights, as do context and joint. Binary uses a win-only reference, practice uses the two-stage reference, and guard is the common starting checkpoint. Each arm sees the same four batches of 250 new openings per hero. A proxy joy win requires a full victory and mean rule score of at least 0.70. A dash means no wins in the denominator.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 298 | 88 | 13 | 5 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.1868 |
| Ironclad | practice | 462 | 153 | 25 | 10 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2266 |
| Ironclad | guard | 598 | 260 | 56 | 13 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2516 |
| Ironclad | local | 581 | 247 | 51 | 14 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2526 |
| Ironclad | bridge | 586 | 250 | 56 | 13 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2536 |
| Ironclad | context | 584 | 260 | 53 | 14 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2512 |
| Ironclad | joint | 585 | 260 | 52 | 11 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2512 |
| Silent | binary | 229 | 50 | 3 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2132 |
| Silent | practice | 306 | 81 | 11 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2770 |
| Silent | guard | 495 | 146 | 23 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2935 |
| Silent | local | 500 | 146 | 21 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.3017 |
| Silent | bridge | 488 | 141 | 17 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.3020 |
| Silent | context | 499 | 141 | 19 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2969 |
| Silent | joint | 489 | 129 | 20 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2954 |

Attenuation reduced the fraction of follow-up menus with at least 99.5% mass on one option from 55.7% to 22.7% for Ironclad and from 47.9% to 28.3% for Silent. Neither hero showed a clear improvement in act completion. The longer training target reduced mean Silent rule score by 0.00567 in the matched factorial comparison. These estimates describe one fitted pair.

In the [held-out diagnostic](spirejoy/results/graph140-diagnostics.json), 40 play menus had an alternative that beat the starting favorite on both halves of the rollout sample by more than 0.05. Only one projected training target ranked such an alternative first, and the trained model did so on none. This diagnostic uses outcome-based selection and cannot establish a causal gain.

## Repeated outcomes

Count runs with two consecutive wins showing the same mechanism. Ironclad must redraw and reuse a productive instance after active exhaust. Silent must discard, draw at least twice, and use a drawn card in a productive chain on the same turn. The within-act columns reset at every act boundary. For the last column one of the two rooms must be elite or boss. These observations do not measure player enjoyment.

| Hero | Arm | Any-pair | Within-act | Three-in-act | Within-act-including-elite-or-boss |
| --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 98 | 97 | 31 | 40 |
| Ironclad | practice | 114 | 109 | 32 | 57 |
| Ironclad | guard | 127 | 124 | 39 | 59 |
| Ironclad | local | 123 | 120 | 39 | 58 |
| Ironclad | bridge | 119 | 114 | 35 | 53 |
| Ironclad | context | 117 | 108 | 32 | 53 |
| Ironclad | joint | 118 | 110 | 32 | 54 |
| Silent | binary | 24 | 24 | 10 | 8 |
| Silent | practice | 59 | 58 | 24 | 23 |
| Silent | guard | 73 | 68 | 33 | 31 |
| Silent | local | 90 | 87 | 46 | 49 |
| Silent | bridge | 92 | 91 | 44 | 48 |
| Silent | context | 83 | 82 | 38 | 47 |
| Silent | joint | 80 | 80 | 36 | 46 |

## Graph use

On the same joint reward menus, switch off both graph paths, just the learned projection or just the fixed ordering. A change in the top option measures sensitivity. The total variation and skip columns refer to the learned input alone. Full-run causal effects need separate runs.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 8611 | 34.8% (2997/8611) | 1.0% (85/8611) | 33.4% (2873/8611) | 0.925% | +0.089% | 0.197% | 1 |
| Ironclad | signal | 5821 | 51.5% (2997/5821) | 1.5% (85/5821) | 49.4% (2873/5821) | 1.368% | +0.131% | 0.291% | 1 |
| Ironclad | no_signal | 2790 | 0.0% (0/2790) | 0.0% (0/2790) | 0.0% (0/2790) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7262 | 31.8% (2312/7262) | 0.7% (50/7262) | 30.5% (2213/7262) | 0.817% | +0.104% | 0.185% | 1 |
| Ironclad | act2 | 1297 | 50.7% (658/1297) | 2.7% (35/1297) | 48.9% (634/1297) | 1.479% | +0.003% | 0.258% | 0 |
| Ironclad | act3 | 52 | 51.9% (27/52) | 0.0% (0/52) | 50.0% (26/52) | 2.183% | +0.023% | 0.272% | 0 |
| Silent | all | 7386 | 31.1% (2297/7386) | 0.4% (31/7386) | 30.4% (2245/7386) | 0.485% | +0.036% | 0.080% | 0 |
| Silent | signal | 4063 | 56.5% (2297/4063) | 0.8% (31/4063) | 55.3% (2245/4063) | 0.881% | +0.065% | 0.145% | 0 |
| Silent | no_signal | 3323 | 0.0% (0/3323) | 0.0% (0/3323) | 0.0% (0/3323) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6786 | 29.6% (2011/6786) | 0.4% (28/6786) | 28.9% (1964/6786) | 0.444% | +0.036% | 0.075% | 0 |
| Silent | act2 | 589 | 47.0% (277/589) | 0.3% (2/589) | 46.2% (272/589) | 0.941% | +0.031% | 0.133% | 0 |
| Silent | act3 | 11 | 81.8% (9/11) | 9.1% (1/11) | 81.8% (9/11) | 1.406% | +0.077% | 0.156% | 0 |

## Reward-card distribution

[Community counts](spirejoy/V8_FORK_RESULTS.md) are an external A10 reference for the simulator version. The denominator is the number of reward menus offering the card, or all reward menus for skip. Policies can reach different offers. Sparse cells are descriptive.

| Reward menu | Community | binary | practice | guard | joint |
| --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 40.4% (74/183) | 54.0% (109/202) | 45.5% (115/253) | 48.7% (127/261) |
| Ironclad · Juggling | 11.1% (1571/14151) | 18.1% (39/215) | 18.0% (44/244) | 18.1% (47/259) | 13.5% (34/252) |
| Ironclad · Stoke | 49.7% (2782/5602) | 7.7% (2/26) | 25.7% (9/35) | 13.8% (8/58) | 15.9% (11/69) |
| Ironclad · Thrash | 39.7% (2213/5572) | 26.7% (8/30) | 24.4% (11/45) | 26.4% (19/72) | 23.1% (15/65) |
| Ironclad · Skip | — | 25.2% (1636/6502) | 8.7% (664/7605) | 11.2% (971/8667) | 12.1% (1042/8611) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.0% (55/157) | 56.7% (97/171) | 40.0% (88/220) | 39.8% (82/206) |
| Silent · Adrenaline | 76.0% (3707/4877) | 42.1% (8/19) | 55.2% (16/29) | 45.2% (14/31) | 54.1% (20/37) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 34.6% (9/26) | 46.9% (15/32) | 48.0% (24/50) | 39.0% (16/41) |
| Silent · Envenom | 28.1% (1372/4886) | 38.9% (7/18) | 35.5% (11/31) | 35.0% (14/40) | 39.5% (15/38) |
| Silent · Grand Finale | 3.7% (183/4907) | 20.0% (3/15) | 22.7% (5/22) | 26.0% (13/50) | 26.5% (9/34) |
| Silent · Master Planner | 15.2% (736/4847) | 22.6% (7/31) | 26.5% (9/34) | 26.9% (14/52) | 21.3% (10/47) |
| Silent · Prepared | 37.7% (12205/32390) | 33.8% (178/527) | 57.0% (330/579) | 47.4% (306/646) | 46.4% (297/640) |
| Silent · Skip | — | 23.6% (1402/5949) | 6.4% (417/6512) | 12.7% (943/7406) | 13.3% (986/7386) |

## Reproducibility

The [report](spirejoy/GRAPH140.md) links the matched outcomes, per-action audits and reproduction commands. Full simulation requires the local research runner, archived self-play data and the user's game-derived resources. The public tables contain aggregate results. The game assistant is unchanged.
