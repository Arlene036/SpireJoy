# SpireJoy · Scratch 143

**Offline two-tower policy for A10.** The primary model cleared Act 1 in 275 of 1,000 Ironclad runs and 127 of 1,000 Silent runs. Only 13 and 1 cleared Act 2. Neither character finished a run. The proportion of wins that meet the joy criterion is undefined. This checkpoint is for research. It does not update the installed game advisor.

[Chinese report](spirejoy/GRAPH143.md) · [Evaluation plan](spirejoy/GRAPH143_PLAN.md) · [Results](spirejoy/results/graph143.json) · [Training](spirejoy/g143_train.py) · [Action audit](spirejoy/results/graph143-audit.json)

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
       Take mass       Card scores              Play + b*   Choice + .25 b*
       Skip mass       + m(a) × B(a)           softmax(T=.30)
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
 [Every legal action at sampled menus] → 8 draft / 4 combat trials → independent rule scorer
                  ├─ centered card target   → KL to build policy       × .50
                  └─ combat target  → KL to policy with full search    × .25
 [Initial combat distribution]     → KL to raw combat policy  × .25
 [Per-option outcomes] → two groups of four (draft) or two (combat)
       Both gaps > .05  ──┬─ draft log scores after graph  → ranking × .10
                          └─ combat scores before search   → ranking × .25

 Graph multiplier (frozen throughout this fit)
 [gA] [score deficit] [bonus deficit] [1] → 13 coefficients → 2 sigmoid → m(A)
 [gB] [score deficit] [bonus deficit] [1] → same weights    → 2 sigmoid → m(B)
 B(a) = 1.2 gap + 0.8 supply. Each weight m(a) is between 0 and 2.

 Inference only, same decision and same hidden-world samples
 [action] → [world 1] [world 2] [world 3] → relative scores + projected endings
                                  → average adjusted gaps → b*
~~~

A [directed graph](spirejoy/knowledge/README.md) represents possible support between cards. Each offer has ten features covering missing components, the order of earlier acquisitions, available support, duplicates and act. Unknown links contribute zero. The [input layer](spirejoy/g138_model.py) uses one zero-initialized matrix shared by both heroes. The skip token gets no direct offset and can read every offer through attention. The graph targets v0.115.0 and the simulator targets v0.111.0. Unmapped relationships are a limitation.

A second adjustment scales 1.2 times the gap feature plus 0.8 times the supply feature by a frozen multiplier before ranking cards at temperature 0.35. It preserves the total probability of taking a card. The learned input can change this total. The combat tower combines action scores and search at temperature 0.30.

## Learning signal

The [independent rule model](spirejoy/joyrm/settled30.py) scores effective burst, linked resources, productive draws and productive reuse over a completed trajectory. The policy originates from random initialization. The two-stage reference runs 64 batches with joy alone and 64 with victory plus joy. Neither player actions nor author checkpoints are used.

$$
J=\mathrm{mean}_b(0.35 B_b+0.30 C_b+0.20 F_b+0.15 E_b),
\qquad R_1=J/2,\quad R_2=(J+W)/2.
$$

The initial 64 batches yielded zero full victories. At equal batch count, the win-only reference made 14 main optimizer steps and the two-stage reference made 256 plus additional search training. This comparison cannot isolate the effect of delaying victory rewards.

A frozen, self-trained policy supplies four matched combat rollouts and eight matched draft rollouts for every legal option on a sampled menu. Each reached act contributes at most one menu for each of reward selection, action selection and follow-up choices. A follow-up might ask which item to discard. The two private towers, their output heads and the graph projection are optimized for 256 updates per fit. Each batch has 16 drafts, 8 plays and 8 follow-up decisions split equally between the two heroes.

Let $s=c_1(0.70+0.30J_1)$, where $c_i$ is battle success. $H$ averages $c_i(0.70+0.30J_i)$ over the first three battles including the current one. A loss leaves the remaining slots at zero. A full victory uses the available window. $A$ denotes entering the next act relative to the first evaluated fight or winning the run.

$$
Q=0.20s+0.45H+0.20A+0.15W.
$$

The [initial target](spirejoy/g134_target.py) limits the full distribution shift to 0.12 in total variation. To correct for changes that would arise even under mismatched outcomes, the [draft trainer](spirejoy/g139_train.py) rotates returns across the offered cards and computes the conditional distribution for each rotation. It subtracts their mean from the observed conditional target and adds this residual to the starting conditional policy. A common scale keeps each result nonnegative and within 0.12 TV of the starting conditional probabilities. The original total take probability and all other targets are preserved. This second bound applies only within cards. The 256 updates fit fixed targets and retain the initial combat policy when search is removed. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L_0=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_{C+search})
+0.25 D_{\rm KL}(p_0\Vert\pi_C).
$$

The [pairwise loss](spirejoy/g141_rank.py) uses a menu only when at least one ordered pair has an advantage greater than 0.05 in both disjoint groups of four streams for draft or two streams for combat. It averages terms within each menu and counts empty menus as zero. The build score includes the graph and temperature. The combat score excludes search and temperature. This allows a rarely sampled action to receive a gradient based on its own simulated outcomes.

$$
\ell(z,x)=\frac{\sum_{(a,b)\in D_x}\log(1+\exp(1-z_a+z_b))}{\max(1,|D_x|)}
$$

$$
\mathcal L=\mathcal L_0+0.10\,\mathbb E_B\ell(z_B,x)+0.25\,\mathbb E_C\ell(u,x).
$$

The fit uses 1,061 draft, 1,061 play and 922 follow-up menus. The base set contributes 55,076 continuations with five complete wins. The additional 17,072 draft branches include two wins. These 72,148 branches are clustered by run and action. They are not independent starts.

For the distribution target the draft trainer averages the two four-stream blocks elementwise. For ranking it compares the block means. The first-battle quality term is multiplied by the clear flag. This changes the training target only. The evaluation scorer and the recorded outcomes stay fixed.

## Graph and combat search

For scoring a draft the 13 inputs to the multiplier are the ten directed relation features, two deficits relative to other cards and a bias. The two deficits are the raw card score gap clipped to $[-3,0]$ and the graph bonus gap clipped to $[-2,0]$. A shared calibration vector is fixed here. It was fitted on the additional draft block by maximizing mean return conditional on taking a card with a weight penalty. The block is part of the training data. During tower fitting the ranking offset uses unit scale. At evaluation the frozen gate multiplies the graph bonus. The graph never contributes directly to the reward.

Combat scoring uses three possible hidden worlds. Each root action has four first-turn trials. The winning line by search score continues for up to four more turns with three candidates at each step. The simulator samples continuations with a simple action rule. The fitted policy reconsiders its options after each real decision. The two can disagree.

Let $q_{wa}$ be the clipped relative search score of action $a$ in world $w$. Use $t_{wa}$ equal to 1 for projected combat victory, −1 for defeat or 0 for a still open line. If an ending is invalid, use the original scores for that world.

$$
v_{wa}=q_{wa}+72t_{wa},\quad
d_{wa}=\max(-108,v_{wa}-\max_jv_{wj}),\qquad
b^*_a=(\overline d_a-\max_j\overline d_j)/12.
$$

The network does not train on the new offset. Its combat KL uses the recorded full search offset. Deployment in the offline runner uses $b^*$ for plays and $0.25b^*$ for follow-up choices. The independent reward model reads realized events only.

## Paired A10 evaluation

Every setting plays the same fresh starts, four blocks of 250 per character. Each start is counted once per setting. A proxy joy win requires a full victory and a run mean of at least 0.70. A dash denotes no wins. Mean J includes defeats. The rule score is uncalibrated against human enjoyment.

| Setting | Towers | Search | Graph |
| --- | --- | --- | --- |
| joint | Refit | Projected endings | Input and ranking |
| fit | Refit | Original | Input and ranking |
| parent | Reference | Original | Input and ranking |
| search | Reference | Projected endings | Input and ranking |
| input | Refit | Projected endings | Input only |
| bare | Refit | Projected endings | Off |

The binary reference optimizes wins. Practice is the early two-stage reference. The fit intervention changes both draft replication and first-battle credit. The search adjustment has its own matched controls.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 300 | 82 | 12 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.1870 |
| Ironclad | practice | 464 | 169 | 37 | 7 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2293 |
| Ironclad | parent | 585 | 260 | 58 | 14 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2552 |
| Ironclad | search | 606 | 249 | 60 | 15 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2558 |
| Ironclad | fit | 633 | 270 | 54 | 8 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2607 |
| Ironclad | joint | 635 | 275 | 76 | 13 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2598 |
| Ironclad | input | 628 | 239 | 59 | 7 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2525 |
| Ironclad | bare | 620 | 241 | 61 | 12 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2534 |
| Silent | binary | 218 | 43 | 2 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2168 |
| Silent | practice | 293 | 67 | 7 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2775 |
| Silent | parent | 470 | 131 | 15 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2917 |
| Silent | search | 471 | 131 | 17 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2947 |
| Silent | fit | 479 | 127 | 15 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2911 |
| Silent | joint | 485 | 127 | 17 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2946 |
| Silent | input | 480 | 118 | 15 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2901 |
| Silent | bare | 470 | 118 | 18 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2916 |

## Held decisions

On 645 combat menus, the ending adjustment changed 11 top choices. On the initial four matched continuations only one change improved the current clear rate. The remaining ten were tied. The [follow-up](spirejoy/results/graph143-switch.json) forces all legal actions in those 11 states and runs 16 new random streams with each of two continuation policies. Percentages are conditional on the selected historical states.

- With the original search the paired change in battle clear rate was -1.14 [-3.41, +0.00] percentage points.
- With projected endings it was +0.00 [+0.00, +0.00] points.

Intervals use a paired bootstrap over openings. The selected states are few. Simulated endings can disagree with what the actual policy achieves.

## Graph use and realized builds

The practice reference hit the action limit once. It counts as an unsuccessful run. There were no such stops in the primary group.

Removing both graph paths at the same draft states switched 20.9% of Ironclad top choices and 18.8% of Silent top choices. Disabling just the learned projection switched 3.9% and 2.6%. Disabling just the ranking term switched 23.7% and 20.7%. The interventions overlap. This describes action sensitivity. A full run with the graph disabled can visit different states.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 9130 | 20.9% (1910/9130) | 3.9% (354/9130) | 23.7% (2167/9130) | 2.901% | +0.318% | 0.372% | 1 |
| Ironclad | signal | 6270 | 30.5% (1910/6270) | 5.6% (354/6270) | 34.6% (2167/6270) | 4.224% | +0.464% | 0.542% | 1 |
| Ironclad | no_signal | 2860 | 0.0% (0/2860) | 0.0% (0/2860) | 0.0% (0/2860) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7545 | 18.7% (1413/7545) | 3.4% (255/7545) | 21.9% (1653/7545) | 2.731% | +0.272% | 0.314% | 0 |
| Ironclad | act2 | 1524 | 31.2% (476/1524) | 6.4% (97/1524) | 32.3% (493/1524) | 3.690% | +0.533% | 0.646% | 1 |
| Ironclad | act3 | 61 | 34.4% (21/61) | 3.3% (2/61) | 34.4% (21/61) | 4.095% | +0.653% | 0.701% | 0 |
| Silent | all | 7405 | 18.8% (1392/7405) | 2.6% (192/7405) | 20.7% (1531/7405) | 1.744% | +0.124% | 0.142% | 0 |
| Silent | signal | 4020 | 34.6% (1392/4020) | 4.8% (192/4020) | 38.1% (1531/4020) | 3.212% | +0.229% | 0.263% | 0 |
| Silent | no_signal | 3385 | 0.0% (0/3385) | 0.0% (0/3385) | 0.0% (0/3385) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6817 | 17.4% (1186/6817) | 2.4% (166/6817) | 19.3% (1314/6817) | 1.655% | +0.109% | 0.126% | 0 |
| Silent | act2 | 579 | 35.4% (205/579) | 4.5% (26/579) | 37.5% (217/579) | 2.771% | +0.292% | 0.331% | 0 |
| Silent | act3 | 9 | 11.1% (1/9) | 0.0% (0/9) | 0.0% (0/9) | 2.586% | +0.406% | 0.466% | 0 |

The Ironclad audit follows active exhaust, redraw and productive reuse. The Silent audit requires a discard, renewed draw of at least two cards in the turn, manual play and linked damage. Rows count runs with consecutive qualifying clears. Differences between characters are not comparable.

| Hero | Arm | Any-pair | Within-act | Three-in-act | Within-act-including-elite-or-boss |
| --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 102 | 100 | 28 | 42 |
| Ironclad | practice | 117 | 116 | 34 | 55 |
| Ironclad | parent | 128 | 122 | 31 | 68 |
| Ironclad | search | 118 | 114 | 31 | 72 |
| Ironclad | fit | 117 | 113 | 31 | 63 |
| Ironclad | joint | 123 | 118 | 34 | 74 |
| Ironclad | input | 126 | 122 | 37 | 77 |
| Ironclad | bare | 122 | 118 | 31 | 70 |
| Silent | binary | 36 | 35 | 10 | 12 |
| Silent | practice | 71 | 70 | 31 | 29 |
| Silent | parent | 61 | 61 | 32 | 39 |
| Silent | search | 63 | 63 | 33 | 33 |
| Silent | fit | 67 | 67 | 28 | 37 |
| Silent | joint | 70 | 69 | 30 | 39 |
| Silent | input | 63 | 63 | 29 | 36 |
| Silent | bare | 66 | 66 | 31 | 35 |

## Reward-card distribution

[Community counts](spirejoy/V8_FORK_RESULTS.md) are an external v0.111.0 A10 reference. The denominator is reward menus offering each card, or all reward menus for skip. The community is a descriptive reference only. Some offers are rare.

| Reward menu | Community | binary | parent | fit | joint | bare |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 32.6% (61/187) | 28.0% (69/246) | 32.5% (81/249) | 31.3% (84/268) | 27.8% (73/263) |
| Ironclad · Juggling | 11.1% (1571/14151) | 23.1% (42/182) | 6.5% (16/248) | 4.8% (12/251) | 4.1% (10/244) | 5.6% (13/234) |
| Ironclad · Stoke | 49.7% (2782/5602) | 12.5% (3/24) | 12.7% (9/71) | 16.4% (11/67) | 13.8% (9/65) | 23.5% (12/51) |
| Ironclad · Thrash | 39.7% (2213/5572) | 17.2% (5/29) | 25.8% (16/62) | 23.1% (15/65) | 27.7% (18/65) | 30.2% (16/53) |
| Ironclad · Skip | — | 24.4% (1584/6498) | 12.3% (1083/8783) | 11.4% (1019/8956) | 11.4% (1042/9130) | 10.7% (934/8760) |
| Silent · Acrobatics | 45.0% (4977/11060) | 29.1% (46/158) | 18.3% (38/208) | 20.5% (45/220) | 24.5% (54/220) | 20.6% (46/223) |
| Silent · Adrenaline | 76.0% (3707/4877) | 20.0% (6/30) | 45.0% (18/40) | 64.9% (24/37) | 51.4% (19/37) | 54.8% (17/31) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 59.3% (16/27) | 24.4% (11/45) | 20.0% (8/40) | 26.2% (11/42) | 14.9% (7/47) |
| Silent · Envenom | 28.1% (1372/4886) | 43.8% (7/16) | 11.1% (4/36) | 16.7% (6/36) | 12.5% (4/32) | 9.1% (3/33) |
| Silent · Grand Finale | 3.7% (183/4907) | 13.3% (2/15) | 43.8% (14/32) | 29.6% (8/27) | 29.4% (10/34) | 41.7% (15/36) |
| Silent · Master Planner | 15.2% (736/4847) | 53.3% (8/15) | 5.4% (2/37) | 12.2% (5/41) | 17.9% (7/39) | 12.8% (5/39) |
| Silent · Prepared | 37.7% (12205/32390) | 34.6% (179/518) | 45.7% (289/633) | 46.4% (302/651) | 47.6% (307/645) | 39.5% (245/620) |
| Silent · Skip | — | 22.7% (1336/5886) | 12.7% (934/7371) | 12.7% (947/7447) | 12.5% (929/7405) | 12.4% (913/7341) |

Seven Silent runs acquired Master Planner and all seven had a legal opportunity to play it. One run played it. No resulting marked autoplay was confirmed. In a post-hoc probe, playing it immediately increased observed automatic plays by 0.43 per battle on average, with no change in that battle’s clear rate. The seven states provide limited evidence.

## Reproduction

The [report](spirejoy/GRAPH143.md) includes commands and local requirements. The repository contains code and aggregate results. The simulator, self-play archives, local weights and game-derived inputs are needed to repeat the run. The release tool compares the exported policies with their recorded decisions and verifies the first opening for each setting and hero.
