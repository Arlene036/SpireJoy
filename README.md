# SpireJoy · Scratch 142

**Offline research checkpoint.** In 1,000 paired A10 starts per hero, the primary policy cleared Act 1 in 271 Ironclad runs and 144 Silent runs. Only 12 and 2 cleared Act 2. Neither hero completed a run under the primary policy. Its proxy joy-win share among wins is undefined. Disabling both graph paths changed 21.3% and 18.9% of the top draft choices, respectively.

[Full report in Chinese](spirejoy/GRAPH142.md) · [Experiment design](spirejoy/GRAPH142_PLAN.md) · [Results](spirejoy/results/graph142.json) · [Training code](spirejoy/g142_train.py) · [Action audit](spirejoy/results/graph142-audit.json)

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
 [Every legal action at sampled menus] → 4 continuations each → independent rule scorer
                  ├─ centered card target   → KL to build policy       × .50
                  └─ combat target  → KL to policy with full search    × .25
 [Initial combat distribution]     → KL to raw combat policy  × .25
 [Four returns for each option] → two disjoint pairs of streams
       Both gaps > .05  ──┬─ draft log scores after graph  → ranking × .10
                          └─ combat scores before search   → ranking × .25

 Graph calibration (towers frozen)
 [gA] [score deficit] [bonus deficit] [1] → 13 coefficients → 2 sigmoid → m(A)
 [gB] [score deficit] [bonus deficit] [1] → same weights    → 2 sigmoid → m(B)
 B(a) = 1.2 gap + 0.8 supply. Each weight m(a) is between 0 and 2.
 [Four NEW continuations per action] → mean return Q(a)
 [Card probabilities given take]    → maximize expected Q minus weight penalty
~~~

A [directed graph](spirejoy/knowledge/README.md) represents possible support between cards. Each offer has ten features covering missing components, the order of earlier acquisitions, available support, duplicates and act. Unknown links contribute zero. The [input layer](spirejoy/g138_model.py) uses one zero-initialized matrix shared by both heroes. The skip token gets no direct offset and can read every offer through attention. The graph targets v0.115.0 and the simulator targets v0.111.0. Unmapped relationships are a limitation.

Before calibration, a second adjustment adds 1.2 times the gap feature plus 0.8 times the supply feature before ranking cards at temperature 0.35. It preserves the total probability of taking a card. The learned input can change this total. The combat tower combines action scores and search at temperature 0.30.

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
Q=0.20s+0.45H+0.20A+0.15W.
$$

The [initial target](spirejoy/g134_target.py) limits the full distribution shift to 0.12 in total variation. To correct for changes that would arise even under mismatched outcomes, the [draft trainer](spirejoy/g139_train.py) rotates returns across the offered cards and computes the conditional distribution for each rotation. It subtracts their mean from the observed conditional target and adds this residual to the starting conditional policy. A common scale keeps each result nonnegative and within 0.12 TV of the starting conditional probabilities. The original total take probability and all other targets are preserved. This second bound applies only within cards. The 256 updates fit fixed targets and retain the initial combat policy when search is removed. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L_0=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_{C+search})
+0.25 D_{\rm KL}(p_0\Vert\pi_C).
$$

The [pairwise loss](spirejoy/g141_rank.py) uses a menu only when at least one ordered pair has an advantage greater than 0.05 in both disjoint two-stream groups. It averages terms within each menu and counts empty menus as zero. The build score includes the graph and temperature. The combat score excludes search and temperature. This allows a rarely sampled action to receive a gradient based on its own simulated outcomes.

$$
\ell(z,x)=\frac{\sum_{(a,b)\in D_x}\log(1+\exp(1-z_a+z_b))}{\max(1,|D_x|)}
$$

$$
\mathcal L=\mathcal L_0+0.10\,\mathbb E_B\ell(z_B,x)+0.25\,\mathbb E_C\ell(u,x).
$$

The sample contains 3,044 menus, 55,076 continuations and 5 complete victories. The selection rule retains 4,844 pairs at 1,202 menus. Two fits use identical starting weights, samples and budgets. The control reproduces the reference parameters exactly. The factorial comparison swaps private blocks and their associated heads after fitting. All four cells use full search for plays and one quarter of the search offset for follow-up decisions at evaluation.

## Learning when to use the graph

The two towers and graph projection are frozen during calibration. For each card $a$, the base graph bonus is $B_a=1.2\,\mathrm{gap}_a+0.8\,\mathrm{supply}_a$. The model multiplies this by $m_a=2\sigma(w^\top x_a)$. The 13 inputs are the ten relation features, the raw policy score relative to the best card clipped to $[-3,0]$, the bonus relative to the largest bonus clipped to $[-2,0]$, and an intercept. A missing bonus stays zero. The candidate distribution preserves take mass.

Each of the 1,061 training draft menus was replayed with its original four streams. Four additional rollouts for every legal option yielded 17,072 new branches with two full victories. Only these additional returns enter the calibration objective. The scalar control learns just the intercept. Both models use 256 full-batch Adam updates at a learning rate of 0.05, with equal weight per hero.

$$
\mathcal L_{\rm gate}=-\mathbb E_{h,x}\sum_{a\in\mathcal A_x}\mathrm{softmax}_{a}((z_a+m_a B_a)/0.35)\,\bar Q_a^{5:8}+10^{-4}\sum_{j=1}^{12}w_j^2.
$$

## Paired A10 evaluation

Each row uses the same four batches of 250 fresh starts per hero. A proxy joy win requires a full victory and a run-wide score of at least 0.70. A dash means no wins. Mean J includes losses. The proxy has no human calibration.

- **joint** is the preselected candidate. It uses one contextual multiplier per offer.
- **fixed** sets all multipliers to one. **constant** uses a learned scalar. **input** keeps the projection alone. **bare** disables both graph paths during inference.
- **choice** removes search from follow-up choices. **soft** halves the search adjustment on active plays. Both retain the contextual graph. The standard multipliers for active plays and choices are 1 and 0.25.
- **guard** is the self-trained starting point. **binary** and **practice** are earlier win-only and two-stage references with different optimization budgets.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 309 | 85 | 16 | 4 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1878 |
| Ironclad | practice | 439 | 166 | 27 | 6 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2300 |
| Ironclad | guard | 590 | 251 | 47 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2526 |
| Ironclad | fixed | 627 | 257 | 59 | 14 | 7 | 1/1,000 | 0.1% | 0.0% | 0.0% | 0.2530 |
| Ironclad | bare | 631 | 257 | 54 | 14 | 5 | 0/1,000 | 0.0% | — | 0.0% | 0.2543 |
| Ironclad | input | 622 | 251 | 55 | 16 | 8 | 0/1,000 | 0.0% | — | 0.0% | 0.2533 |
| Ironclad | constant | 624 | 257 | 56 | 19 | 7 | 0/1,000 | 0.0% | — | 0.0% | 0.2538 |
| Ironclad | joint | 639 | 271 | 76 | 12 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2574 |
| Ironclad | choice | 610 | 247 | 62 | 15 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2531 |
| Ironclad | soft | 611 | 248 | 46 | 9 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2518 |
| Silent | binary | 207 | 48 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2138 |
| Silent | practice | 326 | 82 | 7 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2768 |
| Silent | guard | 477 | 143 | 21 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2906 |
| Silent | fixed | 467 | 150 | 16 | 3 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2902 |
| Silent | bare | 498 | 161 | 23 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2907 |
| Silent | input | 492 | 149 | 20 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2881 |
| Silent | constant | 493 | 155 | 27 | 4 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2903 |
| Silent | joint | 492 | 144 | 18 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2941 |
| Silent | choice | 472 | 141 | 15 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2919 |
| Silent | soft | 499 | 148 | 14 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2924 |

Across the 20,000 evaluated runs, only the unit-multiplier Ironclad completed one run. Its J was 0.344. No configuration reproduced that victory over 64 additional streams per configuration on the winning opening. Compared with unit weighting, mean J across all starts rose by 0.00447 for Ironclad and 0.00392 for Silent. The held-menu continuation return had no clear advantage. In 13 of 14 primary starts reaching Act 3, even perfect scores across the observed remaining fights could not bring mean J to 0.70. Early death can shorten this window. Replaying two blocks of four streams per action produced the same best card in only 47.2% of Ironclad and 44.0% of Silent training cases with unequal bonuses and a unique maximum in both blocks. The [sensitivity check](spirejoy/results/graph142-noise.json) groups estimates by opening.

Silent took Master Planner on four of 42 menus. None of the four decks had a card from the first support group at acquisition. Two runs played it. Neither produced a verified auto-play of a marked discard. Grand Finale was legal in only six of the 19 runs that acquired it. These observations motivate separate checks of acquisition, opportunity, execution and repeated payoff.

## Graph use and transfer

Each row compares graph removals on the same naturally occurring choices. The input-off column recomputes the multiplier after removing the projection. Ranking-off removes only the bonus. The last four columns compare the full policy with the input-off policy. Signed changes are full minus input-off.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 8988 | 21.3% (1917/8988) | 5.6% (506/8988) | 25.1% (2254/8988) | 3.736% | +0.325% | 0.369% | 1 |
| Ironclad | signal | 6165 | 31.1% (1917/6165) | 8.2% (506/6165) | 36.6% (2254/6165) | 5.446% | +0.475% | 0.539% | 1 |
| Ironclad | no_signal | 2823 | 0.0% (0/2823) | 0.0% (0/2823) | 0.0% (0/2823) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7551 | 19.7% (1486/7551) | 5.1% (388/7551) | 23.3% (1762/7551) | 3.386% | +0.237% | 0.284% | 1 |
| Ironclad | act2 | 1375 | 30.3% (417/1375) | 8.3% (114/1375) | 34.5% (475/1375) | 5.564% | +0.756% | 0.790% | 0 |
| Ironclad | act3 | 62 | 22.6% (14/62) | 6.5% (4/62) | 27.4% (17/62) | 5.776% | +1.469% | 1.469% | 0 |
| Silent | all | 7537 | 18.9% (1427/7537) | 4.7% (357/7537) | 22.3% (1684/7537) | 3.118% | +0.241% | 0.248% | 0 |
| Silent | signal | 4184 | 34.1% (1427/4184) | 8.5% (357/4184) | 40.2% (1684/4184) | 5.617% | +0.435% | 0.447% | 0 |
| Silent | no_signal | 3353 | 0.0% (0/3353) | 0.0% (0/3353) | 0.0% (0/3353) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6859 | 17.8% (1219/6859) | 4.6% (316/6859) | 21.0% (1441/6859) | 2.965% | +0.197% | 0.204% | 0 |
| Silent | act2 | 667 | 30.4% (203/667) | 6.1% (41/667) | 35.7% (238/667) | 4.642% | +0.669% | 0.674% | 0 |
| Silent | act3 | 11 | 45.5% (5/11) | 0.0% (0/11) | 45.5% (5/11) | 6.041% | +1.295% | 1.295% | 0 |

The next table includes only positive bonuses. The flip rates compare the contextual policy with unit and scalar multipliers at the same menus.

| Hero | Act | Options | Mean | P05 | P50 | P95 | Amplified | Menus | vs-unit-top | vs-scalar-top |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 1 | 7969 | 0.856 | 0.237 | 0.542 | 1.815 | 37.6% (2997/7969) | 4819 | 30.8% (1484/4819) | 22.0% (1061/4819) |
| Ironclad | 2 | 2924 | 0.967 | 0.307 | 0.793 | 1.824 | 47.4% (1386/2924) | 1284 | 42.4% (544/1284) | 27.8% (357/1284) |
| Ironclad | 3 | 169 | 1.051 | 0.315 | 1.152 | 1.815 | 54.4% (92/169) | 62 | 54.8% (34/62) | 25.8% (16/62) |
| Ironclad | all | 11062 | 0.888 | 0.253 | 0.556 | 1.818 | 40.5% (4475/11062) | 6165 | 33.4% (2062/6165) | 23.3% (1434/6165) |
| Silent | 1 | 5394 | 0.840 | 0.228 | 0.523 | 1.804 | 36.9% (1990/5394) | 3603 | 33.6% (1211/3603) | 26.0% (936/3603) |
| Silent | 2 | 1134 | 0.979 | 0.298 | 0.897 | 1.824 | 47.8% (542/1134) | 570 | 39.3% (224/570) | 28.2% (161/570) |
| Silent | 3 | 25 | 0.937 | 0.375 | 0.895 | 1.757 | 48.0% (12/25) | 11 | 36.4% (4/11) | 36.4% (4/11) |
| Silent | all | 6553 | 0.864 | 0.237 | 0.542 | 1.813 | 38.8% (2544/6553) | 4184 | 34.4% (1439/4184) | 26.3% (1101/4184) |

On a separate historical panel, estimate each distribution's expected return using four paired continuations per action. Differences are first minus second. Each opening has equal weight. Intervals are paired 95% bootstrap estimates. This diagnostic panel has informed prior design decisions.

| Hero | Decision | Contrast | Menus | Starts | Top-switch% | Expected-Q | Top-Q | Battle-win-pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | draft | joint-bare | 185 | 182 | +27.47 [+21.15, +34.07] | +0.00261 [-0.00014, +0.00568] | +0.00218 [-0.00635, +0.01171] | +0.29 [-0.19, +0.80] |
| Ironclad | draft | joint-constant | 185 | 182 | +22.53 [+16.76, +28.57] | +0.00189 [-0.00059, +0.00450] | -0.00226 [-0.01003, +0.00571] | +0.21 [-0.21, +0.65] |
| Ironclad | draft | joint-fixed | 185 | 182 | +32.42 [+25.82, +39.56] | -0.00080 [-0.00412, +0.00264] | -0.00300 [-0.01002, +0.00451] | -0.06 [-0.66, +0.54] |
| Ironclad | draft | joint-input | 185 | 182 | +33.24 [+26.37, +40.38] | +0.00314 [+0.00014, +0.00641] | +0.00731 [-0.00120, +0.01681] | +0.32 [-0.19, +0.87] |
| Ironclad | play | soft-joint | 185 | 182 | +5.49 [+2.20, +9.34] | +0.00004 [-0.00090, +0.00100] | +0.00039 [-0.00092, +0.00208] | -0.07 [-0.19, +0.01] |
| Ironclad | prompt | choice-joint | 135 | 132 | +29.17 [+21.97, +37.12] | +0.00040 [-0.00456, +0.00574] | +0.00543 [-0.00125, +0.01379] | -0.10 [-1.16, +0.96] |
| Silent | draft | joint-bare | 164 | 163 | +24.54 [+17.79, +31.29] | -0.00221 [-0.00543, +0.00099] | -0.00493 [-0.01363, +0.00377] | -0.06 [-0.65, +0.55] |
| Silent | draft | joint-constant | 164 | 163 | +18.40 [+12.27, +24.54] | -0.00165 [-0.00422, +0.00100] | -0.00308 [-0.01151, +0.00560] | -0.04 [-0.51, +0.50] |
| Silent | draft | joint-fixed | 164 | 163 | +23.93 [+17.79, +30.67] | +0.00199 [-0.00278, +0.00712] | +0.00184 [-0.00717, +0.01190] | +0.49 [-0.26, +1.44] |
| Silent | draft | joint-input | 164 | 163 | +28.83 [+22.09, +35.58] | -0.00236 [-0.00593, +0.00096] | -0.00709 [-0.01501, +0.00025] | -0.11 [-0.72, +0.50] |
| Silent | play | soft-joint | 164 | 163 | +6.13 [+3.07, +9.82] | +0.00121 [-0.00011, +0.00301] | -0.00047 [-0.00144, +0.00003] | +0.06 [-0.09, +0.26] |
| Silent | prompt | choice-joint | 161 | 160 | +20.94 [+14.69, +27.50] | +0.00079 [-0.00400, +0.00481] | +0.00131 [-0.00466, +0.00741] | -0.33 [-1.61, +0.46] |

## Realized builds

A qualifying Ironclad fight includes active exhaust, a redraw and productive reuse of an original card. Silent needs a discard followed by at least two draws and a manual play connected to effective output that turn. Counts require consecutive wins satisfying the criterion. The first column allows crossing an act boundary.

| Hero | Arm | Any-pair | Within-act | Three-in-act | Within-act-including-elite-or-boss |
| --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 90 | 89 | 21 | 44 |
| Ironclad | practice | 92 | 90 | 28 | 53 |
| Ironclad | guard | 118 | 109 | 33 | 61 |
| Ironclad | fixed | 121 | 110 | 32 | 63 |
| Ironclad | bare | 127 | 117 | 38 | 69 |
| Ironclad | input | 122 | 114 | 37 | 67 |
| Ironclad | constant | 127 | 117 | 39 | 67 |
| Ironclad | joint | 124 | 117 | 30 | 71 |
| Ironclad | choice | 111 | 105 | 26 | 65 |
| Ironclad | soft | 115 | 109 | 37 | 66 |
| Silent | binary | 31 | 31 | 12 | 15 |
| Silent | practice | 52 | 52 | 20 | 23 |
| Silent | guard | 83 | 83 | 35 | 37 |
| Silent | fixed | 75 | 74 | 24 | 34 |
| Silent | bare | 63 | 62 | 26 | 35 |
| Silent | input | 61 | 61 | 24 | 34 |
| Silent | constant | 65 | 65 | 28 | 35 |
| Silent | joint | 76 | 75 | 31 | 38 |
| Silent | choice | 78 | 77 | 27 | 42 |
| Silent | soft | 70 | 68 | 29 | 31 |

## Reward-card distribution

[Community counts](spirejoy/V8_FORK_RESULTS.md) are an external A10 reference from v0.111.0. The denominator is the number of reward menus offering each card, or all menus for skip. Policies reach different states. Rare offers carry considerable uncertainty.

| Reward menu | Community | binary | fixed | bare | input | joint |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 37.3% (84/225) | 45.0% (122/271) | 33.4% (96/287) | 28.5% (80/281) | 30.7% (85/277) |
| Ironclad · Juggling | 11.1% (1571/14151) | 19.1% (37/194) | 17.9% (50/280) | 8.8% (24/272) | 7.6% (21/276) | 9.4% (26/278) |
| Ironclad · Stoke | 49.7% (2782/5602) | 16.1% (5/31) | 26.2% (16/61) | 33.8% (23/68) | 30.3% (20/66) | 27.4% (17/62) |
| Ironclad · Thrash | 39.7% (2213/5572) | 15.6% (5/32) | 25.4% (15/59) | 39.3% (24/61) | 39.7% (25/63) | 31.1% (19/61) |
| Ironclad · Skip | — | 23.8% (1547/6497) | 12.3% (1096/8888) | 12.3% (1089/8827) | 12.7% (1118/8777) | 12.4% (1112/8988) |
| Silent · Acrobatics | 45.0% (4977/11060) | 37.2% (71/191) | 33.0% (73/221) | 24.1% (56/232) | 20.9% (47/225) | 26.9% (59/219) |
| Silent · Adrenaline | 76.0% (3707/4877) | 15.4% (4/26) | 45.2% (19/42) | 48.7% (19/39) | 48.6% (18/37) | 59.5% (25/42) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 33.3% (7/21) | 47.7% (21/44) | 11.4% (5/44) | 15.9% (7/44) | 18.2% (8/44) |
| Silent · Envenom | 28.1% (1372/4886) | 37.9% (11/29) | 28.6% (12/42) | 20.8% (10/48) | 17.4% (8/46) | 13.6% (6/44) |
| Silent · Grand Finale | 3.7% (183/4907) | 16.0% (4/25) | 25.0% (10/40) | 34.9% (15/43) | 37.8% (14/37) | 45.2% (19/42) |
| Silent · Master Planner | 15.2% (736/4847) | 18.5% (5/27) | 20.0% (8/40) | 8.9% (4/45) | 7.1% (3/42) | 9.5% (4/42) |
| Silent · Prepared | 37.7% (12205/32390) | 32.6% (159/488) | 48.9% (308/630) | 36.2% (239/661) | 34.8% (227/653) | 43.1% (273/634) |
| Silent · Skip | — | 23.4% (1400/5992) | 12.5% (932/7432) | 13.0% (984/7594) | 13.2% (993/7515) | 12.8% (967/7537) |

## Reproducibility

The [report](spirejoy/GRAPH142.md) includes [winning runs and replay checks](spirejoy/GRAPH142_WINS.md), input provenance, diagnostics and commands. Reproduction requires the local simulation runner, archived self-play data, locally derived game resources and self-trained checkpoints. Code and aggregate tables are public. The live game assistant remains unchanged.
