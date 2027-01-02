# SpireJoy · Scratch 144

**An offline two-tower policy trained from a random origin.** On 1,000 new A10 openings per hero, the primary model cleared Act 1 in 268 Ironclad and 122 Silent games. It cleared Act 2 in 16 and 3 games. Neither hero finished a run. The proxy joy share among wins is undefined. The checkpoint is for research only.

[Chinese report](spirejoy/GRAPH144.md) · [Protocol](spirejoy/GRAPH144_PLAN.md) · [Training](spirejoy/g144_train.py) · [Results](spirejoy/results/graph144.json) · [Decision audit](spirejoy/results/graph144-audit.json)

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
 [Both blocks beat every modal action by > .05] → mix in 70% on supported actions
                  ├─ revised draft target   → KL to build policy       × .50
                  └─ revised combat → KL to policy with full search    × .25
 [Initial combat distribution]     → KL to raw combat policy  × .025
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

The [initial target](spirejoy/g134_target.py) limits the full distribution shift to 0.12 in total variation. To correct for changes that would arise even under mismatched outcomes, the [draft trainer](spirejoy/g139_train.py) rotates returns across the offered cards and computes the conditional distribution for each rotation. It subtracts their mean from the observed conditional target and adds this residual to the starting conditional policy. A common scale keeps each result nonnegative and within 0.12 TV of the starting conditional probabilities. The rotation correction preserves the pre-correction take probability. This second bound applies only within cards. A [second step](spirejoy/g144_targets.py) compares each option to the highest return among the starting policy’s modal actions in each of two groups. If the smaller advantage exceeds 0.05, the option qualifies. When any qualify, mix 30% of the previous target with 70% distributed among qualifying actions in proportion to this minimum advantage. All actions, including skip, are eligible. Otherwise keep the existing target unchanged. The 256 updates fit fixed targets and retain the initial combat policy when search is removed. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L_0=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_{C+search})
+0.025 D_{\rm KL}(p_0\Vert\pi_C).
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

Combat KL uses the original recorded search offset during fitting. Deployment in the offline runner uses $b^*$ for plays and $0.25b^*$ for follow-up choices. The independent reward model reads realized events only.

## Paired A10 evaluation

Four blocks of 250 independent openings per hero are shared by all policies. A joy win requires a full victory and a run score of at least 0.70. A dash means no wins. The rule score has no human calibration. Mean J includes losses.

| Policy | Distribution target | Combat retention weight | Graph |
| --- | --- | --- | --- |
| joint | Relaxed | 0.025 | Both paths |
| wide | Relaxed | 0.25 | Both paths |
| weak | Anchored | 0.025 | Both paths |
| parent | Anchored | 0.25 | Both paths |
| input | Relaxed | 0.025 | Input only |
| bare | Relaxed | 0.025 | Disabled |

The two earlier recipe references are binary (full victory only) and practice (joy pretraining followed by joint rewards). They have different effective update counts. The four fitted configurations share exactly the same input data, starting parameters, menu schedule and evaluation search.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 329 | 85 | 9 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1912 |
| Ironclad | practice | 441 | 157 | 24 | 6 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2277 |
| Ironclad | parent | 628 | 252 | 61 | 11 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2643 |
| Ironclad | wide | 610 | 251 | 71 | 11 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2535 |
| Ironclad | weak | 633 | 243 | 60 | 17 | 8 | 0/1,000 | 0.0% | — | 0.0% | 0.2650 |
| Ironclad | joint | 621 | 268 | 71 | 16 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2576 |
| Ironclad | input | 626 | 233 | 47 | 10 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2491 |
| Ironclad | bare | 622 | 249 | 56 | 8 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2534 |
| Silent | binary | 254 | 42 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2186 |
| Silent | practice | 330 | 69 | 4 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2771 |
| Silent | parent | 489 | 145 | 25 | 3 | 2 | 1/1,000 | 0.1% | 0.0% | 0.0% | 0.2950 |
| Silent | wide | 479 | 150 | 12 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2835 |
| Silent | weak | 494 | 149 | 27 | 5 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2939 |
| Silent | joint | 486 | 122 | 18 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2830 |
| Silent | input | 487 | 135 | 18 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2788 |
| Silent | bare | 481 | 131 | 17 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2814 |

Averaged over the two retention settings, relaxing the label lowered mean J by 0.00912 for Ironclad and 0.01126 for Silent. Both paired bootstrap intervals exclude zero. The reference Silent win scored 0.572, below the acceptance threshold. Each setting has a single training run.

## Did the policy learn the new target?

On 195 combat menus, two independent blocks favored an alternative over the initial top action. The new target places a supported alternative first on 179 of them. The refitted network does so 51 times in isolation and only five times when the recorded training search scores are added. The [fit audit](spirejoy/results/graph144-transfer.json) measures in-sample transfer. It uses the original training offsets. The table reports counts of top choices and the mean probability mass on the set of supported alternatives.

| Menu | N | Target-1 | Parent-1 | Joint-1 | Parent-raw | Joint-raw | Target-mass | Parent-mass | Joint-mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad/draft | 97 | 97 | 7 | 13 | — | — | 77.61% | 20.87% | 27.42% |
| Ironclad/play | 71 | 64 | 1 | 2 | 11 | 20 | 74.18% | 2.39% | 3.24% |
| Ironclad/prompt | 30 | 28 | 1 | 1 | 12 | 12 | 74.40% | 5.20% | 6.40% |
| Silent/draft | 73 | 73 | 4 | 8 | — | — | 78.72% | 23.37% | 27.43% |
| Silent/play | 56 | 51 | 0 | 1 | 4 | 9 | 74.11% | 2.98% | 5.24% |
| Silent/prompt | 38 | 36 | 0 | 0 | 7 | 10 | 73.73% | 0.90% | 1.74% |

On 645 held combat menus, applying the evaluation search erased 72 of 86 differences between network preferences. It introduced 14 differences on previously agreeing menus. The 72 suppressed alternatives include 24 with better and 25 with worse matched mean returns. The rest tie. This evidence does not establish that removing search improves performance. A [split-stream test](spirejoy/results/graph144-suffix.json) compares 344 legal actions on 64 additional diagnostic roots from the same historical panel. Four streams select options for each continuation method and another four test them under a common policy.

## Knowledge and realized builds

Ablating both graph pathways at the same observed menus changes the top choice in 17.5% of Ironclad and 14.9% of Silent drafts. Use the paired full games above to check direction of impact. A changed decision alone does not establish an improvement.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 9048 | 17.5% (1586/9048) | 13.2% (1191/9048) | 26.1% (2363/9048) | 9.165% | +1.182% | 1.187% | 19 |
| Ironclad | signal | 6130 | 25.9% (1586/6130) | 19.4% (1191/6130) | 38.5% (2363/6130) | 13.527% | +1.748% | 1.755% | 19 |
| Ironclad | no_signal | 2918 | 0.0% (0/2918) | 0.0% (0/2918) | 0.0% (0/2918) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7562 | 14.7% (1110/7562) | 12.5% (943/7562) | 23.6% (1782/7562) | 8.873% | +0.933% | 0.938% | 8 |
| Ironclad | act2 | 1403 | 32.6% (457/1403) | 17.4% (244/1403) | 39.8% (558/1403) | 10.825% | +2.431% | 2.435% | 11 |
| Ironclad | act3 | 83 | 22.9% (19/83) | 4.8% (4/83) | 27.7% (23/83) | 7.692% | +2.622% | 2.622% | 0 |
| Silent | all | 7420 | 14.9% (1108/7420) | 10.2% (759/7420) | 21.7% (1607/7420) | 6.457% | +0.712% | 0.712% | 24 |
| Silent | signal | 3891 | 28.5% (1108/3891) | 19.5% (759/3891) | 41.3% (1607/3891) | 12.313% | +1.365% | 1.365% | 24 |
| Silent | no_signal | 3529 | 0.0% (0/3529) | 0.0% (0/3529) | 0.0% (0/3529) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6854 | 13.4% (921/6854) | 9.7% (662/6854) | 19.9% (1365/6854) | 6.191% | +0.639% | 0.639% | 19 |
| Silent | act2 | 551 | 33.4% (184/551) | 17.4% (96/551) | 42.8% (236/551) | 9.640% | +1.591% | 1.591% | 5 |
| Silent | act3 | 15 | 20.0% (3/15) | 6.7% (1/15) | 40.0% (6/15) | 10.890% | +1.836% | 1.836% | 0 |

For Ironclad the audit follows active exhaust and productive reuse after a redraw. For Silent it follows discard, renewed draw of at least two cards, manual play and realized damage. Counts are runs with consecutive qualifying clears. These diagnostics cover a subset of possible strategies.

| Hero | Arm | Any-pair | Within-act | Three-in-act | Within-act-including-elite-or-boss |
| --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 93 | 90 | 32 | 36 |
| Ironclad | practice | 109 | 107 | 39 | 62 |
| Ironclad | parent | 107 | 104 | 25 | 56 |
| Ironclad | wide | 101 | 91 | 23 | 53 |
| Ironclad | weak | 113 | 106 | 22 | 51 |
| Ironclad | joint | 106 | 97 | 20 | 61 |
| Ironclad | input | 104 | 101 | 33 | 62 |
| Ironclad | bare | 114 | 108 | 26 | 73 |
| Silent | binary | 32 | 32 | 13 | 13 |
| Silent | practice | 63 | 62 | 22 | 29 |
| Silent | parent | 77 | 76 | 36 | 31 |
| Silent | wide | 67 | 66 | 22 | 30 |
| Silent | weak | 82 | 82 | 39 | 37 |
| Silent | joint | 75 | 73 | 26 | 33 |
| Silent | input | 55 | 55 | 20 | 26 |
| Silent | bare | 69 | 68 | 23 | 34 |

In [one recorded Silent game](spirejoy/results/graph144-receipt.json), two marked cards triggered after discard. One produced block that actually absorbed damage. In 24 new continuations from the same draft with the same starting action, seven had a marked auto-play and none reproduced two in the same fight. This diagnostic is separate from fitting and from the main evaluation.

## Reward card selection

[Community reference](spirejoy/V8_FORK_RESULTS.md) uses v0.111.0 A10 counts. Each denominator is the number of reward menus offering that card. Skip uses all menus. Player choices never supply training examples.

| Reward menu | Community | binary | parent | weak | joint | bare |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 35.9% (69/192) | 32.0% (87/272) | 29.4% (80/272) | 18.1% (47/259) | 23.8% (62/261) |
| Ironclad · Juggling | 11.1% (1571/14151) | 22.1% (47/213) | 6.7% (17/252) | 4.3% (11/256) | 11.3% (30/266) | 9.4% (26/277) |
| Ironclad · Stoke | 49.7% (2782/5602) | 28.6% (6/21) | 18.8% (9/48) | 18.2% (8/44) | 16.4% (9/55) | 26.8% (15/56) |
| Ironclad · Thrash | 39.7% (2213/5572) | 17.1% (6/35) | 28.3% (17/60) | 27.3% (15/55) | 30.0% (21/70) | 33.3% (27/81) |
| Ironclad · Skip | — | 23.6% (1561/6616) | 10.8% (953/8824) | 11.1% (980/8847) | 13.0% (1172/9048) | 11.8% (1042/8844) |
| Silent · Acrobatics | 45.0% (4977/11060) | 38.6% (64/166) | 19.5% (41/210) | 20.6% (46/223) | 14.2% (29/204) | 15.7% (30/191) |
| Silent · Adrenaline | 76.0% (3707/4877) | 31.6% (6/19) | 59.5% (22/37) | 58.1% (18/31) | 62.8% (27/43) | 65.9% (27/41) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 44.4% (8/18) | 15.8% (6/38) | 15.4% (6/39) | 13.5% (5/37) | 12.8% (5/39) |
| Silent · Envenom | 28.1% (1372/4886) | 48.0% (12/25) | 17.1% (7/41) | 19.5% (8/41) | 10.8% (4/37) | 11.6% (5/43) |
| Silent · Grand Finale | 3.7% (183/4907) | 23.1% (6/26) | 37.8% (14/37) | 36.6% (15/41) | 50.0% (21/42) | 43.5% (20/46) |
| Silent · Master Planner | 15.2% (736/4847) | 14.3% (2/14) | 2.9% (1/34) | 3.2% (1/31) | 5.0% (1/20) | 5.0% (1/20) |
| Silent · Prepared | 37.7% (12205/32390) | 33.7% (195/579) | 44.5% (305/686) | 42.7% (301/705) | 34.9% (238/681) | 30.4% (211/695) |
| Silent · Skip | — | 23.8% (1449/6077) | 12.5% (948/7600) | 12.3% (945/7666) | 14.5% (1074/7420) | 13.6% (1011/7435) |

## Reproduction

The [report](spirejoy/GRAPH144.md) lists commands and local requirements. The public repository contains source and aggregate results. Training requires the local simulator, random-origin checkpoints, fork archives and game-derived inputs. The offline release tool verifies a replay for every policy and hero. It does not change the game advisor.
