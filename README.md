# SpireJoy · Scratch 145

**Training the combat network directly did not improve full-run performance.** The primary model won zero of 1,000 new A10 games per hero. It cleared Act 1 in 262 Ironclad and 123 Silent games, and Act 2 in 11 and 3. The checkpoint is for research. No game advisor is installed or modified by these scripts.

[Chinese report](spirejoy/GRAPH145.md) · [Protocol](spirejoy/GRAPH145_PLAN.md) · [Training](spirejoy/g145_train.py) · [Results](spirejoy/results/graph145.json) · [Decision audit](spirejoy/results/graph145-audit.json)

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
                  └─ revised combat → KL to raw combat policy          × .25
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

The [initial target](spirejoy/g134_target.py) limits the full distribution shift to 0.12 in total variation. To correct for changes that would arise even under mismatched outcomes, the [draft trainer](spirejoy/g139_train.py) rotates returns across the offered cards and computes the conditional distribution for each rotation. It subtracts their mean from the observed conditional target and adds this residual to the starting conditional policy. A common scale keeps each result nonnegative and within 0.12 TV of the starting conditional probabilities. The rotation correction preserves the pre-correction take probability. This second bound applies only within cards. A [second step](spirejoy/g144_targets.py) compares each option to the highest return among the starting policy’s modal actions in each of two groups. If the smaller advantage exceeds 0.05, the option qualifies. When any qualify, mix 30% of the previous target with 70% distributed among qualifying actions in proportion to this minimum advantage. All actions, including skip, are eligible. Otherwise keep the existing target unchanged. The main combat loss fits the score before search. The fixed target remains anchored to a search-assisted policy, and the retention term uses its network-only distribution. The objective contains no reward for following the graph, a named card, skipping, deck size or remaining HP.

$$
\mathcal L_0=0.50 D_{\rm KL}(T_B\Vert\pi_B)
+0.25 D_{\rm KL}(T_C\Vert\pi_C)
+0.025 D_{\rm KL}(p_0\Vert\pi_C).
$$

The [pairwise loss](spirejoy/g141_rank.py) uses a menu only when at least one ordered pair has an advantage greater than 0.05 in both disjoint groups of four streams for draft or two streams for combat. It averages terms within each menu and counts empty menus as zero. The build score includes the graph and temperature. The combat score excludes search and temperature. This allows a rarely sampled action to receive a gradient based on its own simulated outcomes.

$$
\ell(z,x)=\frac{\sum_{(a,b)\in D_x}\log(1+\exp(1-z_a+z_b))}{\max(1,|D_x|)}
$$

$$
\mathcal L=\mathcal L_0+0.10\,\mathbb E_B\ell(z_B,x)+0.25\,\mathbb E_C\ell(u,x).
$$

The fit uses 1,061 draft, 1,061 play and 922 follow-up menus. The base set contributes 55,076 continuations with five complete wins. The additional 17,072 draft branches include two wins. These 72,148 continuations share starting states within menus.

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

The policy uses $u$ before search during fitting. At inference it uses $\mathrm{softmax}((u+\alpha b^*)/.30)$ for play and $\mathrm{softmax}((u+.25\alpha b^*)/.30)$ for follow-up decisions. The graph and rule scorer are unchanged across this comparison.

## Paired A10 evaluation

Four blocks of 250 new openings per hero. The primary model **joint** and the matched control **parent** use full search. Parent includes the logged search term in the student distribution during fitting. Zero, half and high multiply the inference term by 0, 0.5 and 1.5 respectively. The old prefix applies the same multiplier to the control. Each fitted pair has identical build weights. Binary and practice are earlier random-origin references with different effective update counts. A dash marks a zero denominator.


| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 308 | 84 | 9 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1889 |
| Ironclad | practice | 429 | 158 | 30 | 10 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2252 |
| Ironclad | oldzero | 316 | 60 | 4 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2085 |
| Ironclad | zero | 242 | 40 | 1 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1982 |
| Ironclad | oldhalf | 626 | 245 | 58 | 13 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2558 |
| Ironclad | half | 601 | 229 | 55 | 7 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2492 |
| Ironclad | parent | 631 | 255 | 68 | 19 | 6 | 0/1,000 | 0.0% | — | 0.0% | 0.2571 |
| Ironclad | joint | 613 | 262 | 57 | 11 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2513 |
| Ironclad | oldhigh | 619 | 278 | 60 | 12 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2573 |
| Ironclad | high | 618 | 230 | 54 | 9 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2509 |
| Silent | binary | 229 | 52 | 4 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2140 |
| Silent | practice | 306 | 77 | 2 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2772 |
| Silent | oldzero | 240 | 32 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2528 |
| Silent | zero | 157 | 6 | 0 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2345 |
| Silent | oldhalf | 515 | 146 | 17 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2884 |
| Silent | half | 495 | 122 | 14 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2843 |
| Silent | parent | 511 | 127 | 14 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2854 |
| Silent | joint | 484 | 123 | 14 | 3 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2822 |
| Silent | oldhigh | 501 | 144 | 18 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2852 |
| Silent | high | 495 | 121 | 14 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2840 |


A proxy joy win requires a complete victory and mean battle score at least 0.70. Scores include losses in Mean-J. No human preference estimate is available.

## Combat and build diagnostics

The [training schedule audit](spirejoy/results/graph145-pressure.json) found 195 combat menus with a stable alternative to the old top action. Only 160 appeared in the 256 batches. The primary bare tower ranked a qualifying alternative first in 35 of the 195 menus. The control did so in 51. Reintroducing the historical search offset for this diagnostic gave 6 and 4. The main evaluation uses the projected offset described above.

We tested every legal action at the 72 held-out menus where the two full-search policies disagreed. The [2,984 continuations](spirejoy/results/graph145-suffix.json) used four paired streams with each policy. Changing both the first move and the continuation policy shifted the mean return by +0.0036 with a paired 95% interval of [−0.0253, +0.0366]. This is conditional on disagreement. It does not estimate a change in win rate.


| Hero | Arm | Any-pair | Within-act | Three-in-act | Within-act-including-elite-or-boss |
| --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 96 | 95 | 30 | 42 |
| Ironclad | practice | 93 | 91 | 35 | 40 |
| Ironclad | parent | 98 | 90 | 24 | 58 |
| Ironclad | joint | 107 | 104 | 22 | 63 |
| Ironclad | oldhalf | 101 | 96 | 27 | 60 |
| Ironclad | half | 114 | 109 | 27 | 65 |
| Ironclad | oldzero | 81 | 81 | 20 | 38 |
| Ironclad | zero | 63 | 60 | 16 | 20 |
| Ironclad | oldhigh | 100 | 92 | 23 | 63 |
| Ironclad | high | 105 | 98 | 23 | 63 |
| Silent | binary | 24 | 24 | 7 | 10 |
| Silent | practice | 45 | 45 | 14 | 21 |
| Silent | parent | 55 | 55 | 23 | 26 |
| Silent | joint | 47 | 46 | 28 | 22 |
| Silent | oldhalf | 60 | 59 | 27 | 33 |
| Silent | half | 57 | 54 | 21 | 33 |
| Silent | oldzero | 48 | 47 | 25 | 15 |
| Silent | zero | 37 | 37 | 19 | 12 |
| Silent | oldhigh | 45 | 45 | 17 | 25 |
| Silent | high | 48 | 47 | 13 | 21 |


Here a pair means consecutive battle wins with witnessed resource reuse, tracked separately as Ironclad exhaustion and redraw or Silent renewal. The [matched draft analysis](spirejoy/results/graph145-mix.json) distinguishes changes in offers, action scores and sampled choices.

## Card picks

The [community reference](spirejoy/V8_FORK_RESULTS.md) uses v0.111.0 A10 reward menus. Rates are conditional on the card appearing, with all menus as the denominator for skips. Human picks were excluded from training.


| Reward menu | Community | binary | parent | joint |
| --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 34.2% (68/199) | 27.4% (71/259) | 24.4% (60/246) |
| Ironclad · Juggling | 11.1% (1571/14151) | 24.2% (47/194) | 5.8% (15/260) | 5.8% (14/240) |
| Ironclad · Stoke | 49.7% (2782/5602) | 27.6% (8/29) | 14.5% (8/55) | 22.0% (11/50) |
| Ironclad · Thrash | 39.7% (2213/5572) | 11.1% (3/27) | 36.5% (19/52) | 41.2% (28/68) |
| Ironclad · Skip | — | 23.1% (1511/6546) | 13.0% (1151/8857) | 13.2% (1152/8750) |
| Silent · Acrobatics | 45.0% (4977/11060) | 33.9% (64/189) | 19.0% (44/232) | 17.5% (36/206) |
| Silent · Adrenaline | 76.0% (3707/4877) | 27.3% (6/22) | 50.0% (15/30) | 64.9% (24/37) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 45.8% (11/24) | 14.6% (6/41) | 8.6% (3/35) |
| Silent · Envenom | 28.1% (1372/4886) | 37.5% (9/24) | 10.3% (4/39) | 12.5% (5/40) |
| Silent · Grand Finale | 3.7% (183/4907) | 20.0% (5/25) | 35.3% (12/34) | 53.1% (17/32) |
| Silent · Master Planner | 15.2% (736/4847) | 44.4% (8/18) | 9.7% (3/31) | 12.9% (4/31) |
| Silent · Prepared | 37.7% (12205/32390) | 31.5% (167/531) | 33.3% (225/676) | 34.4% (221/643) |
| Silent · Skip | — | 23.9% (1434/5991) | 15.0% (1113/7423) | 14.2% (1032/7286) |


## Reproduction

See the [local commands](spirejoy/GRAPH145.md#复核与运行). The public branch includes code, aggregate evidence and provenance. Reproducing the fit requires the local simulator, random-origin checkpoints, game-derived inputs and historical branch archives. The Apple Silicon archive stays local.
