# SpireJoy · Scratch 146

A random-initialized, self-trained policy for Ironclad and Silent with a directed knowledge graph and a separate rule-based reward model. The primary model recorded **zero full wins in 2,000 paired A10 starts**. This is a research checkpoint. The installed advisor is unchanged.

[Chinese report](spirejoy/GRAPH146.md) · [Protocol](spirejoy/GRAPH146_PLAN.md) · [Training](spirejoy/g146_train.py) · [Results](spirejoy/results/graph146.json) · [Decision audit](spirejoy/results/graph146-audit.json)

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
                  ├─ draft  → per-menu KL × normalized weight × .50
                  └─ combat → per-menu KL × normalized weight × .25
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
\mathcal L_0=0.50\,\mathbb E_B[w_iD_{\rm KL}(T_B\Vert\pi_B)]
+0.25\,\mathbb E_C[w_iD_{\rm KL}(T_C\Vert\pi_C)]
+0.025\,\mathbb E_C D_{\rm KL}(p_0\Vert\pi_C).
$$

The schedule covers every archived menu. It replaces repeat draws within each hero and decision family. A menu with at least one qualifying alternative gets a relative weight of four in the two target KL terms. Other menus get one. Divide these weights by their mean across the full 4,096 draws of each tower to get $w_i$. The retention and ranking terms keep their original weights.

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

The policy uses $u$ before search during fitting. At inference it uses $\mathrm{softmax}((u+\alpha b^*)/.30)$ for play and $\mathrm{softmax}((u+.25\alpha b^*)/.30)$ for follow-up decisions. We use $\alpha=1$ in the matched fits.


## Paired A10 evaluation

We evaluated eight policies on four disjoint blocks of 250 starts per hero. The four matched fits cross full schedule coverage and extra weight for menus with replicated advantages. Parent enables neither change, cover and weight enable one each, and joint enables both. Input disables the graph ranking offset for joint. Bare also disables its learned graph input. Binary and practice are early win-only and two-stage references. They differ in effective training budget and search. Boss columns count arrivals. Act columns count clears. A proxy win requires victory with mean J at least 0.70. The fraction among wins is undefined with no wins.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 324 | 89 | 16 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.1888 |
| Ironclad | practice | 452 | 170 | 38 | 14 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2303 |
| Ironclad | parent | 597 | 232 | 61 | 5 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2486 |
| Ironclad | cover | 595 | 231 | 59 | 13 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2488 |
| Ironclad | weight | 594 | 193 | 47 | 3 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2350 |
| Ironclad | joint | 600 | 192 | 43 | 5 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2351 |
| Ironclad | input | 578 | 184 | 41 | 7 | 2 | 0/1,000 | 0.0% | — | 0.0% | 0.2308 |
| Ironclad | bare | 590 | 214 | 49 | 12 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2403 |
| Silent | binary | 237 | 58 | 2 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2149 |
| Silent | practice | 302 | 66 | 8 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2767 |
| Silent | parent | 478 | 121 | 12 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2819 |
| Silent | cover | 499 | 134 | 16 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2857 |
| Silent | weight | 495 | 140 | 13 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2698 |
| Silent | joint | 497 | 136 | 14 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2692 |
| Silent | input | 460 | 122 | 16 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2616 |
| Silent | bare | 492 | 136 | 6 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2720 |


### Tower swap

We replayed 16 controls, then ran 4,000 additional starts crossing build and combat weights. 145 denotes the matched control and 146 the primary model. These additional configurations are exploratory.

| Hero | Build | Combat | Act1 | Act2 | Wins | Proxy-wins | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 145 | 145 | 232 | 5 | 0 | 0 | 0.2486 |
| Ironclad | 146 | 145 | 200 | 10 | 0 | 0 | 0.2346 |
| Ironclad | 145 | 146 | 233 | 13 | 0 | 0 | 0.2520 |
| Ironclad | 146 | 146 | 192 | 5 | 0 | 0 | 0.2351 |
| Silent | 145 | 145 | 121 | 1 | 0 | 0 | 0.2819 |
| Silent | 146 | 145 | 140 | 0 | 0 | 0 | 0.2668 |
| Silent | 145 | 146 | 134 | 2 | 0 | 0 | 0.2831 |
| Silent | 146 | 146 | 136 | 1 | 0 | 0 | 0.2692 |


### Draft and combat checks

The [transfer test](spirejoy/results/graph146-transfer.json) measures how often the top decision belongs to the qualifying set on the 365 qualifying training menus. Combat columns use a recorded search adjustment for this diagnostic. Raw columns exclude it.

| Menu | N | Target-1 | Parent-1 | Joint-1 | Parent-raw | Joint-raw | Target-mass | Parent-mass | Joint-mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad/draft | 97 | 97 | 13 | 31 | — | — | 77.61% | 27.42% | 34.02% |
| Ironclad/play | 71 | 64 | 3 | 4 | 10 | 15 | 74.18% | 4.70% | 4.96% |
| Ironclad/prompt | 30 | 28 | 1 | 1 | 12 | 12 | 74.40% | 5.32% | 5.73% |
| Silent/draft | 73 | 73 | 8 | 21 | — | — | 78.72% | 27.43% | 33.28% |
| Silent/play | 56 | 51 | 2 | 5 | 5 | 5 | 74.11% | 7.17% | 7.91% |
| Silent/prompt | 38 | 36 | 0 | 0 | 8 | 8 | 73.73% | 2.45% | 3.36% |


The [flow audit](spirejoy/results/graph146-flow.json) follows extra draws and spent refunds through a turn to useful damage or absorbed block. Co-occurrence can involve two different outcomes. Same-outcome requires a shared destination. The final column also requires a refund from discard autoplay. Each count is in runs. Unconfirmed paths provide no evidence either way. No part of this audit changed the training reward.

| Hero | Policy | Runs | Spent | Co-occur | Same-outcome | Multiple | Boss | Two-clears | Discard-funded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 1000 | 198 | 99 | 88 | 37 | 22 | 26 | 0 |
| Ironclad | parent | 1000 | 326 | 210 | 188 | 113 | 55 | 86 | 0 |
| Ironclad | cover | 1000 | 327 | 206 | 188 | 107 | 58 | 84 | 0 |
| Ironclad | weight | 1000 | 293 | 163 | 145 | 68 | 38 | 55 | 0 |
| Ironclad | joint | 1000 | 305 | 171 | 151 | 67 | 44 | 57 | 0 |
| Ironclad | input | 1000 | 283 | 149 | 136 | 56 | 40 | 44 | 0 |
| Ironclad | bare | 1000 | 321 | 194 | 173 | 91 | 60 | 72 | 0 |
| Silent | binary | 1000 | 90 | 40 | 31 | 11 | 1 | 7 | 6 |
| Silent | parent | 1000 | 117 | 71 | 59 | 30 | 10 | 24 | 13 |
| Silent | cover | 1000 | 113 | 75 | 68 | 35 | 11 | 28 | 14 |
| Silent | weight | 1000 | 112 | 64 | 59 | 25 | 14 | 16 | 7 |
| Silent | joint | 1000 | 105 | 62 | 58 | 25 | 19 | 14 | 8 |
| Silent | input | 1000 | 104 | 59 | 51 | 22 | 13 | 16 | 6 |
| Silent | bare | 1000 | 115 | 75 | 65 | 36 | 21 | 25 | 12 |


### Draft distribution

The [community sample](spirejoy/V8_FORK_RESULTS.md) uses v0.111.0 A10 card reward menus. The denominator counts offers for each card and all menus for skip. Differences in menu exposure can affect rates. The reference provides no labels for training.

| Reward menu | Community | binary | parent | cover | weight | joint | bare |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 32.4% (72/222) | 26.4% (69/261) | 25.0% (64/256) | 24.9% (70/281) | 24.7% (69/279) | 30.8% (81/263) |
| Ironclad · Juggling | 11.1% (1571/14151) | 24.1% (47/195) | 9.6% (26/271) | 11.1% (31/279) | 10.1% (27/268) | 8.8% (24/272) | 7.3% (20/273) |
| Ironclad · Stoke | 49.7% (2782/5602) | 14.8% (4/27) | 18.8% (12/64) | 15.0% (9/60) | 15.4% (6/39) | 15.6% (7/45) | 23.6% (13/55) |
| Ironclad · Thrash | 39.7% (2213/5572) | 11.8% (4/34) | 36.8% (21/57) | 36.5% (19/52) | 28.3% (13/46) | 28.9% (13/45) | 29.8% (14/47) |
| Ironclad · Skip | — | 24.4% (1620/6646) | 13.8% (1194/8679) | 13.7% (1199/8723) | 16.7% (1386/8313) | 17.3% (1436/8301) | 15.4% (1297/8444) |
| Silent · Acrobatics | 45.0% (4977/11060) | 35.0% (62/177) | 20.5% (44/215) | 21.7% (51/235) | 12.4% (27/218) | 14.0% (31/222) | 15.8% (35/221) |
| Silent · Adrenaline | 76.0% (3707/4877) | 36.0% (9/25) | 71.1% (27/38) | 65.0% (26/40) | 45.8% (22/48) | 52.2% (24/46) | 60.5% (26/43) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 20.8% (5/24) | 6.5% (2/31) | 7.3% (3/41) | 16.7% (6/36) | 15.0% (6/40) | 18.2% (8/44) |
| Silent · Envenom | 28.1% (1372/4886) | 33.3% (8/24) | 13.9% (5/36) | 9.1% (3/33) | 21.1% (8/38) | 12.2% (5/41) | 11.6% (5/43) |
| Silent · Grand Finale | 3.7% (183/4907) | 21.1% (4/19) | 17.2% (5/29) | 17.9% (5/28) | 33.3% (14/42) | 40.5% (17/42) | 51.3% (20/39) |
| Silent · Master Planner | 15.2% (736/4847) | 28.0% (7/25) | 5.1% (2/39) | 5.4% (2/37) | 12.8% (5/39) | 20.0% (8/40) | 12.8% (5/39) |
| Silent · Prepared | 37.7% (12205/32390) | 31.9% (182/570) | 33.2% (215/647) | 35.9% (238/663) | 21.5% (142/660) | 22.8% (153/671) | 24.9% (165/663) |
| Silent · Skip | — | 23.8% (1452/6096) | 13.9% (1026/7369) | 13.9% (1049/7543) | 17.9% (1332/7441) | 18.0% (1339/7456) | 16.2% (1196/7393) |


## Reproduction

See the [local commands](spirejoy/GRAPH146.md#复核与运行). The public branch includes code, aggregate evidence and provenance. Reproducing the fit requires the local simulator, random-origin checkpoints, game-derived inputs and historical branch archives. The Apple Silicon archive stays local.
