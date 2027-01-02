# SpireJoy · Scratch 141

**Research checkpoint for offline play.** On 1,000 starts per hero, the primary policy cleared Act 1 in 240 Ironclad runs and 124 Silent runs. Nine and one cleared Act 2, respectively. None of the seven configurations won a full run. The share of enjoyable wins is undefined. The live assistant is unchanged.

[Full report in Chinese](spirejoy/GRAPH141.md) · [Experiment design](spirejoy/GRAPH141_PLAN.md) · [Results](spirejoy/results/graph141.json) · [Training code](spirejoy/g141_train.py) · [Action audit](spirejoy/results/graph141-audit.json)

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
 [Four returns for each option] → two disjoint pairs of streams
       Both gaps > .05  ──┬─ draft log scores after graph  → ranking × .10
                          └─ combat scores before search   → ranking × .25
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

## Paired A10 evaluation

**Joint** is the preselected model. Control uses the base objective, build changes the draft tower, combat changes the combat tower, and joint changes both. Binary uses win-only training. Practice uses two stages. Guard is the common starting checkpoint for both fits. These three earlier references have different training or search settings. Each row uses four batches of 250 matched starts. Joy requires a full victory and a trajectory score of at least 0.70. Mean J includes losses. The score is a rule proxy. No subjective success rate can be inferred.

| Hero | Policy | Boss1 | Act1 | Boss2 | Act2 | Boss3 | Wins | Rate | Joy/win | Joy/run | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 294 | 77 | 9 | 2 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.1876 |
| Ironclad | practice | 462 | 165 | 31 | 7 | 4 | 0/1,000 | 0.0% | — | 0.0% | 0.2368 |
| Ironclad | guard | 558 | 236 | 51 | 12 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2515 |
| Ironclad | control | 586 | 258 | 53 | 4 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2556 |
| Ironclad | combat | 585 | 255 | 54 | 9 | 3 | 0/1,000 | 0.0% | — | 0.0% | 0.2556 |
| Ironclad | build | 583 | 252 | 51 | 6 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2534 |
| Ironclad | joint | 567 | 240 | 51 | 9 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2521 |
| Silent | binary | 220 | 46 | 3 | 0 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2184 |
| Silent | practice | 315 | 62 | 6 | 2 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2788 |
| Silent | guard | 466 | 149 | 15 | 1 | 1 | 0/1,000 | 0.0% | — | 0.0% | 0.2896 |
| Silent | control | 453 | 124 | 8 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2908 |
| Silent | combat | 472 | 127 | 12 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2907 |
| Silent | build | 464 | 137 | 9 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2917 |
| Silent | joint | 465 | 124 | 10 | 1 | 0 | 0/1,000 | 0.0% | — | 0.0% | 0.2908 |

## Repeated outcomes

A qualifying Ironclad fight requires active exhaust, redraw and another productive play of the same original card. Silent requires a discard followed by at least two draws and a manual play linked to output in that turn. Counts are runs containing consecutive qualifying wins. Any-pair allows an act boundary.

| Hero | Arm | Any-pair | Within-act | Three-in-act | Within-act-including-elite-or-boss |
| --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 108 | 108 | 22 | 40 |
| Ironclad | practice | 115 | 110 | 36 | 61 |
| Ironclad | guard | 144 | 135 | 49 | 73 |
| Ironclad | control | 131 | 128 | 44 | 73 |
| Ironclad | combat | 144 | 137 | 46 | 86 |
| Ironclad | build | 133 | 131 | 42 | 75 |
| Ironclad | joint | 142 | 138 | 45 | 82 |
| Silent | binary | 33 | 32 | 13 | 14 |
| Silent | practice | 58 | 57 | 22 | 28 |
| Silent | guard | 73 | 73 | 27 | 38 |
| Silent | control | 69 | 66 | 29 | 33 |
| Silent | combat | 68 | 66 | 28 | 34 |
| Silent | build | 77 | 75 | 32 | 36 |
| Silent | joint | 65 | 63 | 29 | 32 |

## Graph use

For each draft, the [decision audit](spirejoy/results/graph141-natural.json) holds the state fixed and switches off individual graph paths. Input-off removes the learned projection. Ranking-off removes the fixed bias. Skip changes measure the full policy minus the policy without the learned input. A changed top action establishes influence at that state. It does not measure the effect of retraining without a graph.

| Hero | Subset | Menus | Both-off | Input-off | Ranking-off | Input-TV | Skip-change | Absolute-change | Take-skip-flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | all | 8451 | 33.9% (2869/8451) | 2.0% (171/8451) | 38.1% (3224/8451) | 2.047% | +0.313% | 0.357% | 0 |
| Ironclad | signal | 5652 | 50.8% (2869/5652) | 3.0% (171/5652) | 57.0% (3224/5652) | 3.061% | +0.468% | 0.535% | 0 |
| Ironclad | no_signal | 2799 | 0.0% (0/2799) | 0.0% (0/2799) | 0.0% (0/2799) | 0.000% | +0.000% | 0.000% | 0 |
| Ironclad | act1 | 7266 | 31.3% (2274/7266) | 1.7% (124/7266) | 35.2% (2558/7266) | 1.848% | +0.241% | 0.285% | 0 |
| Ironclad | act2 | 1140 | 49.7% (567/1140) | 3.6% (41/1140) | 56.0% (638/1140) | 3.190% | +0.724% | 0.776% | 0 |
| Ironclad | act3 | 45 | 62.2% (28/45) | 13.3% (6/45) | 62.2% (28/45) | 5.249% | +1.367% | 1.367% | 0 |
| Silent | all | 7157 | 30.3% (2166/7157) | 1.4% (99/7157) | 33.5% (2401/7157) | 1.561% | +0.229% | 0.234% | 0 |
| Silent | signal | 3810 | 56.9% (2166/3810) | 2.6% (99/3810) | 63.0% (2401/3810) | 2.933% | +0.431% | 0.442% | 0 |
| Silent | no_signal | 3347 | 0.0% (0/3347) | 0.0% (0/3347) | 0.0% (0/3347) | 0.000% | +0.000% | 0.000% | 0 |
| Silent | act1 | 6668 | 28.8% (1920/6668) | 1.3% (84/6668) | 31.7% (2115/6668) | 1.479% | +0.195% | 0.201% | 0 |
| Silent | act2 | 486 | 50.2% (244/486) | 3.1% (15/486) | 58.2% (283/486) | 2.680% | +0.686% | 0.688% | 0 |
| Silent | act3 | 3 | 66.7% (2/3) | 0.0% (0/3) | 100.0% (3/3) | 3.225% | +1.228% | 1.228% | 0 |

## Reward-card distribution

[Community counts](spirejoy/V8_FORK_RESULTS.md) are an external A10 reference for the simulator version. The denominator is the number of reward menus offering the card, or all reward menus for skip. Policies can reach different offers. Sparse cells are descriptive.

| Reward menu | Community | binary | practice | guard | control | joint |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Bloodletting | 57.3% (7557/13184) | 36.2% (72/199) | 53.3% (130/244) | 43.4% (121/279) | 44.0% (121/275) | 43.4% (119/274) |
| Ironclad · Juggling | 11.1% (1571/14151) | 20.2% (39/193) | 20.7% (49/237) | 16.0% (38/238) | 19.4% (49/252) | 12.1% (30/247) |
| Ironclad · Stoke | 49.7% (2782/5602) | 16.0% (4/25) | 24.4% (11/45) | 17.3% (9/52) | 21.7% (13/60) | 35.1% (20/57) |
| Ironclad · Thrash | 39.7% (2213/5572) | 10.7% (3/28) | 30.2% (13/43) | 25.0% (13/52) | 25.0% (13/52) | 21.2% (11/52) |
| Ironclad · Skip | — | 23.8% (1536/6455) | 8.4% (650/7766) | 11.8% (993/8420) | 12.8% (1099/8588) | 12.1% (1022/8451) |
| Silent · Acrobatics | 45.0% (4977/11060) | 37.9% (64/169) | 51.6% (111/215) | 41.1% (90/219) | 36.3% (78/215) | 38.1% (80/210) |
| Silent · Adrenaline | 76.0% (3707/4877) | 23.5% (4/17) | 40.9% (9/22) | 43.2% (16/37) | 62.1% (18/29) | 56.8% (21/37) |
| Silent · Corrosive Wave | 13.0% (617/4748) | 55.0% (11/20) | 57.7% (15/26) | 30.2% (13/43) | 36.0% (9/25) | 28.1% (9/32) |
| Silent · Envenom | 28.1% (1372/4886) | 55.6% (10/18) | 44.0% (11/25) | 42.9% (15/35) | 50.0% (17/34) | 38.7% (12/31) |
| Silent · Grand Finale | 3.7% (183/4907) | 7.7% (1/13) | 9.1% (2/22) | 25.8% (8/31) | 14.8% (4/27) | 21.2% (7/33) |
| Silent · Master Planner | 15.2% (736/4847) | 10.0% (2/20) | 42.9% (9/21) | 21.2% (11/52) | 16.2% (6/37) | 13.2% (5/38) |
| Silent · Prepared | 37.7% (12205/32390) | 31.3% (163/520) | 61.7% (357/579) | 45.2% (304/672) | 48.1% (294/611) | 44.2% (275/622) |
| Silent · Skip | — | 23.3% (1397/5989) | 6.2% (404/6514) | 12.7% (936/7354) | 13.3% (951/7168) | 11.9% (853/7157) |

## Matched follow-up tests

At [119 held-out decisions](spirejoy/results/graph141-recheck.json), two groups of simulations agreed that another option beat the starting favorite. Eight additional policy streams per legal option provided 4,544 continuations. Of 52 draft alternatives, 26 retained an average advantage greater than 0.05. Among 40 play alternatives, 11 did. These tests hold game conditions fixed. The continuation policy is the common starting model.

The [graph ablation](spirejoy/results/graph141-graphcheck.json) compares top actions on the same 52 disputed drafts. Bare removes both graph paths. Input keeps the learned projection alone. Mute retains only the fixed ranking. Louder multiplies the projection by four. Mismatch shifts inputs between offered cards. Joint uses both paths. Differences are first minus second, with paired bootstrap intervals across 49 opening identifiers. Battle and act differences are percentage points.

| Hero | Contrast | Menus | Flips | Return-delta | Battle-pp | Act-pp |
| --- | --- | --- | --- | --- | --- | --- |
| all | input-bare | 52 | 3 | +0.00422 [-0.00274, +0.01630] | +0.89 [-0.89, +3.83] | +0.00 [+0.00, +0.00] |
| all | joint-bare | 52 | 26 | -0.02880 [-0.05708, -0.00845] | -4.46 [-8.29, -1.53] | -2.68 [-6.38, -0.13] |
| all | joint-input | 52 | 29 | -0.03303 [-0.06259, -0.00982] | -5.36 [-9.82, -1.53] | -2.68 [-6.38, -0.13] |
| all | joint-mismatch | 52 | 1 | -0.00109 [-0.00326, +0.00000] | +0.00 [+0.00, +0.00] | -0.51 [-1.53, +0.00] |
| all | joint-mute | 52 | 1 | -0.00109 [-0.00326, +0.00000] | +0.00 [+0.00, +0.00] | -0.51 [-1.53, +0.00] |
| all | louder-joint | 52 | 0 | +0.00000 [+0.00000, +0.00000] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| all | mute-bare | 52 | 27 | -0.02771 [-0.05544, -0.00710] | -4.46 [-8.29, -1.53] | -2.17 [-6.00, +0.77] |

Removing the fixed ranking while retaining the learned input changed 29 first choices and increased mean return by 0.033. Scaling the learned input changed zero first choices on this subset. The subset was explicitly selected for errors by a policy that already uses fixed ranking. This does not estimate the effect of disabling the graph in normal play.

The primary Silent policy took Master Planner on five of 38 offers. In those five runs, it played the card in two and produced a verified marked auto-play in one. None had two verified triggers in the same fight. The observed counts provide little evidence for reliable execution.

## Reproducibility

The [report](spirejoy/GRAPH141.md) links the matched outcomes, per-action audits and reproduction commands. Full simulation requires the local research runner, archived self-play data and the user's game-derived resources. The public tables contain aggregate results. The game assistant is unchanged.
