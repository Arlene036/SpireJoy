# SpireJoy · Scratch 103

A small two-tower Transformer learns combat and deck construction for the Ironclad and Silent in Slay the Spire 2. A directed graph adjusts the relative odds of the offered cards. A separate rule-based JoyRM reads combat events after the run ends.

**Research checkpoint.** With identical fine-tuning after pretraining, a joy-only start raised Act 1 clears from 98 to 155 per 1,000 Ironclad runs and from 43 to 61 per 1,000 Silent runs. Neither policy won a run. The extended Full actor cleared Act 1 on 205 and 83 starts, respectively, and also recorded zero wins. Its share of joyful wins among wins is undefined. The live advisor is unchanged.

On identical offers, removing graph advice changed the top choice in 33.3% of Ironclad decisions and 25.3% of Silent decisions. Quadrupling the graph weight provided no clear improvement in Act 1 clears. The graph can change individual picks without reliably improving a run.

A deterministic replay of both 24-batch extensions matched every batch log and both exported towers. On 64 matched Ironclad offers, the main optimizer reduced skip probability by 8.72 percentage points in Full. Combat distillation through shared parameters added back 3.99 points. In Control these changes were −7.52 and +10.00 points. This accounts for a 7.21-point gap along the observed training paths. It does not predict the outcome of retraining with frozen shared weights.


[Architecture, losses and evidence in Chinese](spirejoy/GRAPH103.md) · [Protocol](spirejoy/GRAPH103_PLAN.md) · [Results](spirejoy/results/graph103.json) · [Offer counts](spirejoy/results/graph103-choices.json) · [Scratch check](spirejoy/results/graph103-origin.json)

## Architecture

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
                   Shared Transformer block 1  ← combat transfer
                       ╱                           ╲
          Build Transformer block 2B       Combat Transformer block 2C
                       │                           │
                    RMSNorm                     RMSNorm
                       │                           │
         Score each legal build option     Score each legal combat action
               ╱             ╲                     │
        Take mass, skip    Rank cards        Search offset
              │            + graph bias            │
              │            softmax(T=.35)        softmax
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
                  Freeze this copy during joint updates on other decisions

 TRAINING     Paired self-play → joint PPO and legal-action ranking
              Draft forks → card ranking and relative value of stopping
              Assisted fight wins → teacher T=1.0 → full KL + play-only KL
              KL updates token encoder + block 1 + combat block and head
              Independent terminal JoyRM reads completed battle logs
~~~
~~~text
 TERMINAL JOYRM   [Battle 1] [Battle 2] ... [Battle N−1] [Battle N]
                       │          │              │            │
                  [B L F E]  [B L F E] ...  [B L F E]    [B L F E]
                       └────┬─────┘              └─────┬──────┘
                 Q(1,2) per-axis geometric means ... Q(N−1,N)
                            │                          │
             Mean across all battles       Best pair in final three
                       × 0.25                        × 0.75
                           ╰────────────┬────────────╯
                                 Training score
                   Add run win and divide by two in final extension
~~~


Each decision uses the available public game state. Card identities complement the numeric and static features. Repeated entries can be pooled. Graph bias changes conditional card rankings while preserving total take probability. The graph targets v0.115.0 and the simulator runs v0.111.0. Unmapped relationships receive no adjustment. A frozen copy of the build network handles map and rest-site decisions after separate self-play training.

## Learning objective

The policy starts from random weights. The original simulator, feature schema, public content tables and tactical search are reused. Training uses no author checkpoint, human actions or human ratings. No reward term reads card names, graph agreement, remaining health, deck length or the skip action.

Each battle supplies capped measurements of effective burst damage, resource links, useful extra draws and supported reuse. For battle vectors $x_b$ and weights $w=(.35,.30,.20,.15)$ the reference score and adjacent-pair score are

$$
J_0=\frac{\sum_b w^\top x_b}{\max(1,N)},\qquad
Q_b=\sum_i w_i\sqrt{x_{b-1,i}x_{b,i}}.
$$

For Full, $J'=0.25J_0+0.75\max(Q_{N-1},Q_N)$ over existing pairs. Missing pairs contribute zero. Peak uses the strongest adjacent pair anywhere. Control uses $J_0$. The score measures repeated performance on common axes. Two different engines can produce similar scores.

| Batches | Terminal return | Actors |
| --- | --- | --- |
| 1–64 | $J_0/2$ | joy64 |
| 65–128 | $(J_0+W)/2$ | practice |
| 129–152 | $(J'+W)/2$ | full, peak, control |

$W$ is the run win indicator. Defeats keep their rules score. Combat search considers tactical outcomes throughout. All three extension arms start from the same self-trained weights and use the same openings, action streams, legal-option branching and update budgets. The optimizer combines clipped PPO, counterfactual action ranking, weak KL and regularization. A separate update distills search distributions from successful simulated fights. [Joint trainer](spirejoy/g103_train.py) · [Reward model](spirejoy/joyrm/paired103.py) · [Frozen-hand test](spirejoy/results/graph103-counter.json) · [Frozen-offer test](spirejoy/results/graph103-draft.json)

## Paired A10 evaluation

Each row covers the same 1,000 starts per hero from floor one. Act columns count clears. The locked joy-win proxy requires both a win and $J_0\ge0.70$. A dash denotes an undefined share. The study has one initialization and no human ratings of these games.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 62 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1843 | 0 |
| Ironclad | practice | 155 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2254 | 1 |
| Ironclad | fixed | 182 | 10 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2406 | 0 |
| Ironclad | control | 210 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2372 | 0 |
| Ironclad | full | 205 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2450 | 0 |
| Ironclad | peak | 219 | 10 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2377 | 0 |
| Ironclad | joy64 | 98 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2057 | 0 |
| Ironclad | win64 | 67 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1828 | 0 |
| Ironclad | warm_control | 98 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2023 | 0 |
| Ironclad | reserve | 254 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2523 | 1 |
| Ironclad | saving | 228 | 13 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2459 | 0 |
| Ironclad | stock | 235 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2432 | 0 |
| Ironclad | control_net | 21 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1850 | 0 |
| Ironclad | full_net | 27 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1880 | 0 |
| Ironclad | combat | 195 | 13 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2414 | 0 |
| Ironclad | build | 225 | 11 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2431 | 0 |
| Ironclad | off | 191 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2434 | 0 |
| Ironclad | boost | 215 | 15 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2422 | 0 |
| Silent | binary | 30 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2061 | 0 |
| Silent | practice | 61 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2725 | 0 |
| Silent | fixed | 82 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2864 | 0 |
| Silent | control | 99 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2947 | 0 |
| Silent | full | 83 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2869 | 0 |
| Silent | peak | 84 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2746 | 0 |
| Silent | joy64 | 38 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2376 | 0 |
| Silent | win64 | 26 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2050 | 0 |
| Silent | warm_control | 43 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2258 | 0 |
| Silent | reserve | 139 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2964 | 0 |
| Silent | saving | 118 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2959 | 0 |
| Silent | stock | 113 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.3004 | 0 |
| Silent | control_net | 8 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2306 | 0 |
| Silent | full_net | 5 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2289 | 0 |
| Silent | combat | 92 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2873 | 0 |
| Silent | build | 92 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2915 | 0 |
| Silent | off | 76 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2873 | 0 |
| Silent | boost | 82 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2833 | 0 |


Win64 receives only run wins. Its first 64 batches yielded no optimizer updates, while Joy64 made 128. The experiment matches sampling budgets. The number of effective updates differs. Binary continues that objective through batch 128. Warm_control uses the Practice fine-tuning procedure after win-only pretraining. Fixed has a different training schedule for its final 24 batches. Combat swaps only the Control combat policy for Full and Build swaps only its build policy. Off and Boost scale the Full graph by zero and four. Suffix _net disables tactical search. Reserve, Stock and Saving apply combat temperature 0.30 and room-dependent potion search costs to Fixed, Control and Full respectively.

## Card choices

The table reports selections per offer. Skips use reward menus as the denominator. The [community reference](spirejoy/V8_FORK_RESULTS.md) has 30,624 Ironclad and 25,772 Silent A10 runs. Player skill, survival and floor distributions may differ. The community data serve only as comparisons.

| Card | Community | binary | practice | fixed | control | full | peak | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 38.9% (72/185) | 60.0% (141/235) | 57.6% (141/245) | 58.2% (135/232) | 69.2% (162/234) | 49.8% (116/233) | 59.3% (143/241) | 66.2% (153/231) |
| Juggling | 11.1% | 21.0% (47/224) | 18.6% (46/247) | 19.7% (53/269) | 15.7% (39/249) | 15.4% (38/247) | 16.1% (41/254) | 16.1% (40/248) | 17.6% (46/261) |
| Stoke | 49.7% | 17.4% (4/23) | 23.1% (9/39) | 18.8% (9/48) | 22.2% (12/54) | 18.5% (10/54) | 20.3% (14/69) | 32.0% (16/50) | 22.4% (13/58) |
| Thrash | 39.7% | 16.7% (4/24) | 23.3% (10/43) | 16.3% (8/49) | 19.6% (10/51) | 22.4% (11/49) | 25.5% (13/51) | 54.2% (26/48) | 14.0% (8/57) |
| Ironclad skip | — | 24.4% (1525/6260) | 8.3% (617/7466) | 5.1% (409/8078) | 9.9% (806/8102) | 4.5% (368/8153) | 9.2% (759/8210) | 4.3% (343/7947) | 4.1% (339/8172) |
| Acrobatics | 45.0% | 36.4% (63/173) | 50.0% (100/200) | 53.0% (105/198) | 52.8% (104/197) | 55.6% (114/205) | 52.1% (111/213) | 41.1% (85/207) | 54.7% (111/203) |
| Adrenaline | 76.0% | 12.5% (2/16) | 47.8% (11/23) | 50.0% (13/26) | 48.1% (13/27) | 67.9% (19/28) | 48.4% (15/31) | 72.4% (21/29) | 40.0% (10/25) |
| Corrosive Wave | 13.0% | 31.2% (5/16) | 54.2% (13/24) | 40.6% (13/32) | 59.5% (25/42) | 66.7% (24/36) | 43.9% (18/41) | 36.7% (11/30) | 54.8% (17/31) |
| Envenom | 28.1% | 57.1% (8/14) | 11.8% (2/17) | 37.0% (10/27) | 29.2% (7/24) | 42.1% (8/19) | 52.2% (12/23) | 23.5% (4/17) | 50.0% (11/22) |
| Grand Finale | 3.7% | 20.0% (5/25) | 23.8% (5/21) | 23.5% (8/34) | 16.7% (6/36) | 28.1% (9/32) | 29.4% (10/34) | 26.9% (7/26) | 30.8% (12/39) |
| Master Planner | 15.2% | 29.6% (8/27) | 30.8% (8/26) | 39.1% (9/23) | 13.6% (3/22) | 23.8% (5/21) | 26.9% (7/26) | 4.0% (1/25) | 26.3% (5/19) |
| Prepared | 37.7% | 33.8% (182/538) | 60.1% (364/606) | 59.6% (376/631) | 62.8% (398/634) | 66.2% (406/613) | 49.9% (325/651) | 65.4% (405/619) | 61.6% (380/617) |
| Silent skip | — | 23.4% (1302/5574) | 5.6% (344/6094) | 6.0% (394/6540) | 5.3% (360/6736) | 5.2% (335/6481) | 11.7% (772/6599) | 5.1% (333/6512) | 5.4% (349/6516) |


## Reproduction

Run from the spirejoy directory of a prepared workspace. Git contains code and aggregate data. Full reproduction needs the local simulator build, content tables, frozen self-play archives and training checkpoints. The local offline bundle includes the inference actors, an Apple Silicon macOS runner and a CPU-only score inspector. It leaves the live game untouched.

~~~sh
mkdir -p runs/g103
uv run --locked --with torch python g103_origin.py
uv run --locked python g103_history.py
for arm in full peak
do
  uv run --locked --with torch python g103_train.py "$arm" 5
done
uv run --locked python g103_eval.py 5 binary practice fixed control full peak joy64 win64 warm_control reserve saving stock control_net full_net combat build off boost
uv run --locked --with torch python g103_audit.py
uv run --locked --with torch python g103_probe.py 3
uv run --locked python g103_counter.py 3
uv run --locked python g103_late.py 3
uv run --locked python g103_draft.py prepare 3
uv run --locked --with torch python g103_draft.py report 3
uv run --locked --with torch python g103_stop.py
uv run --locked --with torch python g103_swap.py
uv run --locked --with torch python g103_credit.py full 5
uv run --locked --with torch python g103_credit.py control 5
for arm in control full peak
do
  uv run --locked python g103_cases.py "$arm" 3
done
uv run --locked python g103_instances.py
uv run --locked --with torch python g103_followup.py 3
uv run --locked --with torch python g103_report.py
uv run --locked python g103_wins.py
uv run --locked python g103_repeat.py 5
uv run --locked python g103_release.py
~~~
