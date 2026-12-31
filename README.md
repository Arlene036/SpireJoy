# SpireJoy · Scratch 102

A shared two-tower Transformer learns deck construction and combat for the Ironclad and Silent in Slay the Spire 2. A directed knowledge graph adjusts card rankings. An independent, rule-based JoyRM scores combat logs at the end of each run.

**Research checkpoint.** With the same second-stage training, replacing win-only pretraining with joy-only pretraining raised first-act clears from 4.0% to 6.3% for the Silent and from 10.6% to 13.0% for the Ironclad. Paired 95% intervals for the changes were +0.5 to +4.1 and −0.2 to +5.0 percentage points. Win-only pretraining produced no effective updates. The comparison cannot isolate the benefit of this particular reward from the benefit of receiving any usable feedback.

Switching 96 matched combat forks from regular encounters to harder fights increased the number of menus where actions yielded both wins and losses in that battle from 3 to 36. A separate 192-hand test estimated a +0.37 percentage point effect on clearing the current fight, with a 95% interval of −0.06 to +0.92. None of the three new curricula completed a fresh A10 run in the main evaluation.

A [threshold audit](spirejoy/results/graph102-ceiling.json) found that 18 of 19 selected training paths reaching an Act 3 boss could no longer reach a run average of 0.70 after Act 2, even with perfect scores in all remaining fights at the recorded path length. Selection favored deep runs. This finding motivates separate late-game diagnostics. The original threshold and reward remain fixed.

The 20 evaluation configurations produced zero wins on the same 2,000 hero-opening pairs. Proxy joy wins per run were zero. The share of wins that met the proxy threshold is undefined. The strongest first-act result came from Reserve, an inference variant of the reference policy. No training arm is recommended for live play.

On Full’s recorded offers, removing graph bias changed the top choice on 33.6% of Ironclad and 24.9% of Silent menus. On a separate fixed panel, the network’s unassisted agreement with graph order showed no clear improvement. Full picked Master Planner in four runs and played it in two. Neither use was followed by a logged manual discard in that fight. See the [follow-up analysis](spirejoy/results/graph102-followup.json) and [same-instance redraws](spirejoy/results/graph102-instances.json).


[Architecture, losses and analysis in Chinese](spirejoy/GRAPH102.md) · [Protocol](spirejoy/GRAPH102_PLAN.md) · [Results](spirejoy/results/graph102.json) · [Card counts](spirejoy/results/graph102-choices.json) · [Matched decisions](spirejoy/results/graph102-probe.json) · [Late boss replays](spirejoy/results/graph102-frontier.json) · [Replication](spirejoy/results/graph102-signal.json)

## Model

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


The policy receives simulator observations, card IDs, public features and actions. Repeated deck entries can be pooled. The graph changes which card to take while preserving the total probability of taking a card. The graph covers v0.115.0 and the simulator runs v0.111.0. Unmapped edges contribute no bias. The map and rest-site policy is a fixed copy trained from self-play.

## Training and evaluation

All 47 initial tensors match a deterministic rebuild from seed 561216. The first 64 batches use only the terminal rules score. The next 64 and a 24-batch extension add run wins. We reuse our own checkpoints. No author policy weights, human decisions or human ratings enter training. Card names, deck size, skipping, remaining health and agreement with the graph receive no direct reward.

$$
J=\frac{1}{\max(1,N)}\sum_{b=1}^N (0.35 B_b+0.30 L_b+0.20 F_b+0.15 E_b)
$$

The four capped terms measure effective burst damage, resource links, useful extra draws and supported reuse. Defeats retain the rules score. The two stages use $J/2$ and $(J+W)/2$ with $W=1$ only for a complete win. Combat search considers local tactical results in both stages. The final joint optimization combines clipped PPO, all-option forks, deviation penalties and action ordering. A separate KL update distills combat distributions from successful simulated fights. See the [trainer](spirejoy/g102_train.py), [search](spirejoy/g101_runner.py) and [terminal scorer](spirejoy/joyrm/settled30.py).

The three curricula share initialization, the first 128 batches, combat search and the number of training starts. In each additional batch, two of eight starts per hero vary. Ordinary restores the first regular fights of Acts 1 and 2. Full uses the first boss and the first Act 2 elite from the same 48 self-play paths per hero. Finish keeps the first boss but reuses scarce Act 3 boss paths for the second slot. A total of 96 pairs have identical histories up to the earlier decision. The number of legal actions and total simulator steps can differ.

The regular combat search samples four current-turn lines per legal action for each of three possible hidden orders. It retains one line before looking ahead another four turns with three trials per turn. For a separate [decision test](spirejoy/results/graph102-alignment.json), we played every legal action three times at 192 unseen decisions. We held out one continuation at a time to test how well two simulations ranked actions.

## Paired A10 results

Each row covers 1,000 starts from floor one per hero. The opening blocks repeat across rows. A proxy joy win requires a win with $J\geq0.70$. The dash marks an undefined fraction. No player ratings were collected for these runs.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 64 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1861 | 0 |
| Ironclad | practice | 130 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2196 | 1 |
| Ironclad | fixed | 190 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2315 | 0 |
| Ironclad | ordinary | 168 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2350 | 0 |
| Ironclad | full | 153 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2295 | 0 |
| Ironclad | finish | 170 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2329 | 0 |
| Ironclad | joy64 | 110 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2047 | 0 |
| Ironclad | win64 | 64 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1854 | 0 |
| Ironclad | warm_control | 106 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1995 | 0 |
| Ironclad | cold | 188 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2351 | 1 |
| Ironclad | reserve | 214 | 17 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2377 | 0 |
| Ironclad | chill | 152 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2319 | 0 |
| Ironclad | saving | 197 | 11 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2388 | 0 |
| Ironclad | ordinary_net | 17 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1859 | 0 |
| Ironclad | full_net | 24 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1819 | 0 |
| Ironclad | finish_net | 22 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1862 | 0 |
| Ironclad | combat | 182 | 10 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2392 | 0 |
| Ironclad | build | 174 | 5 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2282 | 0 |
| Ironclad | off | 150 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2277 | 0 |
| Ironclad | boost | 148 | 8 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2293 | 0 |
| Silent | binary | 36 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2088 | 0 |
| Silent | practice | 63 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2718 | 0 |
| Silent | fixed | 103 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2845 | 0 |
| Silent | ordinary | 95 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2777 | 0 |
| Silent | full | 95 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2883 | 0 |
| Silent | finish | 92 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2870 | 0 |
| Silent | joy64 | 41 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2408 | 0 |
| Silent | win64 | 37 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2082 | 0 |
| Silent | warm_control | 40 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2309 | 0 |
| Silent | cold | 99 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2895 | 0 |
| Silent | reserve | 136 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2924 | 0 |
| Silent | chill | 96 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2936 | 0 |
| Silent | saving | 131 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2978 | 0 |
| Silent | ordinary_net | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2233 | 0 |
| Silent | full_net | 4 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2315 | 0 |
| Silent | finish_net | 6 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2308 | 0 |
| Silent | combat | 89 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2812 | 0 |
| Silent | build | 105 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2877 | 0 |
| Silent | off | 90 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2874 | 0 |
| Silent | boost | 96 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2853 | 0 |


Binary trains on run wins alone. Warm_control and Practice use identical second-stage procedures after win-only and joy-only pretraining respectively. All three stop at batch 128. Fixed is a reference with the same training length but different starts. Combat uses Full for combat and Ordinary for build decisions. Build reverses the pairing. Off and Boost scale the graph in Full by zero and four. The three `_net` arms disable combat search. Cold and Chill use combat temperature 0.30 for Fixed and Full. Reserve and Saving additionally switch to room-dependent potion costs.

## Card choices

Entries show selections per offer. Skip uses the number of reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent standard solo A10 runs. Its floor and player distributions differ from self-play. Rare-card counts are small.

| Card | Community | binary | practice | fixed | ordinary | full | finish | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 40.9% (79/193) | 56.0% (122/218) | 50.8% (125/246) | 65.5% (152/232) | 60.8% (138/227) | 58.2% (139/239) | 43.4% (99/228) | 61.3% (141/230) |
| Juggling | 11.1% | 23.1% (40/173) | 19.8% (45/227) | 21.6% (53/245) | 17.2% (41/238) | 19.3% (47/243) | 17.2% (40/233) | 11.4% (26/228) | 20.0% (47/235) |
| Stoke | 49.7% | 22.7% (5/22) | 23.3% (7/30) | 24.1% (13/54) | 21.7% (10/46) | 18.2% (8/44) | 26.8% (11/41) | 31.8% (14/44) | 31.0% (13/42) |
| Thrash | 39.7% | 17.9% (5/28) | 18.8% (6/32) | 18.6% (8/43) | 23.1% (9/39) | 24.4% (11/45) | 26.1% (12/46) | 40.0% (16/40) | 23.8% (10/42) |
| Ironclad skip | — | 23.8% (1484/6234) | 8.2% (595/7254) | 5.5% (439/7928) | 7.8% (598/7702) | 9.8% (749/7642) | 10.9% (847/7779) | 10.4% (792/7630) | 10.1% (766/7620) |
| Acrobatics | 45.0% | 33.0% (58/176) | 47.5% (95/200) | 48.8% (103/211) | 51.8% (99/191) | 48.7% (97/199) | 48.1% (90/187) | 38.6% (76/197) | 50.0% (98/196) |
| Adrenaline | 76.0% | 20.0% (5/25) | 57.9% (11/19) | 41.4% (12/29) | 64.0% (16/25) | 59.1% (13/22) | 40.7% (11/27) | 78.6% (22/28) | 57.1% (12/21) |
| Corrosive Wave | 13.0% | 61.5% (8/13) | 63.6% (14/22) | 54.8% (17/31) | 54.8% (17/31) | 68.0% (17/25) | 65.7% (23/35) | 45.8% (11/24) | 58.6% (17/29) |
| Envenom | 28.1% | 61.5% (8/13) | 43.5% (10/23) | 36.7% (11/30) | 32.4% (12/37) | 44.0% (11/25) | 39.3% (11/28) | 13.3% (4/30) | 50.0% (14/28) |
| Grand Finale | 3.7% | 25.0% (4/16) | 36.4% (12/33) | 18.4% (7/38) | 26.8% (11/41) | 36.4% (12/33) | 29.4% (10/34) | 37.9% (11/29) | 31.0% (13/42) |
| Master Planner | 15.2% | 21.1% (4/19) | 32.0% (8/25) | 26.1% (6/23) | 37.5% (12/32) | 19.0% (4/21) | 26.9% (7/26) | 0.0% (0/20) | 36.4% (8/22) |
| Prepared | 37.7% | 31.8% (156/490) | 62.7% (343/547) | 58.1% (348/599) | 58.4% (349/598) | 63.2% (383/606) | 65.8% (396/602) | 57.4% (341/594) | 60.2% (360/598) |
| Silent skip | — | 24.3% (1374/5649) | 6.6% (414/6230) | 6.1% (413/6723) | 10.6% (692/6531) | 5.3% (349/6643) | 8.8% (587/6657) | 5.1% (336/6614) | 5.4% (357/6638) |


## Reproduction

Use the spirejoy directory of the prepared workspace. The repository includes code and aggregate results. Reproduction requires the local simulator build tree, game-derived tables, frozen self-play banks, navigation weights and scratch checkpoints. The offline macOS Apple Silicon bundle includes all inference actors and an isolated CPU simulator. No live game changes are required.

~~~sh
mkdir -p runs/g102
uv run --locked python g101_runner.py
for arm in ordinary full finish
do
  uv run --locked --with torch python g102_train.py "$arm" 4
done
uv run --locked python g102_eval.py 6 binary practice fixed ordinary full finish joy64 win64 warm_control cold reserve chill saving ordinary_net full_net finish_net combat build off boost
uv run --locked --with torch python g102_audit.py
uv run --locked python g102_bank.py 3
uv run --locked --with torch python g102_probe.py 3
uv run --locked python g102_alignment.py
uv run --locked python g102_frontier.py 2
uv run --locked python g102_signal.py 2
uv run --locked python g102_ceiling.py 2
for arm in ordinary full finish
do
  uv run --locked python g102_cases.py "$arm" 3
done
uv run --locked python g102_instances.py
uv run --locked --with torch python g102_followup.py 3
uv run --locked --with torch python g102_report.py
uv run --locked python g102_wins.py
uv run --locked python g102_repeat.py 5
uv run --locked python g102_release.py
~~~
