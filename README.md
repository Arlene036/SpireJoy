# SpireJoy · Scratch 101

A shared two-tower Transformer learns deck construction and combat for the Ironclad and Silent in Slay the Spire 2. A directed knowledge graph adjusts card rankings. An independent, rule-based JoyRM scores combat logs at the end of each run.

The two-stage run cleared Act 1 in 146 of 1,000 Ironclad starts and 70 of 1,000 Silent starts. The matched control cleared 92 and 53. Its win-only pretraining produced no parameter updates. **No arm won a complete run.** The joy-win fraction among wins is undefined. Use Fixed for further offline research. Full scored lower on mean terminal joy for both heroes.

The main bottleneck is sparse win feedback. The joint second stage saw zero wins across 4,419 branches from fresh starts. Its 14 branch wins came from restored states. [Held-out action tests](spirejoy/results/graph101-validation.json) separately measure what rollout scores and the trained policy can predict.


[Architecture, losses and analysis in Chinese](spirejoy/GRAPH101.md) · [Protocol](spirejoy/GRAPH101_PLAN.md) · [Results](spirejoy/results/graph101.json) · [Card counts](spirejoy/results/graph101-choices.json) · [Matched decisions](spirejoy/results/graph101-intervention.json) · [Elite and boss tests](spirejoy/results/graph101-hard.json)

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

The four capped terms measure effective burst damage, resource links, useful extra draws and supported reuse. Defeats retain the rules score. The two stages use $J/2$ and $(J+W)/2$ with $W=1$ only for a complete win. Combat search considers local tactical results in both stages. The final joint optimization combines clipped PPO, all-option forks, deviation penalties and action ordering. A separate KL update distills combat distributions from successful simulated fights. See the [trainer](spirejoy/g101_train.py), [search](spirejoy/g101_runner.py) and [terminal scorer](spirejoy/joyrm/settled30.py).

For each legal combat action and each of three possible hidden orders, Full samples four lines through the current turn. Each gets two trials of the next turn before pruning. The survivor gets two trials per turn for two more turns. Fixed filters immediately and samples three lines per turn for four more turns. Both allow up to 16 sampled turns per action and hidden order.

## Paired A10 results

Each row covers 1,000 starts from floor one per hero. The opening blocks repeat across rows. A proxy joy win requires a win with $J\geq0.70$. The dash marks an undefined fraction. No player ratings were collected for these runs.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 62 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1848 | 0 |
| Ironclad | warm_control | 92 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2015 | 0 |
| Ironclad | practice | 146 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2249 | 0 |
| Ironclad | pure | 45 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1790 | 0 |
| Ironclad | fixed | 194 | 13 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2360 | 0 |
| Ironclad | trial | 178 | 11 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2347 | 0 |
| Ironclad | back | 180 | 11 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2320 | 0 |
| Ironclad | full | 172 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2290 | 0 |
| Ironclad | off | 158 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2255 | 0 |
| Ironclad | cold | 193 | 9 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2394 | 0 |
| Ironclad | chill | 171 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2317 | 0 |
| Ironclad | full_net | 27 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1826 | 0 |
| Silent | binary | 33 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2099 | 0 |
| Silent | warm_control | 53 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2294 | 0 |
| Silent | practice | 70 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2697 | 0 |
| Silent | pure | 30 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2096 | 0 |
| Silent | fixed | 94 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2847 | 0 |
| Silent | trial | 95 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2827 | 0 |
| Silent | back | 86 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2740 | 0 |
| Silent | full | 91 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2723 | 0 |
| Silent | off | 74 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2697 | 0 |
| Silent | cold | 119 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2887 | 0 |
| Silent | chill | 86 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2755 | 0 |
| Silent | full_net | 8 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2252 | 0 |


Binary trains on run wins alone. Warm_control and Practice use identical second-stage procedures after win-only and joy-only pretraining respectively. All three stop at batch 128. Pure applies the new search to Binary. Fixed and Trial share weights, as do Back and Full. Trial and Full use the new search. Off and Boost vary the graph. The _net arms disable combat search. Cold and Chill use combat temperature 0.30, and Reserve adds room-dependent potion costs to Cold.

## Card choices

Entries show selections per offer. Skip uses the number of reward menus. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent standard solo A10 runs. Its floor and player distributions differ from self-play. Rare-card counts are small.

| Card | Community | binary | warm_control | practice | pure | fixed | trial | back | full | off |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 38.4% (78/203) | 39.7% (89/224) | 62.9% (139/221) | 36.5% (66/181) | 61.1% (146/239) | 61.3% (147/240) | 50.6% (121/239) | 51.8% (115/222) | 33.6% (75/223) |
| Juggling | 11.1% | 22.9% (46/201) | 17.5% (37/212) | 23.4% (54/231) | 25.7% (46/179) | 19.0% (48/252) | 22.0% (55/250) | 19.7% (49/249) | 21.4% (51/238) | 12.8% (29/226) |
| Stoke | 49.7% | 22.9% (8/35) | 25.0% (10/40) | 19.4% (7/36) | 31.2% (5/16) | 23.3% (14/60) | 29.4% (15/51) | 23.1% (9/39) | 27.5% (14/51) | 34.1% (15/44) |
| Thrash | 39.7% | 26.1% (6/23) | 16.2% (6/37) | 26.8% (11/41) | 20.0% (4/20) | 35.8% (19/53) | 21.7% (10/46) | 24.1% (13/54) | 35.7% (15/42) | 43.6% (17/39) |
| Ironclad skip | — | 24.5% (1543/6292) | 21.6% (1512/7016) | 8.4% (626/7453) | 24.8% (1462/5885) | 5.2% (416/7969) | 5.6% (445/7882) | 11.8% (935/7924) | 13.0% (1004/7735) | 12.6% (958/7579) |
| Acrobatics | 45.0% | 33.2% (63/190) | 43.3% (87/201) | 45.5% (85/187) | 36.3% (62/171) | 51.8% (102/197) | 46.6% (90/193) | 51.7% (107/207) | 57.5% (123/214) | 40.4% (86/213) |
| Adrenaline | 76.0% | 26.3% (5/19) | 41.2% (7/17) | 37.0% (10/27) | 25.0% (5/20) | 35.5% (11/31) | 55.9% (19/34) | 39.3% (11/28) | 36.4% (12/33) | 45.8% (11/24) |
| Corrosive Wave | 13.0% | 41.2% (7/17) | 31.8% (7/22) | 40.9% (9/22) | 10.0% (1/10) | 50.0% (13/26) | 29.6% (8/27) | 48.1% (13/27) | 39.3% (11/28) | 32.0% (8/25) |
| Envenom | 28.1% | 44.4% (8/18) | 41.4% (12/29) | 37.0% (10/27) | 66.7% (10/15) | 29.0% (9/31) | 53.8% (14/26) | 46.2% (12/26) | 38.5% (10/26) | 32.1% (9/28) |
| Grand Finale | 3.7% | 7.1% (1/14) | 4.5% (1/22) | 27.0% (10/37) | 22.2% (4/18) | 27.3% (9/33) | 22.2% (6/27) | 12.9% (4/31) | 27.3% (6/22) | 29.6% (8/27) |
| Master Planner | 15.2% | 23.5% (4/17) | 0.0% (0/21) | 16.7% (5/30) | 17.6% (3/17) | 10.7% (3/28) | 11.8% (4/34) | 15.4% (4/26) | 23.3% (7/30) | 25.0% (8/32) |
| Prepared | 37.7% | 32.1% (167/520) | 41.8% (236/564) | 60.0% (320/533) | 38.2% (194/508) | 59.4% (350/589) | 61.1% (360/589) | 49.8% (281/564) | 54.7% (323/590) | 40.5% (229/566) |
| Silent skip | — | 22.9% (1284/5617) | 22.1% (1325/5999) | 5.8% (360/6244) | 23.0% (1259/5474) | 6.5% (434/6670) | 6.2% (401/6479) | 11.5% (748/6525) | 10.9% (714/6543) | 11.1% (709/6413) |


## Reproduction

Use the spirejoy directory of the prepared workspace. The repository includes code and aggregate results. Reproduction requires the local simulator build tree, game-derived tables, frozen self-play banks, navigation weights and scratch checkpoints. The offline macOS Apple Silicon bundle includes all inference actors and an isolated CPU simulator. No live game changes are required.

~~~sh
mkdir -p runs/g101
uv run --locked python g101_runner.py
uv run --locked python g101_screen.py 8 180 247100000 35 41 42 43 44 >runs/g101/pilot.log
uv run --locked python g101_screen.py 8 160 247200000 35 35_0 35_300 35_1001 44_1001 >runs/g101/cost.log
uv run --locked python g101_development.py
uv run --locked --with torch python g101_train.py full 5
uv run --locked python g101_eval.py 6 win64 joy64 binary warm_control practice pure fixed trial back full off boost fixed_net full_net cold chill reserve
uv run --locked --with torch python g101_audit.py
uv run --locked --with torch python g101_intervention.py prepare 3
uv run --locked --with torch python g101_intervention.py report 2
uv run --locked --with torch python g101_hard.py 4
uv run --locked --with torch python g101_validation.py
uv run --locked python g101_cases.py fixed 3
uv run --locked python g101_cases.py full 4
uv run --locked --with torch python g101_followup.py 3
uv run --locked --with torch python g101_report.py
uv run --locked python g101_wins.py
uv run --locked python g101_repeat.py 5
uv run --locked python g101_release.py
~~~
