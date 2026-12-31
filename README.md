# SpireJoy · Scratch 100

SpireJoy trains one two-tower Transformer for the Ironclad and Silent in Slay the Spire 2. An independent rule-based JoyRM scores the completed combat logs. Training uses simulator decisions. No author policy checkpoints, human actions, ratings, named-card bonuses, skip incentives, health rewards or deck size targets are used.

**Main result.** Holding the second stage fixed, joy pretraining increased mean rule scores by 0.029 for Ironclad and 0.041 for Silent. Act 1 clearance changed from 9.5% to 13.4% and from 4.7% to 3.7%, respectively. Paired 95% intervals for those differences were [+1.3, +6.6] and [−2.8, +0.7] percentage points. Neither side completed a run. This comparison uses one initialization and includes the optimizer state.

**Decision.** Keep this as an offline research model. Full recorded no wins. Cold recorded one Ironclad win with J = 0.3555. The same opening produced no further wins across 64 additional action streams. No configuration produced a proxy joy win.

On 128 fresh draft menus, Full reduced pair loss from 0.422 to 0.384. Scaling the reference logits by 1/6 without changing the ranking reached 0.349. Weighted pair accuracy stayed close to 54.8%. The graph changed 36 of 128 first choices, with no clear downstream benefit. See the [temperature control](spirejoy/results/graph100-fit.json) and [winning replay audit](spirejoy/results/graph100-wins.json).


[Architecture, losses and diagnostics in Chinese](spirejoy/GRAPH100.md) · [Evaluation data](spirejoy/results/graph100.json) · [Pretraining control](spirejoy/results/graph100-stage.json) · [Fresh intervention tests](spirejoy/results/graph100-external.json) · [Graph ablation](spirejoy/results/graph100-graph.json)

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
        Take mass, skip    Rank cards        Search offset (4 trials)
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
              Assisted fights → teacher T=1.0 → full KL + play-only KL
              KL updates token encoder + block 1 + combat block and head
              Both towers → pairwise rankings from three paired rollouts
              Independent terminal JoyRM reads completed battle logs
~~~


The input contains concrete entity IDs, numerical fields, static card features and copy counts. A directed graph adjusts the conditional ranking of offered cards while preserving the total probability of taking a card. A frozen self-trained build encoder handles map and camp choices. The combat branch uses a bounded simulator search at inference unless disabled. The simulator is v0.111.0 and the graph is v0.115.0. Missing relations have zero bias.

## Learning objective

The actor starts with 47 tensors verified against seed 561216. JoyRM uses the average across all fights of weighted burst, linked resources, productive draws and supported reuse. Losses retain the observed joy signal. The terminal payoff for the main model is

$$
J=\frac{1}{N}\sum_b(0.35B_b+0.30L_b+0.20F_b+0.15E_b),\qquad
R_{1:64}=J/2,\qquad R_{65:152}=(J+W)/2.
$$

The first 64 batches remove run wins from policy advantages and fork targets. Search still considers local combat results. Batches 65–128 use joint PPO, simulated forks and self-distillation. The final 24 batches continue from that checkpoint with fixed navigation. A separate pairwise loss on raw scores compares every legal option in a sampled reward or combat menu. Each decision has three matched simulator streams.

$$
L_{\mathrm{extra}}=0.08\,\mathbb E_s\frac{1}{\binom n2}\sum_{i\ne j} w_{ij}\log(1+e^{z_j-z_i}).
$$

For a directed pair use a positive weight only if the mean utility gap and at least two stream gaps exceed 0.005. Weight by mean gap divided by 0.05, capped at one. Utility averages J with the mean of the next one, two and three consecutive fight-clear indicators. The game outcome in PPO is unchanged. See [training code](spirejoy/g100_train.py) and [JoyRM](spirejoy/joyrm/settled30.py).

## Paired A10 results

Each configuration uses the same 1,000 starts per hero. Act columns count clears. A proxy joy win requires a full win and J ≥ 0.70. A dash denotes no wins. Player enjoyment and learnability remain unmeasured.

| Hero | Arm | Act 1 | Act 2 | Win rate | Joy wins / runs | Joy wins / wins | Mean J | Caps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | binary | 51 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1811 | 0 |
| Ironclad | warm_control | 95 | 4 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2011 | 0 |
| Ironclad | practice | 134 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2297 | 0 |
| Ironclad | fixed | 192 | 10 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2422 | 0 |
| Ironclad | terminal | 164 | 6 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2255 | 0 |
| Ironclad | soon | 179 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2373 | 0 |
| Ironclad | full | 193 | 3 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2403 | 0 |
| Ironclad | off | 174 | 7 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2361 | 0 |
| Ironclad | cold | 205 | 7 | 0.1% (1/1000) | 0.0% (0/1000) | 0.0% (0/1) | 0.2461 | 0 |
| Ironclad | chill | 179 | 14 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2412 | 0 |
| Ironclad | full_net | 14 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.1878 | 0 |
| Silent | binary | 34 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2033 | 0 |
| Silent | warm_control | 47 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2280 | 0 |
| Silent | practice | 37 | 2 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2686 | 0 |
| Silent | fixed | 78 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2823 | 0 |
| Silent | terminal | 76 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2702 | 0 |
| Silent | soon | 71 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2721 | 0 |
| Silent | full | 70 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2636 | 0 |
| Silent | off | 74 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2624 | 0 |
| Silent | cold | 112 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2876 | 0 |
| Silent | chill | 93 | 1 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2685 | 0 |
| Silent | full_net | 3 | 0 | 0.0% (0/1000) | 0.0% (0/1000) | — | 0.2119 | 0 |


Binary uses W only. Warm_control starts the same second stage as Practice with a win-only pretraining checkpoint that had no effective updates. Practice uses joy pretraining. These models stop at batch 128. Fixed adds 24 batches and has no extra pairwise loss. Terminal, Soon and Full add the extra loss using game win, next battle or three battles respectively. Off removes the graph from Full. Cold and Chill run Fixed and Full with combat temperature 0.30. Full_net disables combat search.

## Card choices

Cells show picks divided by reward offers. Skips use reward menus as denominator. The [community sample](spirejoy/V8_FORK_RESULTS.md) is descriptive. Differences in survival and exposure affect these rates.

| Card | Community | binary | warm_control | practice | fixed | terminal | soon | full | off |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bloodletting | 57.3% | 37.6% (64/170) | 43.3% (88/203) | 57.5% (126/219) | 60.8% (138/227) | 55.1% (118/214) | 58.4% (129/221) | 56.6% (129/228) | 41.5% (103/248) |
| Juggling | 11.1% | 28.7% (48/167) | 24.4% (51/209) | 18.0% (39/217) | 21.5% (49/228) | 27.6% (59/214) | 18.8% (46/245) | 21.3% (50/235) | 16.2% (39/241) |
| Stoke | 49.7% | 6.2% (1/16) | 3.7% (1/27) | 21.2% (7/33) | 14.3% (6/42) | 27.5% (11/40) | 20.0% (7/35) | 27.7% (13/47) | 17.6% (6/34) |
| Thrash | 39.7% | 10.7% (3/28) | 15.0% (6/40) | 33.3% (10/30) | 30.0% (15/50) | 29.8% (14/47) | 22.7% (10/44) | 21.6% (11/51) | 40.0% (16/40) |
| Ironclad skip | — | 23.8% (1444/6061) | 20.8% (1416/6806) | 8.3% (612/7342) | 5.3% (420/7936) | 12.1% (910/7541) | 10.0% (786/7829) | 13.0% (1024/7868) | 13.4% (1033/7725) |
| Acrobatics | 45.0% | 39.1% (63/161) | 41.1% (67/163) | 54.7% (88/161) | 45.2% (80/177) | 46.2% (84/182) | 50.8% (94/185) | 44.7% (89/199) | 28.8% (57/198) |
| Adrenaline | 76.0% | 24.0% (6/25) | 19.0% (4/21) | 56.5% (13/23) | 46.9% (15/32) | 46.9% (15/32) | 55.9% (19/34) | 41.7% (10/24) | 43.3% (13/30) |
| Corrosive Wave | 13.0% | 30.0% (6/20) | 35.3% (6/17) | 45.0% (9/20) | 43.5% (10/23) | 44.4% (12/27) | 61.9% (13/21) | 42.3% (11/26) | 37.0% (10/27) |
| Envenom | 28.1% | 45.5% (5/11) | 33.3% (5/15) | 38.9% (7/18) | 50.0% (11/22) | 37.5% (6/16) | 30.4% (7/23) | 37.5% (9/24) | 19.2% (5/26) |
| Grand Finale | 3.7% | 17.6% (3/17) | 15.0% (3/20) | 13.0% (3/23) | 28.6% (8/28) | 12.9% (4/31) | 17.4% (4/23) | 24.1% (7/29) | 21.4% (6/28) |
| Master Planner | 15.2% | 27.3% (3/11) | 11.1% (2/18) | 17.6% (3/17) | 21.7% (5/23) | 23.8% (5/21) | 15.8% (3/19) | 12.5% (3/24) | 5.9% (1/17) |
| Prepared | 37.7% | 34.4% (178/518) | 39.2% (208/530) | 57.3% (305/532) | 60.3% (346/574) | 59.4% (345/581) | 56.5% (330/584) | 52.9% (299/565) | 40.7% (229/562) |
| Silent skip | — | 23.6% (1332/5646) | 22.0% (1302/5913) | 6.4% (389/6063) | 6.8% (437/6435) | 11.6% (752/6464) | 12.5% (811/6468) | 15.8% (1007/6393) | 16.1% (1027/6389) |


## Reproduction

Run from the spirejoy directory of the prepared local workspace. You need the simulator worktree, static feature tables, frozen self-play banks, navigation weights and scratch checkpoints. The repository carries code and compact summaries. Large local artifacts, training trajectories and game files are excluded. Use fresh output directories for training.

~~~sh
uv run --locked python g98_runner.py
uv run --locked python g100_bank.py 8
uv run --locked python g100_fresh.py 3
for k in terminal soon full
do
    uv run --locked --with torch python g100_train.py "$k" 3
done
uv run --locked --with torch python g100_init.py 4
uv run --locked python g100_eval.py 5 win64 joy64 binary practice fixed terminal soon full off boost fixed_net full_net cold chill short_base short
uv run --locked python g100_matched.py 6
for k in fixed terminal full
do
    uv run --locked python g100_cases.py "$k" 5
done
for k in stage probes external fit audit
do
    uv run --locked --with torch python "g100_${k}.py"
done
uv run --locked --with torch python g100_graph.py 3
uv run --locked --with torch python g100_followup.py 3
uv run --locked python g100_wins.py
uv run --locked python g100_repeat.py 4
uv run --locked --with torch python g100_report.py
uv run --locked python g100_release.py
~~~
