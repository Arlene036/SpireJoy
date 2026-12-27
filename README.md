# SpireJoy · Scratch 68

One policy plays both Ironclad and Silent on A10. Every learned parameter starts from random initialization. The simulator, public input schema, static rule features, directed graph and short combat search are available from the start. The training objective excludes human choices, card preferences, remaining HP, deck length and skip bonuses.

On 1,000 paired A10 starts per character, the two-stage policy cleared Act 1 in 89 Ironclad runs and 28 Silent runs. The victory-only control cleared it in 41 and 16 runs. The joy-only checkpoint cleared it in 132 and 33. All settings finished with zero full wins. The share of wins meeting the independent highlight criterion is undefined. This is an offline research model.

A longer combat search at inference helped the policy tuned with one-turn search. Extending search during tuning did not reproduce that benefit. With combat held fixed, both Ironclad reward drafts and other out-of-combat decisions contributed to the decline after tuning. For Silent the clearer loss was outside reward drafts. The graph shifts options on fixed menus, but disabling it after training reveals little evidence of a lasting preference for graph-supported options.

With the same weights, sharpening only the conditional card choice raised Ironclad Act 1 clears from 89 to 118 while preserving the skip probability at each state. Sharpening only the choice to take a card yielded 92. The corresponding Silent counts were 28, 38 and 37. This exploratory comparison reuses the same seeds.

[Full report in Chinese](spirejoy/GRAPH68.md) · [Training design](spirejoy/GRAPH68_PLAN.md) · [Trainer](spirejoy/g68_train.py) · [Independent rule model](spirejoy/joyrm/settled30.py) · [Results](spirejoy/results/graph68.json) · [Draft rates](spirejoy/results/graph68-picks.json) · [Graph controls](spirejoy/results/graph68-audit.json) · [Combat forks](spirejoy/results/graph68-panel.json)

## Architecture

~~~text
POLICY     One bracket per input token. Counts depend on the visible state.

 Build   [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
         [take C+] [take D] [take E] [skip]
 Combat  [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice  [combat state ...] [discard Y] [discard Z]

      Per token   ID / kind / section / pooled IDs + numeric MLP
                  32 categorical slots + 210 numeric + 48 static
                  symlog → Linear(48) → SiLU → Linear(32)
                     [x0] [x1] [x2] … [xn]   width 32
                                  |
                       Shared Transformer block 1
                  /                                  \
        Build block 2B                       Combat block 2C
             RMSNorm                              RMSNorm
      option_i, global, kind_i             option_i, global, kind_i
        Build MLP → z_i                      Combat MLP → z_i
                 |                                    |
      + 1.2 gap_i + 0.8 supply_i         + clip((Q_i − max Q)/12, −9, 0)
         directed graph                     public combat search
                 |                                    |
          temperature 1                     temperature 1
       legal action softmax                   legal action softmax

 Each head    z_i = wᵀ SiLU(Wo option_i + Wg global + Wk kind_i + b) + c
 Each block   U = RMSNorm(X)                     2 heads × 16
              Q = U Wq, K = U Wk, V = U Wv
              Y = X + SelfAttention(Q, K, V)
              H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32

 SEARCH      Per legal combat action and sampled world (3 worlds)
 full        best of 4 this turn → 1 next turn → 1 turn after that
 wide        best of 6 this turn
             terminal branches stop early, execute only the first choice

TRAINING     One shared random initialization, no author checkpoint

 Step                1 … 64                       65 … 160
 full              J / 2         ── Adam ──→     (J + W) / 2
 wide              J / 2         ── Adam ──→     (J + W) / 2
 win               W             ── Adam ──→     W

 Combat event log → independent rule model → J       Run outcome → W
                         |                                |
                         +── select reward by phase ──────+
                                          |
                 Paired runs and full legal action sweeps
                    /                                \
       Build PPO (drafts at forks only)          Combat PPO + fork loss
                    \                                /
              + Neural spread penalty in stage two only
                                          |
                          Update shared layer and both towers
~~~

Each visible entity or legal option occupies a token. Its applicable categorical fields use embeddings and pooling. The numeric MLP receives 210 numeric slots and 48 static attributes. Attention is within the current observation. The two towers share the embedding and first self-attention block. Only the relevant second block and action head run on a decision. Fixed graph and search modifiers enter after the neural scores. The graph uses two of its ten fields for active coefficients. The v0.115.0 graph and v0.111.0 simulator have incomplete coverage across versions.

## Training objective

The terminal rule model averages combat scores over recorded encounters. B measures peak effective damage, C counts resource links with downstream impact, F measures productive additional draws and E counts repeated uses of supported instances. Each term is clipped to the unit interval. W marks an entire run won. Losses can earn J. The separate Pulse check scores final boss evidence only on wins.

$$
J=\operatorname{mean}_{b}(0.35B_b+0.30C_b+0.20F_b+0.15E_b)
$$

The first 64 batches contain 2,048 fresh trajectories with only J/2 as the main reward. Then 96 batches mix 1,536 new runs with 1,536 restarts under (W+J)/2. Adam state is retained. The W-only control uses W throughout. Each batch contains eight pairs per hero. The replayed prefix supplies combat history but gets no action gradient. Graph-free training starts from the same random weights. Evaluation uses temperature 1.

Full and wide share the entire pretraining phase. During fine-tuning both sample three hidden worlds per action. Wide tries six current-turn continuations in each. Full takes the best of four and samples up to two additional turns from that outcome. Added turns have discounts 0.65 and 0.4225, with the combined adjustment median-centered across candidates and clipped to ±54 per world. This matches the upper bound on simulated turns. Actual costs vary. Flat tests full weights with wide search. Deep tests wide weights with full search.

PPO uses paired return differences except at swept decisions. Each sampled fork evaluates all legal options, with advantages centered on the old policy expectation. Draft updates use only swept menus. The objective weights draft, other build and combat rows by 0.30, 0.15 and 0.55. The combat auxiliary favors higher-return fork actions using a clipped log probability ratio centered by the menu's mean return. Training uses up to two Adam steps per batch at 0.00065, PPO clip 0.2 and a second-step KL cutoff of 0.012. Batches with no informative return differences make no update.

$$
L=L_{\rm PPO}+0.25L_{\rm combat}+0.01\left(0.30\,\mathbb{E}_{d}[(D-2)_+^2]+0.55\,\mathbb{E}_{c}[(D-4)_+^2]\right)
$$

D is the range of neural scores over legal choices before graph and search additions. The penalty applies to forked drafts and combat respectively. It treats every action symmetrically. The penalty is active only during fine-tuning. The bare arm uses no graph during either training or evaluation. Off and boost vary only the graph at inference on full weights. Base is the full checkpoint after the first 64 batches.

## Independent floor-one evaluation

Four blocks of 250 fresh seeds per character, paired across settings. Results are from a single training seed. Intervals reflect variation across openings. A dash means the denominator is zero. J and Pulse are rule proxies for enjoyment. No blind human success rate is available.

| Character | Model | Act-1 | Act-2 | Wins | Pulse/wins | Pulse/runs | Mean-J | Skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 41 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1774 | 20.0% (1169/5857) |
| Ironclad | base | 132 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2189 | 0.6% (40/7179) |
| Ironclad | wide | 78 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.202 | 4.9% (324/6663) |
| Ironclad | deep | 104 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2067 | 5.1% (358/6992) |
| Ironclad | flat | 75 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1996 | 3.7% (236/6414) |
| Ironclad | full | 89 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2014 | 3.9% (258/6697) |
| Ironclad | bare | 101 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2046 | 6.5% (453/6971) |
| Ironclad | off | 83 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1972 | 5.7% (375/6592) |
| Ironclad | boost | 109 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2058 | 2.4% (165/6866) |
| Silent | win | 16 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2026 | 22.5% (1173/5218) |
| Silent | base | 33 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2532 | 0.6% (34/5911) |
| Silent | wide | 17 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2413 | 5.8% (327/5633) |
| Silent | deep | 50 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2415 | 6.0% (358/5993) |
| Silent | flat | 27 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2426 | 5.0% (279/5619) |
| Silent | full | 28 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2413 | 4.8% (277/5821) |
| Silent | bare | 46 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2489 | 7.0% (422/6070) |
| Silent | off | 32 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2383 | 5.7% (336/5845) |
| Silent | boost | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2473 | 3.4% (201/5886) |

## What changed after tuning

[Replace one tower at a time](spirejoy/results/graph68-transfer.json) using the same three-turn search. Each tower includes its matching copy of the shared encoder. Only one random initialization was tested.

| Character | Build | Combat | Act-1 | Act-2 | Wins | Mean-J |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | base | base | 132 | 3 | 0 | 0.2189 |
| Ironclad | base | full | 148 | 6 | 0 | 0.2272 |
| Ironclad | full | base | 89 | 3 | 0 | 0.1997 |
| Ironclad | full | full | 89 | 0 | 0 | 0.2014 |
| Silent | base | base | 33 | 0 | 0 | 0.2532 |
| Silent | base | full | 40 | 0 | 0 | 0.2534 |
| Silent | full | base | 42 | 0 | 0 | 0.2399 |
| Silent | full | full | 28 | 0 | 0 | 0.2413 |

[Reward draft versus other build actions](spirejoy/results/graph68-build.json) fixes the combat tower at full. This post-hoc diagnostic reuses the test openings and does not select a checkpoint.

| Character | Other-build | Reward-draft | Act-1 | Act-2 | Wins | Mean-J |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad | base | base | 148 | 6 | 0 | 0.2272 |
| Ironclad | base | full | 119 | 3 | 0 | 0.207 |
| Ironclad | full | base | 124 | 3 | 0 | 0.2206 |
| Ironclad | full | full | 89 | 0 | 0 | 0.2014 |
| Silent | base | base | 40 | 0 | 0 | 0.2534 |
| Silent | base | full | 53 | 0 | 0 | 0.2469 |
| Silent | full | base | 30 | 0 | 0 | 0.2551 |
| Silent | full | full | 28 | 0 | 0 | 0.2413 |

## Draft behavior

[Fixed-menu graph attribution](spirejoy/results/graph68-graph.json) splits an observed policy change into two parts. We first keep the neural skip probability and change the conditional distribution over cards. Then we restore the total probability of taking a card. Outcomes after each option were recorded using a frozen reference continuation. These estimates apply to a single changed decision.

Picks per offer. The [community reference](spirejoy/results/graph15.json) is descriptive. The run populations differ in progression and encounter history.

| Card | Community | win | base | wide | deep | flat | full | bare | off | boost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% (1571/14151) | 32.0% (63/197) | 7.1% (17/240) | 17.3% (39/226) | 14.4% (35/243) | 15.5% (32/207) | 16.7% (39/233) | 8.1% (18/222) | 17.4% (40/230) | 21.8% (51/234) |
| THRASH | 39.7% (2213/5572) | 13.6% (3/22) | 44.9% (22/49) | 40.5% (15/37) | 46.4% (13/28) | 26.7% (8/30) | 37.5% (12/32) | 53.1% (17/32) | 61.5% (16/26) | 28.6% (12/42) |
| BLOODLETTING | 57.3% (7557/13184) | 36.3% (62/171) | 57.9% (121/209) | 41.2% (84/204) | 37.4% (77/206) | 39.3% (72/183) | 43.0% (83/193) | 28.2% (60/213) | 33.7% (64/190) | 56.8% (117/206) |
| STOKE | 49.7% (2782/5602) | 26.1% (6/23) | 29.4% (10/34) | 35.9% (14/39) | 39.0% (16/41) | 20.8% (5/24) | 28.6% (8/28) | 30.3% (10/33) | 29.0% (9/31) | 21.6% (8/37) |
| MASTER_PLANNER | 15.2% (736/4847) | 45.0% (9/20) | 0.0% (0/19) | 15.0% (3/20) | 28.6% (6/21) | 25.0% (4/16) | 15.8% (3/19) | 13.6% (3/22) | 31.2% (5/16) | 38.9% (7/18) |
| CORROSIVE_WAVE | 13.0% (617/4748) | 0.0% (0/18) | 51.9% (14/27) | 30.4% (7/23) | 39.3% (11/28) | 22.7% (5/22) | 34.6% (9/26) | 21.2% (7/33) | 28.1% (9/32) | 45.8% (11/24) |
| GRAND_FINALE | 3.7% (183/4907) | 18.8% (3/16) | 30.0% (6/20) | 20.0% (3/15) | 42.1% (8/19) | 18.8% (3/16) | 22.2% (4/18) | 30.4% (7/23) | 17.6% (3/17) | 9.5% (2/21) |
| PREPARED | 37.7% (12205/32390) | 31.4% (155/493) | 47.2% (266/564) | 37.3% (194/520) | 37.4% (210/561) | 42.0% (220/524) | 40.0% (207/518) | 39.2% (224/572) | 33.0% (174/527) | 47.0% (253/538) |
| ACROBATICS | 45.0% (4977/11060) | 30.5% (53/174) | 34.3% (61/178) | 44.0% (77/175) | 39.6% (76/192) | 41.8% (76/182) | 40.2% (74/184) | 27.9% (50/179) | 29.6% (55/186) | 50.3% (86/171) |
| ADRENALINE | 76.0% (3707/4877) | 35.7% (5/14) | 62.5% (10/16) | 31.2% (5/16) | 33.3% (5/15) | 43.8% (7/16) | 44.4% (8/18) | 29.4% (5/17) | 42.9% (9/21) | 54.5% (12/22) |
| ENVENOM | 28.1% (1372/4886) | 22.2% (4/18) | 15.8% (3/19) | 22.2% (4/18) | 38.5% (10/26) | 33.3% (7/21) | 25.0% (5/20) | 4.0% (1/25) | 0.0% (0/19) | 45.8% (11/24) |

## Reward draft temperature

This [post-test probe](spirejoy/results/graph68-temp.json) only changes the sampling temperature for card rewards. The two other action families stay at temperature 1. Draft logits include the graph bonus. Top choice frequencies and skip rates use all observed menus. [Follow-up opportunities](spirejoy/results/graph68-support.json) measure conditional behavior after a component is taken. The two probes do not select model weights.

| Character | T | Mean-top-P | Top-taken | Skip | Act-1 | Act-2 | Wins | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | 0.35 | 69.8% | 70.5% | 0.1% (8/7055) | 121 | 4 | 0 | 0.213 |
| Ironclad | 1.0 | 48.4% | 48.9% | 3.9% (258/6697) | 89 | 0 | 0 | 0.2014 |
| Ironclad | 1.5 | 41.2% | 41.2% | 7.7% (499/6514) | 86 | 3 | 0 | 0.1946 |
| Silent | 0.35 | 69.4% | 69.4% | 0.1% (9/6019) | 42 | 0 | 0 | 0.2649 |
| Silent | 1.0 | 48.0% | 48.2% | 4.8% (277/5821) | 28 | 0 | 0 | 0.2413 |
| Silent | 1.5 | 41.1% | 41.7% | 8.5% (491/5807) | 32 | 0 | 0 | 0.2327 |

The [factorial replay](spirejoy/results/graph68-split.json) uses unit or low (0.35) temperature for two decisions within the same draft. Rank sharpens the distribution conditional on taking a card. Gate changes total take probability and the probability of each non-card action. Cold does both. Each distribution is checked at every eligible menu.

| Character | Setting | Card-taken | Skipped | Other | Act-1 | Act-2 | Wins | Mean-J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | unit | 96.1% (6437/6697) | 258 | 2 | 89 | 0 | 0 | 0.2014 |
| Ironclad | rank | 96.3% (6719/6979) | 260 | 0 | 118 | 2 | 0 | 0.2122 |
| Ironclad | gate | 99.9% (6815/6820) | 5 | 0 | 92 | 1 | 0 | 0.2044 |
| Ironclad | cold | 99.9% (7047/7055) | 8 | 0 | 121 | 4 | 0 | 0.213 |
| Silent | unit | 95.2% (5543/5821) | 277 | 1 | 28 | 0 | 0 | 0.2413 |
| Silent | rank | 95.4% (5642/5914) | 271 | 1 | 38 | 0 | 0 | 0.2594 |
| Silent | gate | 99.9% (5945/5952) | 7 | 0 | 37 | 0 | 0 | 0.248 |
| Silent | cold | 99.9% (6010/6019) | 9 | 0 | 42 | 0 | 0 | 0.2649 |

## Reproduction

Run inside [spirejoy](spirejoy/) in the locked simulator environment on a fresh output tree. The [mechanics import guide](docs/bring-your-own-game.md) describes the optional game installation. The runner patches use the local research build at `runs/g39/fast/build`. No author policy weights are required. The first block prepares shared self-play states, held evaluation panels and the diagnostic replay. Reuse existing verified banks if available.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
for arm in victory strict; do
  uv run --locked --with torch python g59_train.py "$arm" 2
done
uv run --locked python g60_mix.py
uv run --locked --with torch python g60_train.py victory 2
uv run --locked --with torch python g61_train.py victory 2
uv run --locked --with torch python g61_strict.py 4
uv run --locked python g62_mix.py
uv run --locked python g62_bank.py 9
uv run --locked python g62_expand.py 8
uv run --locked python g62_front.py 8
uv run --locked python g62_widen.py 9
uv run --locked python g62_play.py
uv run --locked python g62_panel.py hold 3
uv run --locked python g63_mix.py
uv run --locked python g63_bank.py 8
uv run --locked python g63_front.py 8
uv run --locked --with torch python g63_train.py wide 3
uv run --locked python g64_mix.py
uv run --locked --with torch python g62_train.py full 2
uv run --locked python g62_run.py 4 full
~~~

The training split is fixed in [the protocol](spirejoy/GRAPH68_PLAN.md). Prepare the scratch parents and the development screen actor. Neither the screen actor nor any published game policy initializes the learner. Only the first 64 batches and optimizer state of each matching scratch parent are restored.

~~~sh
uv run --locked --with torch python g65_train.py full 3
uv run --locked python g65_play.py
for arm in full win bare; do
  uv run --locked --with torch python g66_train.py "$arm" 3
done
uv run --locked python g66_run.py 4 base full
uv run --locked --with torch python g67_train.py joint 3
uv run --locked python g68_mix.py
uv run --locked python g68_pilot.py 8
for arm in full wide win bare; do
  uv run --locked --with torch python g68_train.py "$arm" 3
done
uv run --locked python g68_frontier.py 2
uv run --locked python g68_run.py 4 base full wide flat deep win bare off boost
uv run --locked python g68_review.py 3 full wide win bare off boost
uv run --locked python g68_review.py merge
uv run --locked python g68_transfer.py 3
uv run --locked python g68_build.py 4
uv run --locked python g68_support.py
uv run --locked python g68_temp.py 7
uv run --locked python g68_split.py 8
uv run --locked --with torch python g68_graph.py
uv run --locked python g68_panel.py 3
uv run --locked python g68_followup.py
uv run --locked python g68_wins.py
uv run --locked python g68_picks.py
uv run --locked --with torch python g68_audit.py
uv run --locked --with torch python g68_report.py
uv run --locked python g68_release.py
~~~

The local Apple Silicon archive `runs/g68/Scratch68.zip` contains the CPU runner and frozen models. The release check extracts it and replays the first test opening for both heroes under every setting. This repository contains the experiments, aggregate results and reproduction instructions. The live advisor is unchanged.
