# SpireJoy · Scratch 39

A dual-tower Transformer learns deck building and combat together for Ironclad and Silent. The policy starts from random weights. An independent rule model scores each run from combat events. A directed graph describes relationships between the current deck and draft candidates.

**Research checkpoints only.** The new random restart achieved zero complete victories in 4,000 evaluation runs. No victory signal reached the second-stage policy gradient. In the separate continuation experiment, Boss practice reached 100 Act 1 clears in 4,000 games. This is an early milestone. No policy reached the full-game objective. The live advisor is unchanged.

[Training design](spirejoy/GRAPH39_PLAN.md) · [Random restart](spirejoy/GRAPH39_FRESH.md) · [Evaluation and card distributions](spirejoy/GRAPH39.md) · [Metrics](spirejoy/results/graph39.json) · [Graph interventions](spirejoy/results/graph39-graph.json)

## Architecture

~~~text
PUBLIC GAME STATE    [hero, A10, act, floor, HP, gold] [boss] [map] [relic] [potion] ...
BUILD ONLY           [deck A x2] [deck B+] [offer A] [offer B+] [offer C] [skip] ...
COMBAT ONLY          [enemy] [power] [hand A] [pile] [play B -> target] [end turn] ...

     ID + category + section + numerical MLP including 48 static features
                       [x0] [x1] [x2] ... [xn]    width 32
                                  |
               Shared Transformer block, 2 heads x 16
             U = RMSNorm(X)       Q,K,V = U Wq, U Wk, U Wv
             Y = X + SelfAttention(Q,K,V)
             H = Y + SwiGLU(RMSNorm(Y))     32 -> 80 -> 32
                                  |
                        +---------+---------+
                        |                   |
Ordered deck + offer    v                   v
    10 graph fields    H_build            H_combat
      |    |            |                   |
      |    +-- e Wg --> +  optional         |
      |                 |  tokens arm       |
      |           Build block 2B       Combat block 2C
      |          attention + FFN       attention + FFN
      |              RMSNorm               RMSNorm
      |                 |                   |
      |         [option, state, kind] [option, state, kind]
      |           SiLU + linear          SiLU + linear
      +--- e w -------> + draft only        |
                        |                   |
                      legal-action softmax, T = 1

  Independent rule model     terminal J from observed combat events
  Stage 1  R = .5 J          Stage 2  R = .5 (J + W)
          paired PPO updates the active tower and shared block
~~~

The [base policy](spirejoy/g26_model.py) shares the first attention block across both heroes and both decisions. A single specialized second block runs per decision. Candidate scoring uses the option, global state and action type. The model contains 209,810 trainable parameters plus ten frozen graph coefficients.

[Directed graph](spirejoy/knowledge/README.md) features include forward gaps, matching groups, position in acquisition order, copies of existing sources, reverse support, coverage, uncovered gaps, two-way support, existing copies of the candidate and act progress. The frozen draft logit adjustment is 1.2 times forward gap plus 0.8 times reverse support. The [tokens arm](spirejoy/g39_model.py) additionally projects ten relationship features into each candidate before the Build block. Its 320 new parameters start at zero. Relics are public state tokens. The directed edges use cards. Unmapped candidates have zero graph input. The simulator uses 0.111.0 and the graph targets 0.115.0.

## Independent rule model

The [scorer](spirejoy/joyrm/settled30.py) averages over all recorded battles, including losses. The full window covers all recorded turns. The model caps each component at one and requires attributed positive damage. It tracks delayed damage at settlement and verifies links from generated or newly marked instances to realized outcomes. Missing evidence can hide real effects.

~~~text
B = peak attributed damage in one turn / 60
C = peak productive resource transfers across adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = productive instances reused with an incoming resource link / 4
J_b = .35 B + .30 C + .20 F + .15 E
J   = mean(J_b)
~~~

There is no reward for a particular name, agreement with the graph, skipping, deck size or remaining HP. J has no human calibration. It does not directly score build completeness.

The [guarded variant](spirejoy/joyrm/finish39.py) stops scoring failed battles after the last turn with an attributed hit, including verified delayed damage. A failed battle without that evidence scores zero. This limits credit for stalled play and may miss useful defensive turns.

## Training

**[Independent restart](spirejoy/g39_fresh.py)** uses random initialization 391729 and the same A10 openings for both arms. The first 2,048 games zero the win bit for both direct trajectories and all legal menu branches. The following 2,048 games include the full-game win indicator. The control uses victory alone throughout. No teacher weights, human moves, practice objectives or progress terms enter this experiment. The [audit](spirejoy/g39_restart.py) verifies both initial state dictionaries and records the number of changed advantages when victory is removed.

**[Continuation experiment](spirejoy/g39_train.py)** starts all five arms from a single in-house checkpoint with 2,048 joy-only games and 8,192 fine-tuning games. The last 2,560 used combat practice and temporary milestones. Each arm gets another 2,048 natural games. The win control only uses full victory. Course adds combat alternatives and whole-fight resampling to the joint return, with a progress coefficient that reaches zero by batch 112. Guard changes the run-end score. Boss also rehearses 256 first-Boss states per hero. Tokens adds the learned graph projection on top of boss practice. [Practice](spirejoy/g39_drill.py) uses six independent combat samples per verified self-play start. It compares battle clears when available and ranks effective damage within each all-loss group otherwise.

[Clipped PPO](spirejoy/g27_train.py) uses paired rollouts and probability-weighted advantages for swept menus. The continuation study prices every legal option at one sampled menu on the first stream, with three suffixes per option. A capped suffix invalidates the menu. Both towers share updates. Policy ratios are clipped to [0.8, 1.2]. No value network, reward network or imitation labels are used.

## Results

Two held-out sets of 1,000 openings per hero, with matched openings and random streams. Evaluation samples the policy once per run at temperature one. No replay or branch selection at inference. Wins require the entire run. The rule scores include losses. Human enjoyment remains unmeasured.

### Independent restart

| Actor | Runs | Victories | Act-1-clears | Act-2-clears | Mean-floor | J | Guarded-J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random39 | 4000 | 0 | 0 | 0 | 1.84 | 0.0839 | 0.0838 |
| joy39 | 4000 | 0 | 1 | 0 | 5.42 | 0.1359 | 0.1358 |
| two39 | 4000 | 0 | 0 | 0 | 5.96 | 0.1633 | 0.1633 |

[Random initialization checks, phase logs and paired differences](spirejoy/results/graph39-restart.json)

### Continuation and controls

| Actor | Runs | Victories | Act-1-clears | Act-2-clears | Mean-floor | J | Guarded-J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| root | 4000 | 0 | 0 | 0 | 1.79 | 0.0836 | 0.0834 |
| joy | 4000 | 0 | 0 | 0 | 5.4 | 0.1349 | 0.1349 |
| strict | 4000 | 0 | 3 | 0 | 7.53 | 0.2007 | 0.2005 |
| pre | 4000 | 0 | 19 | 0 | 8.24 | 0.2194 | 0.2194 |
| win | 4000 | 0 | 19 | 0 | 8.24 | 0.2194 | 0.2194 |
| course | 4000 | 0 | 61 | 0 | 9.05 | 0.2401 | 0.2401 |
| guard | 4000 | 0 | 66 | 0 | 8.99 | 0.2374 | 0.2374 |
| boss | 4000 | 0 | 100 | 0 | 9.61 | 0.2468 | 0.2468 |
| tokens | 4000 | 0 | 103 | 1 | 9.69 | 0.2437 | 0.2437 |

Root, joy and strict use a second random start (261206), with victory-only, joy-only and strict two-stage training respectively. Pre is the common continuation parent. The primary selection criterion in this low-win regime is Act 1 clears, followed by guarded J. Confirmation uses new starts. The research candidate was **boss**. The retained continuation checkpoint is **boss**. These results do not establish a deployable advisor.

[Combat swaps](spirejoy/results/graph39-challenge.json) · [Resource reuse](spirejoy/results/graph39-receipts.json) · [Same-state graph ablation](spirejoy/results/graph39-fixed128.json) · [Permuted features](spirejoy/results/graph39-shuffle128.json)

## Offline replay

The locally built Apple Silicon archive contains 12 policies and a CPU simulator. In the extracted folder, run the strict two-stage model or a comparison arm. The default is two39. No game integration is installed.

~~~sh
chmod +x scratch39
uv run --no-project python play.py Ironclad 129303000 --model two39
uv run --no-project python play.py Silent 129303000 --model tokens
uv run --no-project python play.py Silent 129303000 --model tokens --no-graph
~~~

## Reproduction

From the spirejoy directory use the local simulator tree under runs/g14/fast/build, the matching game schema, encoder, content tables and graph mapping. Large game files, training records, the prebuilt simulator and model bundles are local. The continuation study relies on matching local provenance manifests. The strict restart can run after the g39 simulator build using just the fresh and victory commands for g39, followed by the restart evaluation. The remaining commands replay the parent checkpoints and diagnostic panels.

~~~sh
uv run --locked python g26_build.py
uv run --locked python g27_build.py
uv run --locked python g28_build.py
uv run --locked python g30_build.py
uv run --locked python g32_build.py
uv run --locked python g32_counter.py build
uv run --locked python g33_probe.py build
uv run --locked python g34_build.py
uv run --locked python g35_probe.py build
uv run --locked python g38_build.py
mkdir -p runs/g35 runs/g36 runs/g37 runs/g38
for arm in fresh victory; do
  uv run --locked --with torch python g35_fresh.py "$arm" 2
done
uv run --locked --with torch python g36_train.py joint 3
uv run --locked --with torch python g37_train.py joint 3
for arm in joint course warm; do
  uv run --locked --with torch python g38_train.py "$arm" 2
done
uv run --locked python g38_eval.py 4 pre course
uv run --locked python g38_censor.py 4 warm
uv run --locked python g39_build.py
uv run --locked python g39_bank.py 4
for arm in fresh victory; do
  uv run --locked --with torch python g39_fresh.py "$arm" 2
done
uv run --locked python g39_restart.py 4 random39 joy39 two39
uv run --locked --with torch python g39_restart.py report
for arm in win course guard boss tokens; do
  uv run --locked --with torch python g39_train.py "$arm" 2
done
uv run --locked python g39_guard.py 4
uv run --locked python g39_cards.py restart 2
uv run --locked python g39_menus.py 4
uv run --locked --with torch python g39_stop.py
for step in 64 128; do
  uv run --locked --with torch python g39_fixed.py "$step"
  uv run --locked --with torch python g39_scramble.py "$step"
done
uv run --locked python g39_eval.py 4 pre strict joy root
uv run --locked python g39_challenge.py pre 4
for arm in win course guard boss tokens; do
  uv run --locked python g39_compare.py "$arm" 4
done
uv run --locked --with torch python g39_report.py
uv run --locked python g39_challenge.py report
uv run --locked python g39_receipts.py 4
uv run --locked python g39_graph.py 4
uv run --locked python g39_case.py
uv run --locked python g39_cards.py continuation 2
uv run --locked python g39_release.py
~~~
