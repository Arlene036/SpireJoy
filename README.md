# SpireJoy · Scratch 70

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the evaluation policy divides the probability of taking a card among the cards on offer.

**Research checkpoint for offline use.** Full and the win-only control each won 0 of 2,000 runs. There is no estimate of highlights per win. On the same 1,000 starts per hero, Ironclad and Silent cleared the first boss 45 and 14 times with random weights, 117 and 42 after joy-only pretraining, and 113 and 42 after joint fine-tuning. The win-only control cleared it 54 and 12 times. Only one Full run cleared the second boss.

The win-only learner received no usable return contrast in the first 64 batches. Its optimizer made no steps in that phase. The joy-only learner made 128. [Matched restarts](spirejoy/results/graph70-repeats.json) exposed more differences between late draft options with five streams than with one. All four menus with an initial win advantage tied on the following four streams. The evidence supports better coverage of rare outcomes. It does not establish a gain in generalization, human enjoyment or the ability to finish a run.

[Evaluation report in Chinese](spirejoy/GRAPH70.md) · [Training protocol](spirejoy/GRAPH70_PLAN.md) · [Paired results](spirejoy/results/graph70.json) · [Menu interventions](spirejoy/results/graph70-panel.json) · [Code](spirejoy/g70_train.py)

## Architecture

~~~text
POLICY    Each [box] is a token. One model serves both heroes.

 Build    [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
          [take C+] [take D] [take E] [skip]
 Combat   [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice   [combat state ...] [discard Y] [discard Z]

 Each token    32 categorical fields     210 numeric fields + 48 static features
             ID, type, section, pool         symlog → Linear(48) → SiLU → Linear(32)
                            \                /
                       [x0] [x1] ... [xn]    width 32
                                  |
                    Shared Transformer block 1
                   /                            \
         Build block 2B                      Combat block 2C
              RMSNorm                              RMSNorm
     [option i] [global] [kind i]        [option i] [global] [kind i]
             Build head                          Combat head
              logits z                            logits u
             /        \                               |
       softmax(z)    card logits + graph g       public search bonus
        |    |             / 0.35                clip((Q_i − max Q)/12, −9, 0)
        |    |        card softmax                     |
        |    +─ take mass × card distribution   legal softmax(u + bonus)
        |                         |
   unchanged skip / others   individual card probabilities

 Block     U = RMSNorm(X)                        2 heads × 16
           Q = U Wq, K = U Wk, V = U Wv
           Y = X + SelfAttention(Q, K, V)
           H = Y + SwiGLU(RMSNorm(Y))            32 → 80 → 32
 Head      wᵀ SiLU(Wo option + Wg global + Wk kind + b) + c

REWARD     Completed combat logs → separate, fixed JoyRM → J
           Run outcome → W

             Random seed 561216     Stage 1 (64)     Stage 2 (32)
 Main        random policy      →   J / 2        →   (J + W) / 2
 Win only    same initial net   →   W            →   W
                                     |                |
              paired PPO + all legal forks       + spread and anchor penalties
                          shared updates to both towers
~~~

Each example bracket represents one token. Mutable card state, upgrades and repeated copies are represented alongside visible game entities. There are no action labels from people and no trained author policy. The fixed inputs include a vocabulary, static rule features, a directed graph and a public combat search. The simulator targets v0.111.0 and graph annotations target v0.115.0. Unmapped components may receive no signal.

The build head first decides the total probability assigned to cards through the raw action softmax. For an offered card, the graph adds 1.2 times the largest unmet support score and 0.8 times the largest available supply score. The sum of this bias and the neural logit is divided by 0.35 before a softmax over cards only. Multiply the result by the original total card probability. The skip probability at that input stays unchanged. The graph never enters the reward or the attention layers.

For each legal combat action the evaluator samples three hidden worlds. It tries four continuations in each world this turn and follows the best one for up to two more turns. It only executes the first choice. The local search uses a hand-coded battle heuristic, including immediate battle outcomes. Run victory is excluded from the main pretraining returns.

## Objective and data

[JoyRM](spirejoy/joyrm/settled30.py) measures realized combat events after each run, including losses. Each fight supplies bounded measures of effective burst damage $B$, resource conversion $C$, productive extra draws $F$ and repeated supported use $E$.

$$
J=\operatorname{mean}_{\mathrm{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

$$
R_{\mathrm{pre}}=J/2,\qquad R_{\mathrm{fine}}=(J+W)/2,\qquad R_{\mathrm{control}}=W
$$

$W$ is full-run victory. There is no reward for following the graph, picking a named card, skipping, keeping a small deck or retaining HP. The independent [Pulse](spirejoy/pulse_reward.py) diagnostic applies only to the final two boss fights of a winning run. These automated measures have no human validation in this experiment.

Stage one uses 64 batches of 32 runs from floor one with the additive graph and a one-turn search. Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. All four training arms see the same stage-two start schedule. Replayed prefix moves receive no gradient. Only two Ironclad openings and one Silent opening supply winning routes for the final battle resets. Success after a reset is never counted as a held-out win.

The [optimizer](spirejoy/g69_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples a continuation for every legal choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two regularizes excessive neural logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint with the same evaluation settings. Bare never uses the graph. Single has the same rollout budget as Full and estimates the value of each late reward option using the first stream. Full averages five matched streams on those menus, as do Win and Bare. Off removes the graph at inference. Block changes combat search. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 54 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1853 | 22.4% |
| Ironclad | base | 117 | 6 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2319 | 0.8% |
| Ironclad | full | 113 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2089 | 8.5% |
| Ironclad | single | 123 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2148 | 9.5% |
| Ironclad | bare | 125 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2011 | 9.0% |
| Ironclad | off | 98 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2075 | 8.4% |
| Ironclad | block | 143 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.218 | 8.4% |
| Silent | win | 12 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2082 | 22.5% |
| Silent | base | 42 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.268 | 0.5% |
| Silent | full | 42 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.257 | 9.4% |
| Silent | single | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2615 | 9.6% |
| Silent | bare | 50 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2472 | 9.2% |
| Silent | off | 52 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2538 | 9.2% |
| Silent | block | 42 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2531 | 9.3% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Bare | Off |
| --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 24.3% (41/169) | 9.1% (17/187) | 7.8% (15/192) | 5.8% (11/191) |
| THRASH | 39.7% | 10.5% (2/19) | 33.3% (10/30) | 74.4% (29/39) | 64.5% (20/31) |
| BLOODLETTING | 57.3% | 40.8% (73/179) | 42.3% (85/201) | 16.5% (36/218) | 30.0% (60/200) |
| STOKE | 49.7% | 31.2% (5/16) | 21.1% (8/38) | 36.4% (16/44) | 53.3% (24/45) |
| MASTER_PLANNER | 15.2% | 40.0% (4/10) | 21.1% (4/19) | 10.5% (2/19) | 10.5% (2/19) |
| CORROSIVE_WAVE | 13.0% | 62.5% (10/16) | 44.4% (8/18) | 35.7% (10/28) | 32.0% (8/25) |
| GRAND_FINALE | 3.7% | 0.0% (0/11) | 25.0% (4/16) | 17.6% (3/17) | 23.8% (5/21) |
| PREPARED | 37.7% | 34.7% (164/472) | 39.1% (209/534) | 20.9% (122/585) | 27.7% (153/553) |
| ACROBATICS | 45.0% | 35.2% (57/162) | 50.8% (92/181) | 19.0% (34/179) | 42.9% (76/177) |
| ADRENALINE | 76.0% | 10.5% (2/19) | 36.7% (11/30) | 25.0% (6/24) | 53.6% (15/28) |
| ENVENOM | 28.1% | 25.0% (3/12) | 15.8% (3/19) | 0.0% (0/24) | 0.0% (0/22) |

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

The training split is fixed in [the protocol](spirejoy/GRAPH70_PLAN.md). Prepare the scratch parents and the development screen actor. The development screen uses the main pretraining checkpoint. Only the first 64 batches and optimizer state of each matching scratch parent are restored.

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
uv run --locked --with torch python g68_train.py full 3
uv run --locked python g69_mix.py
uv run --locked python g69_bank.py 6
uv run --locked python g69_repair.py 6
uv run --locked python g69_schedule.py
uv run --locked --with torch python g69_train.py full 3
uv run --locked python g70_mix.py
uv run --locked python g70_pilot.py 9
uv run --locked python g70_schedule.py
for arm in full win bare single; do
  uv run --locked --with torch python g70_train.py "$arm" 3
done
uv run --locked python g70_eval.py 6 full win bare single base off block prior
uv run --locked python g70_origin.py 2
uv run --locked python g70_effect.py
uv run --locked python g70_review.py 3 full win bare off single
uv run --locked python g70_review.py merge
uv run --locked python g70_follow.py 3
uv run --locked python g70_panel.py 3
uv run --locked python g70_signal.py
uv run --locked python g70_repeats.py
uv run --locked python g70_wins.py
uv run --locked python g70_picks.py
uv run --locked --with torch python g70_audit.py
uv run --locked --with torch python g70_report.py
uv run --locked python g70_origin.py report
uv run --locked python g70_release.py
~~~

The local Apple Silicon archive `runs/g70/Scratch70.zip` includes a CPU runner, frozen weights, provenance and evidence. The release check extracts it and verifies the first evaluation opening for both heroes under each setting. This repository contains code and aggregate results. The live advisor is unchanged.
