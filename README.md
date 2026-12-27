# SpireJoy · Scratch 69

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. During fine-tuning and evaluation of the main policy, the graph only changes how the policy divides the probability of taking a card among the cards on offer.

On 1,000 paired starts per hero, the two-stage model cleared Act 1 in 128 Ironclad and 39 Silent runs. The victory-only control cleared it in 43 and 18. The pretraining checkpoint already reached 133 and 39. No setting produced a full win. The highlight share among wins is undefined. This is an offline research model.

The main fine-tuning run had 384 reward draft forks. None showed a difference in victory across the legal options. All 184 winning training trajectories outside the additional branches came from final-boss resets. At matched menus, the graph changes the ranking immediately. With the graph removed, the trained network has no clear advantage in assigning probability to supported cards over the network trained without it.

[Evaluation report in Chinese](spirejoy/GRAPH69.md) · [Training protocol](spirejoy/GRAPH69_PLAN.md) · [Paired results](spirejoy/results/graph69.json) · [Menu interventions](spirejoy/results/graph69-panel.json) · [Code](spirejoy/g69_train.py)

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

             Random seed 561216     Stage 1 (64)     Stage 2 (48)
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

Stage one uses 64 batches of 32 runs from floor one with the additive graph and a one-turn search. Stage two uses 48 batches of 32 runs, half from floor one and half from training-only self-play prefixes. All five arms see the same stage-two start schedule. Replayed prefix moves receive no gradient. Only two Ironclad openings and one Silent opening supply winning routes for the final battle resets. Success after a reset is never counted as a held-out win.

The [optimizer](spirejoy/g69_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples a continuation for every legal choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two regularizes excessive neural logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

## Independent floor-one evaluation

Each policy plays 1,000 identical unseen openings per hero with sampling. Base uses the pretraining checkpoint with the same evaluation settings. Bare never uses the graph. Off and warm reuse full weights and remove the graph or set the conditional temperature to 1 at inference. Free drops the anchor. Coupled drops it and uses additive graph scores at temperature 1. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1781 | 23.8% |
| Ironclad | base | 133 | 6 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2329 | 0.6% |
| Ironclad | full | 128 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2218 | 7.4% |
| Ironclad | bare | 74 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2122 | 8.5% |
| Ironclad | off | 107 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2198 | 7.2% |
| Ironclad | warm | 117 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2132 | 7.4% |
| Ironclad | free | 71 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2133 | 7.3% |
| Ironclad | coupled | 73 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1967 | 7.1% |
| Silent | win | 18 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2017 | 24.7% |
| Silent | base | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2604 | 0.4% |
| Silent | full | 39 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2574 | 6.6% |
| Silent | bare | 42 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2539 | 7.7% |
| Silent | off | 28 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2547 | 7.1% |
| Silent | warm | 36 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2442 | 7.0% |
| Silent | free | 15 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2429 | 6.7% |
| Silent | coupled | 25 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2267 | 7.3% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Bare | Off |
| --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 20.1% (33/164) | 15.0% (29/193) | 12.0% (20/166) | 5.8% (10/171) |
| THRASH | 39.7% | 16.7% (2/12) | 42.2% (19/45) | 42.1% (8/19) | 70.0% (21/30) |
| BLOODLETTING | 57.3% | 39.4% (74/188) | 49.6% (115/232) | 43.8% (84/192) | 35.6% (79/222) |
| STOKE | 49.7% | 28.0% (7/25) | 37.1% (13/35) | 54.2% (13/24) | 48.0% (12/25) |
| MASTER_PLANNER | 15.2% | 33.3% (3/9) | 23.8% (5/21) | 23.1% (3/13) | 6.7% (1/15) |
| CORROSIVE_WAVE | 13.0% | 41.7% (5/12) | 50.0% (9/18) | 47.1% (8/17) | 41.2% (7/17) |
| GRAND_FINALE | 3.7% | 23.1% (3/13) | 40.0% (10/25) | 13.6% (3/22) | 42.1% (8/19) |
| PREPARED | 37.7% | 34.1% (154/451) | 50.3% (248/493) | 48.6% (250/514) | 36.6% (181/494) |
| ACROBATICS | 45.0% | 35.8% (57/159) | 50.9% (86/169) | 26.5% (44/166) | 43.6% (72/165) |
| ADRENALINE | 76.0% | 15.4% (2/13) | 57.1% (12/21) | 72.7% (16/22) | 70.6% (12/17) |
| ENVENOM | 28.1% | 33.3% (2/6) | 11.1% (1/9) | 7.1% (1/14) | 12.5% (1/8) |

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

The training split is fixed in [the protocol](spirejoy/GRAPH69_PLAN.md). Prepare the scratch parents and the development screen actor. Neither the screen actor nor any published game policy initializes the learner. Only the first 64 batches and optimizer state of each matching scratch parent are restored.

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
for arm in full win bare free coupled; do
  uv run --locked --with torch python g69_train.py "$arm" 3
done
uv run --locked python g69_eval.py 4 full win bare free coupled base off warm
uv run --locked python g69_distance.py 3
uv run --locked python g69_draft.py
uv run --locked python g69_effect.py
uv run --locked python g69_review.py 3 full win bare off free
uv run --locked python g69_review.py merge
uv run --locked python g69_follow.py 3
uv run --locked python g69_panel.py 3
uv run --locked python g69_wins.py
uv run --locked python g69_picks.py
uv run --locked --with torch python g69_audit.py
uv run --locked --with torch python g69_report.py
uv run --locked python g69_release.py
~~~

The local Apple Silicon archive `runs/g69/Scratch69.zip` includes a CPU runner, frozen weights, provenance and evidence. The release check extracts it and verifies the first evaluation opening for both heroes under each setting. This repository contains code and aggregate results. The live advisor is unchanged.
