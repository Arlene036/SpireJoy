# SpireJoy · Scratch 73

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the fine-tuning and evaluation policies divide the probability of taking a card among the cards on offer.

**Status.** Research policy for offline simulation. Full and the win-only control both recorded zero wins in 1,000 held-out starts per hero. The fraction of wins classified as highlights is undefined. No live advisor was changed.

Full and Mean use two continuations for every legal action at each selected draft. Full also trains on pairs whose ordering agrees across both streams. Ironclad cleared Act 1 in 160 starts with Full and 137 with Mean. Silent cleared it in 39 with either policy. In a [post-hoc swap](spirejoy/results/graph73-cross.json), changing only the draft network increased the Ironclad clear rate by 1.55 percentage points on average across both backgrounds. The estimate for Silent was −0.20 points. The paired 95% intervals were [0.25, 2.90] and [−0.95, 0.55] points respectively. All runs share one training initialization.

The [fixed menu study](spirejoy/results/graph73-rare.json) found that skip probability fell below 1% on average during pretraining, even in a separate run with no graph. The additional pair loss reduced it further relative to Mean. There is no evidence yet of reliable deck completion or late-game execution.

Graph use matters at two different times. Removing the graph only for inference yielded 151 and 34 Act 1 clears for Ironclad and Silent. Training without it from the start yielded 163 and 63. Quadrupling its inference weight yielded 142 and 42. The gap for Silent merits a separate study of the pretraining decision head.

[Evaluation report in Chinese](spirejoy/GRAPH73.md) · [Training protocol](spirejoy/GRAPH73_PLAN.md) · [Paired results](spirejoy/results/graph73.json) · [Menu interventions](spirejoy/results/graph73-panel.json) · [Code](spirejoy/g73_train.py)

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
 Main        random policy      →   J / 2        →   (J + W)/2
 Win only    same initial net   →   W            →   W
                                     |                |
                   paired PPO + all legal forks      + regularization
                       shared updates to both towers

 Stage 2           Draft menu: all legal options
                  /                        \
              Stream 1                  Stream 2
                  \                        /
               Mean reward            Agreed margins
                   │                        │
             Fork PPO loss      Pair loss on clipped log ratios

 Draft KL    Frozen stage 1 and current policy on the same input
             [card A] [card B] [card C] [skip]
                  |      |      |          |
              KL over take vs. other actions         Gate
              KL within take × reference take mass   Rank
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

$W$ is full-run victory. Future uses $J/2+W/4+L/4$ at swept actions, where $L$ measures the fraction of the next three fights cleared, including the current fight at a combat decision. Early run victory gets full credit for this window. There is no reward for following the graph, picking a named card, skipping, keeping a small deck or retaining HP. The independent [Pulse](spirejoy/pulse_reward.py) diagnostic applies only to the final two boss fights of a winning run. No human ratings were collected for these runs.

Stage one uses 64 batches of 32 runs from floor one with the additive graph and a one-turn search. Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. All six training arms share a schedule. Second-act reward resets use the first eligible reward. Prefix moves receive no gradient. Only two Ironclad openings and one Silent opening supply winning routes for the final battle resets. Success after a reset never counts as a held-out win.

The [optimizer](spirejoy/g73_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples two paired continuations per legal draft choice or one per legal combat choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All six fine-tuning arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Full uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

Mean removes this extra loss and keeps both continuations. All replaces the signed margin with the unfiltered mean gap. Both comparisons use identical search and sampling budgets. The [held-out probe](spirejoy/results/graph73-probe.json) tests whether probability moves to stronger actions on new menus.

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint with the same evaluation settings. Bare never uses the graph. Win uses victory alone with the same regularization as Full. Future also rewards clearing the next fights at forked decisions. Off removes the graph at inference and Boost quadruples its weight. Block changes combat search. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 50 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1793 | 24.2% |
| Ironclad | base | 149 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2362 | 0.6% |
| Ironclad | full | 160 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2339 | 0.7% |
| Ironclad | mean | 137 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2352 | 0.9% |
| Ironclad | all | 142 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2348 | 0.6% |
| Ironclad | future | 128 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2306 | 0.4% |
| Ironclad | bare | 163 | 7 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2343 | 0.6% |
| Ironclad | off | 151 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2314 | 0.6% |
| Ironclad | boost | 142 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2307 | 0.6% |
| Ironclad | block | 177 | 7 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2405 | 0.6% |
| Silent | win | 17 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.204 | 24.9% |
| Silent | base | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2625 | 0.4% |
| Silent | full | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2674 | 0.4% |
| Silent | mean | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2677 | 0.5% |
| Silent | all | 37 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2667 | 0.3% |
| Silent | future | 43 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.268 | 0.2% |
| Silent | bare | 63 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2806 | 0.5% |
| Silent | off | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2684 | 0.4% |
| Silent | boost | 42 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2638 | 0.4% |
| Silent | block | 54 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2793 | 0.4% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Mean | All | Bare | Off | Boost | Future |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 18.8% (34/181) | 0.8% (2/238) | 2.2% (5/225) | 0.9% (2/228) | 0.9% (2/227) | 0.9% (2/228) | 11.3% (27/239) | 0.4% (1/225) |
| THRASH | 39.7% | 15.4% (4/26) | 40.5% (15/37) | 44.1% (15/34) | 36.7% (18/49) | 58.8% (20/34) | 57.5% (23/40) | 26.8% (11/41) | 30.8% (12/39) |
| BLOODLETTING | 57.3% | 40.6% (69/170) | 75.8% (166/219) | 72.3% (162/224) | 71.9% (166/231) | 32.3% (80/248) | 64.1% (139/217) | 73.0% (168/230) | 71.4% (155/217) |
| STOKE | 49.7% | 10.5% (2/19) | 44.2% (19/43) | 39.0% (16/41) | 51.7% (15/29) | 40.0% (16/40) | 50.0% (15/30) | 47.7% (21/44) | 36.7% (11/30) |
| MASTER_PLANNER | 15.2% | 15.4% (4/26) | 3.8% (1/26) | 4.5% (1/22) | 11.1% (2/18) | 0.0% (0/32) | 4.5% (1/22) | 3.4% (1/29) | 4.5% (1/22) |
| CORROSIVE_WAVE | 13.0% | 26.7% (4/15) | 54.2% (13/24) | 56.5% (13/23) | 59.3% (16/27) | 19.2% (5/26) | 25.9% (7/27) | 48.1% (13/27) | 71.4% (15/21) |
| GRAND_FINALE | 3.7% | 0.0% (0/13) | 24.0% (6/25) | 30.0% (6/20) | 20.0% (3/15) | 55.0% (11/20) | 32.0% (8/25) | 14.3% (3/21) | 16.0% (4/25) |
| PREPARED | 37.7% | 35.8% (172/481) | 55.7% (284/510) | 57.9% (294/508) | 60.1% (309/514) | 36.4% (215/591) | 43.6% (228/523) | 55.2% (278/504) | 59.4% (307/517) |
| ACROBATICS | 45.0% | 34.6% (53/153) | 50.8% (92/181) | 46.0% (80/174) | 42.6% (75/176) | 12.1% (21/173) | 33.9% (60/177) | 56.4% (101/179) | 45.1% (78/173) |
| ADRENALINE | 76.0% | 27.8% (5/18) | 58.3% (14/24) | 69.2% (18/26) | 55.6% (10/18) | 58.6% (17/29) | 71.4% (15/21) | 38.1% (8/21) | 61.3% (19/31) |
| ENVENOM | 28.1% | 38.9% (7/18) | 7.7% (1/13) | 0.0% (0/14) | 0.0% (0/18) | 4.5% (1/22) | 0.0% (0/11) | 20.0% (2/10) | 11.8% (2/17) |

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

The training split is fixed in [the protocol](spirejoy/GRAPH73_PLAN.md). Prepare the scratch parents and the development screen actor. The development screen uses the main pretraining checkpoint. Only the first 64 batches and optimizer state of each matching scratch parent are restored.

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
uv run --locked --with torch python g70_train.py full 3
uv run --locked python g71_schedule.py
uv run --locked --with torch python g71_train.py terminal 2
uv run --locked python g72_schedule.py
uv run --locked --with torch python g72_train.py full 2
mkdir -p runs/g73
printf '%s' '{"coefficients": [4.800000190734863, 0.0, 0.0, 0.0, 3.200000047683716, 0.0, 0.0, 0.0, 0.0, 0.0]}' > runs/g73/boost.json
for arm in full mean all win bare future; do
  uv run --locked --with torch python g73_train.py "$arm" 2
done
uv run --locked python g73_eval.py 6 full mean all win bare future base prior boost off block
uv run --locked python g73_cross.py 4
uv run --locked python g73_review.py 3 full win mean all prior off bare future boost
uv run --locked python g73_review.py merge
uv run --locked python g73_follow.py 3
uv run --locked python g73_panel.py 3
uv run --locked python g73_unpicked.py 2
uv run --locked --with torch python g73_probe.py
uv run --locked --with torch python g73_rare.py
uv run --locked python g73_repeat.py 3
uv run --locked python g73_windows.py
uv run --locked python g73_wins.py
uv run --locked python g73_picks.py
uv run --locked --with torch python g73_audit.py
uv run --locked --with torch python g73_report.py
uv run --locked python g73_release.py
~~~

The local Apple Silicon archive at `runs/g73/Scratch73.zip` includes a CPU runner, frozen weights, provenance and evidence. The release check extracts it and verifies the first evaluation opening for both heroes under each setting. This repository contains code and aggregate results. The live advisor is unchanged.
