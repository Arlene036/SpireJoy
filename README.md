# SpireJoy · Scratch 72

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the evaluation policy divides the probability of taking a card among the cards on offer.

**Research checkpoint.** Full and the win-only control each finished 0 of 2,000 runs. Full cleared the first boss 155 times on Ironclad and 56 times on Silent, compared with 39 and 22 for win only. The conditional highlight rate is undefined. A wider combat search produced one Ironclad win below the independent highlight cutoff. It did not repeat in 64 new streams on that opening. No model was deployed.

All 1,279 options at 320 main fine-tuning reward forks failed to finish the game. This left no within-menu victory contrast at those decisions. The graph shifted the first choice on 1,410 of 7,802 Ironclad menus and 879 of 6,005 Silent menus. These are direct effects on fixed inputs. Training without a graph cleared the first boss 158 and 75 times respectively. Evidence for learned graph benefits is inconclusive.


At four times the graph weight, the policy took Master Planner on 4 of 18 offers. It never played the card across 35 legal decision points. An [all-action replay](spirejoy/results/graph72-unpicked.json) of the 14 original offers found attributable follow-up effects in 3 of 112 continuations that selected the card. These post-hoc probes supplied no training data.

[Evaluation report in Chinese](spirejoy/GRAPH72.md) · [Training protocol](spirejoy/GRAPH72_PLAN.md) · [Paired results](spirejoy/results/graph72.json) · [Menu interventions](spirejoy/results/graph72-panel.json) · [Code](spirejoy/g72_train.py)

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

$W$ is full-run victory. Bridge replaces $W$ throughout fine-tuning with $W/2+(W_1+W_2)/4$, using indicators for the first two boss clears. There is no reward for following the graph, picking a named card, skipping, keeping a small deck or retaining HP. The independent [Pulse](spirejoy/pulse_reward.py) diagnostic applies only to the final two boss fights of a winning run. No human ratings were collected for these runs.

Stage one uses 64 batches of 32 runs from floor one with the additive graph and a one-turn search. Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. All eight training arms share a schedule. Second-act reward resets use the first eligible reward. Prefix moves receive no gradient. Only two Ironclad openings and one Silent opening supply winning routes for the final battle resets. Success after a reset never counts as a held-out win.

The [optimizer](spirejoy/g72_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples a continuation for every legal choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. Full pays both terms below, scaled by the draft weight of 0.30. Gate and Rank each retain one term. Free drops both. Spread instead pays 0.01 times the squared excess neural logit range above two before applying the draft weight.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint with the same evaluation settings. Bare never uses the graph. Win uses victory alone with the same regularization as Full. Bridge also credits progress through the first two bosses. Off removes the graph at inference and Boost quadruples its weight. Block changes combat search. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 39 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1803 | 24.6% |
| Ironclad | base | 136 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2356 | 0.7% |
| Ironclad | full | 155 | 8 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2418 | 0.7% |
| Ironclad | spread | 87 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2048 | 12.2% |
| Ironclad | free | 181 | 6 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2499 | 1.4% |
| Ironclad | gate | 159 | 9 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2438 | 0.7% |
| Ironclad | rank | 154 | 9 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2415 | 0.7% |
| Ironclad | bare | 158 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2305 | 0.7% |
| Ironclad | off | 138 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2371 | 0.7% |
| Ironclad | boost | 137 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2328 | 0.7% |
| Ironclad | bridge | 121 | 7 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2348 | 0.7% |
| Ironclad | block | 174 | 3 | 0.1% (1/1000) | 0.0% (0/1) | 0.0% (0/1000) | 0.241 | 0.7% |
| Silent | win | 22 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2029 | 24.9% |
| Silent | base | 36 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2644 | 0.6% |
| Silent | full | 56 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.275 | 0.6% |
| Silent | spread | 44 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2482 | 11.7% |
| Silent | free | 55 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2816 | 1.4% |
| Silent | gate | 42 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2825 | 0.5% |
| Silent | rank | 42 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2726 | 0.6% |
| Silent | bare | 75 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2857 | 0.5% |
| Silent | off | 38 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2705 | 0.6% |
| Silent | boost | 38 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2692 | 0.5% |
| Silent | bridge | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2653 | 0.7% |
| Silent | block | 38 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2739 | 0.3% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Spread | Bare | Off | Boost | Bridge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 21.3% (35/164) | 1.9% (4/210) | 15.8% (28/177) | 0.5% (1/201) | 1.0% (2/210) | 13.6% (26/191) | 3.1% (6/192) |
| THRASH | 39.7% | 33.3% (5/15) | 33.3% (16/48) | 28.6% (8/28) | 72.7% (32/44) | 65.1% (28/43) | 22.2% (10/45) | 44.9% (22/49) |
| BLOODLETTING | 57.3% | 37.6% (70/186) | 74.4% (180/242) | 48.7% (91/187) | 29.3% (73/249) | 66.4% (154/232) | 68.1% (162/238) | 71.2% (158/222) |
| STOKE | 49.7% | 15.0% (3/20) | 61.9% (26/42) | 47.6% (10/21) | 45.5% (15/33) | 63.2% (24/38) | 43.9% (18/41) | 60.6% (20/33) |
| MASTER_PLANNER | 15.2% | 24.0% (6/25) | 0.0% (0/14) | 14.3% (2/14) | 0.0% (0/25) | 0.0% (0/19) | 22.2% (4/18) | 0.0% (0/17) |
| CORROSIVE_WAVE | 13.0% | 23.5% (4/17) | 50.0% (11/22) | 43.5% (10/23) | 16.1% (5/31) | 36.4% (8/22) | 61.9% (13/21) | 68.0% (17/25) |
| GRAND_FINALE | 3.7% | 21.4% (3/14) | 18.8% (3/16) | 12.5% (2/16) | 28.0% (7/25) | 16.7% (2/12) | 7.7% (1/13) | 16.7% (3/18) |
| PREPARED | 37.7% | 34.3% (168/490) | 57.5% (314/546) | 43.8% (221/504) | 31.8% (187/588) | 50.0% (259/518) | 57.0% (299/525) | 62.1% (310/499) |
| ACROBATICS | 45.0% | 32.4% (55/170) | 43.8% (85/194) | 47.7% (95/199) | 11.5% (24/209) | 29.9% (60/201) | 54.2% (104/192) | 51.5% (100/194) |
| ADRENALINE | 76.0% | 40.0% (4/10) | 86.7% (13/15) | 35.3% (6/17) | 91.3% (21/23) | 81.8% (9/11) | 68.8% (11/16) | 76.5% (13/17) |
| ENVENOM | 28.1% | 46.7% (7/15) | 11.5% (3/26) | 33.3% (6/18) | 0.0% (0/27) | 5.0% (1/20) | 31.8% (7/22) | 0.0% (0/23) |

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

The training split is fixed in [the protocol](spirejoy/GRAPH72_PLAN.md). Prepare the scratch parents and the development screen actor. The development screen uses the main pretraining checkpoint. Only the first 64 batches and optimizer state of each matching scratch parent are restored.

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
for arm in full free gate rank spread win bare bridge; do
  uv run --locked --with torch python g72_train.py "$arm" 2
done
uv run --locked python g72_eval.py 6 full win bare spread bridge free gate rank base prior off boost block
uv run --locked python g72_review.py 3 full win bare off spread bridge base boost
uv run --locked python g72_review.py merge
uv run --locked python g72_follow.py 3
uv run --locked python g72_panel.py 3
uv run --locked python g72_unpicked.py 2
uv run --locked python g72_pressure.py
uv run --locked python g72_repeat.py 3
uv run --locked python g72_windows.py
uv run --locked python g72_wins.py
uv run --locked python g72_picks.py
uv run --locked --with torch python g72_audit.py
uv run --locked --with torch python g72_gradient.py 2
uv run --locked --with torch python g72_report.py
uv run --locked python g72_release.py
~~~

The local Apple Silicon archive at `runs/g72/Scratch72.zip` includes a CPU runner, frozen weights, provenance and evidence. The release check extracts it and verifies the first evaluation opening for both heroes under each setting. This repository contains code and aggregate results. The live advisor is unchanged.
