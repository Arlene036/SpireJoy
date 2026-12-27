# SpireJoy · Scratch 71

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the evaluation policy divides the probability of taking a card among the cards on offer.

In 1,000 matched starts per hero, Full cleared the first boss 79 times as Ironclad and 25 as Silent. The terminal-only two-stage policy cleared it 87 and 44 times. The win-only control cleared it 57 and 13 times. None of these three policies won a run. The conditional highlight rate is undefined. These are experimental checkpoints for offline analysis.

Only one initialization was tested. The win-only policy had zero informative updates in its first 64 batches. The budgets match in episodes and batches, while the number of actual optimizer steps differs. All 1,280 draft continuations for Full in stage two ended without a victory. The local target changed the highest-return set on 52 of 320 menus. Only 3 of 128 second-act restart menus allowed every option to reach all three fights. This makes it difficult to distinguish slower setups from early deaths.

A [factorial replay](spirejoy/results/graph71-swap.json) swapped the policies used for reward drafts, other build decisions and combat. In 12,000 additional runs, substituting the fine-tuned draft policy lowered the first-boss clear rate for Ironclad by 7.5 percentage points on average across the other four settings. A paired 95% interval runs from −9.0 to −5.9 points. The corresponding interval for Silent includes zero. Turning off the graph changes the preferred card in 36.6% of eligible Ironclad menus and 41.2% of eligible Silent menus in a [separate fork panel](spirejoy/results/graph71-panel.json). Lasting alignment after removing the graph remains uncertain.

[Evaluation report in Chinese](spirejoy/GRAPH71.md) · [Training protocol](spirejoy/GRAPH71_PLAN.md) · [Paired results](spirejoy/results/graph71.json) · [Menu interventions](spirejoy/results/graph71-panel.json) · [Code](spirejoy/g71_train.py)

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
           First 3 fights after a swept draft → E3
           Run outcome → W

             Random seed 561216     Stage 1 (64)     Stage 2 (32)
 Full        random policy      →   J / 2        →   W/2 + (J + E3)/4 at draft forks
                                                     (J + W)/2 elsewhere
 Terminal    same initial net   →   J / 2        →   (J + W)/2 everywhere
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

$W$ is full-run victory. At a swept reward draft, Full and Bare use

$$
E_3=\frac{1}{9}\sum_{i=1}^3(C_i+F_i+E_i),\qquad R_{\mathrm{draft}}=W/2+(J+E_3)/4
$$

These terms refer to the next three fights. Unreached fights contribute zero. The [window](spirejoy/g71_credit.py) reweights existing events in J and favors survival. Bridge replaces $W$ throughout fine-tuning with $W/2+(W_1+W_2)/4$, using separate indicators for the first two boss clears. Terminal uses the regular fine-tuning return at every decision. There is no reward for following the graph, picking a named card, skipping, keeping a small deck or retaining HP. The independent [Pulse](spirejoy/pulse_reward.py) diagnostic applies only to the final two boss fights of a winning run. These automated measures have no human validation in this experiment.

Stage one uses 64 batches of 32 runs from floor one with the additive graph and a one-turn search. Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. All five training arms see the same stage-two start schedule. Replayed prefix moves receive no gradient. Only two Ironclad openings and one Silent opening supply winning routes for the final battle resets. Success after a reset is never counted as a held-out win.

The [optimizer](spirejoy/g69_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples a continuation for every legal choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two regularizes excessive neural logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint with the same evaluation settings. Bare never uses the graph. Terminal keeps the run-level return at draft forks. Full and Bare add local evidence at those forks. Bridge also credits progress through the first two bosses. Off removes the graph at inference. Block changes combat search. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 57 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1786 | 25.4% |
| Ironclad | base | 159 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2348 | 0.5% |
| Ironclad | full | 79 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2176 | 9.0% |
| Ironclad | terminal | 87 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2147 | 10.3% |
| Ironclad | bare | 82 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1993 | 11.5% |
| Ironclad | off | 72 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2144 | 8.3% |
| Ironclad | bridge | 98 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2173 | 11.8% |
| Ironclad | block | 106 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2221 | 7.5% |
| Silent | win | 13 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2011 | 23.6% |
| Silent | base | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2599 | 0.5% |
| Silent | full | 25 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2503 | 6.9% |
| Silent | terminal | 44 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2512 | 8.2% |
| Silent | bare | 42 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2379 | 9.8% |
| Silent | off | 27 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2523 | 6.9% |
| Silent | bridge | 40 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2478 | 10.3% |
| Silent | block | 41 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2517 | 6.5% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Terminal | Bare | Off | Bridge |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 21.3% (37/174) | 13.7% (28/205) | 12.8% (27/211) | 15.7% (31/198) | 8.9% (17/190) | 16.6% (32/193) |
| THRASH | 39.7% | 15.8% (3/19) | 30.3% (10/33) | 21.1% (4/19) | 53.3% (16/30) | 51.6% (16/31) | 33.3% (10/30) |
| BLOODLETTING | 57.3% | 37.6% (68/181) | 74.5% (143/192) | 58.6% (116/198) | 33.0% (62/188) | 64.6% (122/189) | 65.5% (133/203) |
| STOKE | 49.7% | 4.8% (1/21) | 42.9% (12/28) | 27.3% (6/22) | 52.2% (12/23) | 43.5% (10/23) | 21.4% (6/28) |
| MASTER_PLANNER | 15.2% | 30.8% (4/13) | 9.1% (2/22) | 16.7% (3/18) | 15.8% (3/19) | 0.0% (0/17) | 23.5% (4/17) |
| CORROSIVE_WAVE | 13.0% | 57.1% (12/21) | 64.3% (9/14) | 40.0% (6/15) | 17.6% (3/17) | 61.5% (8/13) | 46.7% (7/15) |
| GRAND_FINALE | 3.7% | 25.0% (3/12) | 33.3% (4/12) | 14.3% (3/21) | 25.0% (7/28) | 20.0% (3/15) | 23.5% (4/17) |
| PREPARED | 37.7% | 36.0% (169/470) | 52.5% (249/474) | 49.2% (246/500) | 32.2% (155/482) | 50.0% (238/476) | 47.7% (243/509) |
| ACROBATICS | 45.0% | 35.2% (56/159) | 55.8% (101/181) | 52.4% (97/185) | 27.6% (51/185) | 47.5% (84/177) | 55.7% (93/167) |
| ADRENALINE | 76.0% | 10.0% (1/10) | 36.4% (4/11) | 55.6% (10/18) | 37.5% (9/24) | 40.0% (4/10) | 75.0% (12/16) |
| ENVENOM | 28.1% | 57.1% (4/7) | 22.2% (2/9) | 50.0% (7/14) | 6.2% (1/16) | 0.0% (0/10) | 40.0% (4/10) |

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

The training split is fixed in [the protocol](spirejoy/GRAPH71_PLAN.md). Prepare the scratch parents and the development screen actor. The development screen uses the main pretraining checkpoint. Only the first 64 batches and optimizer state of each matching scratch parent are restored.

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
for arm in full terminal win bare bridge; do
  uv run --locked --with torch python g71_train.py "$arm" 3
done
uv run --locked python g71_eval.py 6 full terminal win bare bridge base prior off block
uv run --locked python g71_review.py 3 full terminal win bare bridge off
uv run --locked python g71_review.py merge
uv run --locked python g71_follow.py 3
uv run --locked python g71_panel.py 3
uv run --locked python g71_effect.py
uv run --locked python g71_signal.py
uv run --locked python g71_windows.py
uv run --locked python g71_wins.py
uv run --locked python g71_picks.py
uv run --locked --with torch python g71_audit.py
uv run --locked --with torch python g71_report.py
uv run --locked python g71_swap.py 8
uv run --locked python g71_release.py
~~~

The Apple Silicon archive created locally at `runs/g71/Scratch71.zip` includes a CPU runner, frozen weights, provenance and evidence. The release check extracts it and verifies the first evaluation opening for both heroes under each setting. This repository contains code and aggregate results. The live advisor is unchanged.
