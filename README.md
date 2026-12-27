# SpireJoy · Scratch 77

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Research checkpoint.** With search disabled, the distilled combat network cleared 28 of 512 fixed boss fights, versus 4 without distillation. With search active this changed to 236 versus 244. The paired difference with search was −1.56 percentage points (95% interval −4.49 to +1.37). The two policies began from identical self-trained stage-one parameters and Adam state. About 89% of the reduction in imitation KL on 21,533 combat menus came from distinguishing action families, such as playing a card versus ending the turn.

Full reached 97 first-boss clears for Ironclad and 34 for Silent over 1,000 fresh A10 openings each. Neither hero cleared the run. The share of highlight wins among wins is undefined. No full-run victory occurred in Full's 1,024 fine-tuning trajectories or their selected forks, so the victory term supplied no learning signal. The pure victory control retained its initial weights. Results are from a simulator, with no human ratings used as training data. The live advisor remains unchanged.

[Evaluation report in Chinese](spirejoy/GRAPH77.md) · [Training protocol](spirejoy/GRAPH77_PLAN.md) · [Paired results](spirejoy/results/graph77.json) · [Menu interventions](spirejoy/results/graph77-panel.json) · [Code](spirejoy/g77_train.py)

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
             Build head z                       Combat head u
                /      \                               |
        softmax(z)    z + graph bias g          public search bonus
            |             |                    clip((Q_i − max Q)/12, −9, 0)
        total take    softmax over cards at T         |
            |             |                    softmax(u + bonus)
            |─────── × ───┘
      [skip]      [C+] [D] [E]

 Draft only. T = 1 in stage 1, T = 0.35 in stage 2 and evaluation.
 Non-card actions keep their softmax(z) probabilities.

 Block     U = RMSNorm(X)                        2 heads × 16
           Q = U Wq, K = U Wk, V = U Wv
           Y = X + SelfAttention(Q, K, V)
           H = Y + SwiGLU(RMSNorm(Y))            32 → 80 → 32
 Head      wᵀ SiLU(Wo option + Wg global + Wk kind + b) + c

REWARD     Completed combat logs → separate, fixed JoyRM → J
           Run outcome → W

             Random seed 561216     Stage 1 (64)     Stage 2 (32)
 Full        random policy      →   J / 2        →   (J + W)/2  + KL × 1.0*
 Light       same as Full       →   J / 2        →   (J + W)/2  + KL × 0.1*
 Strict      same as Full       →   J / 2        →   (J + W)/2
 Win only    same initial net   →   W            →   W
                                     |                |
                   paired PPO + all legal forks
                   stage 1   raw draft range penalty
                   stage 2   reference KL + combat range penalty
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

 * Auxiliary during stage 2, combat only
        Search bonus b                  Neural logits u
           softmax                         softmax
               └─ frozen target ─→ KL ←─ student ─┘
                                      |
                            Combat + shared block
   Sampling uses softmax(u + b). Network-only tests use softmax(u).
~~~

Each example bracket represents one token. Mutable card state, upgrades and repeated copies are represented alongside visible game entities. There are no action labels from people and no trained author policy. The fixed inputs include a vocabulary, static rule features, a directed graph and a public combat search. The simulator targets v0.111.0 and graph annotations target v0.115.0. Unmapped components may receive no signal.

The build head produces one score $z$ per legal action. For a card offer, let $A$ be the set of cards. The total probability of taking a card stays fixed when changing the graph at this menu. For $i\in A$,

$$
\pi_i=\left(\sum_{a\in A}\operatorname{softmax}(z)_a\right)\operatorname{softmax}_{A}((z+g)/T)_i.
$$

Each non-card option keeps its probability from $z$. Other build menus use $z$ alone. The graph adds $g_i=1.2\,\mathrm{gap}_i+0.8\,\mathrm{supply}_i$ for matching edges. Each term takes the strongest applicable match. An incoming match has gap $1/(1+n)$ for $n$ cards in the corresponding group. For an outgoing edge to a group with $m$ cards, supply is $m/(m+2)$. Graph scores never enter the reward.

For each legal combat action the evaluator samples three hidden worlds. It tries four continuations in each world this turn and follows the best one for up to two more turns with three trials per turn. It only executes the first choice. The local search uses a hand-coded battle heuristic, including immediate battle outcomes. Run victory is excluded from the main pretraining returns.

## Objective and data

[JoyRM](spirejoy/joyrm/settled30.py) measures realized combat events after each run, including losses. Each fight supplies bounded measures of effective burst damage $B$, resource conversion $C$, productive extra draws $F$ and repeated supported use $E$.

$$
J=\operatorname{mean}_{\mathrm{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

$$
R_{\mathrm{pre}}=J/2,\qquad R_{\mathrm{fine}}=(J+W)/2,\qquad R_{\mathrm{control}}=W
$$

$W$ is full-run victory. Episode rewards are computed once per run. No card name, human move, final HP, skip rate or deck size contributes to it.

Stage one uses 64 batches of 32 runs from floor one with ranking temperature 1 and a one-turn search. On informative batches we penalize the raw legal draft score range $d$ before graph projection by $0.30\times 0.03\,\mathbb E[(d-1.5)_+^2]$. The penalty treats all legal actions equally.

Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. The ranking temperature drops to 0.35. Each hero has two Act 2 draft prefixes and one boss prefix per act in Acts 1 and 2 per batch. No prefix action enters the loss. Successful continuations from a reset do not count as held-out victories.

The [optimizer](spirejoy/g77_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All six fine-tuning arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Full uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term runs during fine-tuning. Both trials may agree by chance.

For combat, the student sees the current tokens. Its auxiliary target comes from the simulator's short search. With search scores $b$, neural logits $u$ and all illegal actions masked, the additional loss is

$$
0.55\,\lambda\,\mathbb E_{\rm combat} D_{\rm KL}(\mathrm{softmax}(b)\Vert\mathrm{softmax}(u)).
$$

The teacher has no trainable parameters. The actor samples from $\mathrm{softmax}(u+b)$, so improved imitation can also amplify mistakes in search. Full uses $\lambda=1$, Light uses $0.1$ and Strict uses zero. They share the same self-trained pretraining weights, Adam state and first fine-tuning batch. The loss supplies no draft targets.

## Independent floor-one evaluation

All settings use the same 1,000 held-out openings per hero. Win uses the full-run outcome alone. Base stops after pretraining. Naked and Control turn off search for Full and Strict. Cold and Sharpen lower combat temperature to 0.3 with search. Off and Boost remove or quadruple the graph bias at inference. Bare and Free are historical auxiliary-loss controls with no graph or no early draft regularizer, respectively. Turn caps count as losses. A dash indicates an empty denominator. One training seed was used.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 54 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.185 | 24.5% |
| Ironclad | base | 88 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2047 | 9.4% |
| Ironclad | strict | 107 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2107 | 8.5% |
| Ironclad | light | 93 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2075 | 9.5% |
| Ironclad | full | 97 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2077 | 9.8% |
| Ironclad | control | 0 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1078 | 8.8% |
| Ironclad | naked | 0 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1267 | 9.5% |
| Ironclad | sharpen | 112 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.215 | 9.1% |
| Ironclad | cold | 103 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2118 | 10.0% |
| Ironclad | off | 73 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2032 | 10.2% |
| Ironclad | boost | 102 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2081 | 9.9% |
| Ironclad | free | 148 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2377 | 0.4% |
| Ironclad | bare | 66 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1992 | 7.2% |
| Silent | win | 24 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2019 | 24.6% |
| Silent | base | 24 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2316 | 10.4% |
| Silent | strict | 33 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2391 | 9.0% |
| Silent | light | 37 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2374 | 9.6% |
| Silent | full | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2398 | 9.8% |
| Silent | control | 0 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1092 | 9.3% |
| Silent | naked | 0 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1451 | 8.8% |
| Silent | sharpen | 46 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2466 | 9.2% |
| Silent | cold | 48 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2482 | 10.0% |
| Silent | off | 29 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2337 | 10.1% |
| Silent | boost | 31 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2376 | 9.7% |
| Silent | free | 52 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2803 | 0.4% |
| Silent | bare | 27 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2306 | 7.0% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Light | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 19.9% (36/181) | 14.9% (30/201) | 17.2% (35/204) | 15.1% (29/192) | 9.1% (16/176) | 17.9% (34/190) | 11.2% (23/205) |
| THRASH | 39.7% | 25.0% (5/20) | 26.3% (10/38) | 29.4% (10/34) | 28.1% (9/32) | 28.6% (8/28) | 21.9% (7/32) | 32.4% (12/37) |
| BLOODLETTING | 57.3% | 38.9% (81/208) | 53.6% (119/222) | 53.9% (130/241) | 52.2% (129/247) | 42.1% (101/240) | 47.9% (123/257) | 50.8% (126/248) |
| STOKE | 49.7% | 21.4% (6/28) | 14.3% (4/28) | 13.3% (4/30) | 32.1% (9/28) | 28.0% (7/25) | 19.4% (7/36) | 22.9% (8/35) |
| MASTER_PLANNER | 15.2% | 11.1% (1/9) | 35.7% (5/14) | 27.3% (3/11) | 7.1% (1/14) | 11.8% (2/17) | 13.3% (2/15) | 15.4% (2/13) |
| CORROSIVE_WAVE | 13.0% | 38.9% (7/18) | 44.4% (8/18) | 58.8% (10/17) | 45.0% (9/20) | 15.8% (3/19) | 44.4% (8/18) | 40.9% (9/22) |
| GRAND_FINALE | 3.7% | 23.1% (3/13) | 20.0% (4/20) | 5.0% (1/20) | 13.3% (2/15) | 16.7% (3/18) | 6.7% (1/15) | 5.6% (1/18) |
| PREPARED | 37.7% | 34.9% (166/476) | 51.0% (263/516) | 54.0% (273/506) | 52.0% (260/500) | 45.7% (226/495) | 50.3% (250/497) | 48.8% (265/543) |
| ACROBATICS | 45.0% | 38.2% (68/178) | 41.6% (87/209) | 37.4% (71/190) | 41.6% (77/185) | 32.8% (60/183) | 43.9% (83/189) | 52.2% (106/203) |
| ADRENALINE | 76.0% | 25.0% (3/12) | 53.3% (8/15) | 35.3% (6/17) | 37.5% (6/16) | 53.8% (7/13) | 43.8% (7/16) | 65.0% (13/20) |
| ENVENOM | 28.1% | 35.3% (6/17) | 23.5% (4/17) | 29.4% (5/17) | 27.8% (5/18) | 0.0% (0/14) | 31.2% (5/16) | 32.0% (8/25) |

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

The [protocol](spirejoy/GRAPH77_PLAN.md) fixes the two stages. The recipe restores each arm's own 64-batch self-play checkpoint and optimizer state. The development run creates these checkpoints from random initialization.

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
uv run --locked --with torch python g73_train.py full 3
uv run --locked python g74_mix.py
uv run --locked --with torch python g74_train.py prepare
uv run --locked --with torch python g74_train.py rank 3
uv run --locked python g75_pilot.py 8
uv run --locked --with torch python g75_train.py prepare
for arm in full free bare win; do
  uv run --locked --with torch python g75_train.py "$arm" 3
done
uv run --locked python g76_schedule.py
for arm in full strict combat win free bare; do
  uv run --locked --with torch python g76_train.py "$arm" 3
done
uv run --locked python g77_fork.py 7
for arm in full light; do
  uv run --locked --with torch python g77_train.py "$arm" 4
done
uv run --locked python g77_eval.py 4 full strict light naked control cold sharpen win free bare base prior off boost
uv run --locked python g77_exam.py 4
uv run --locked --with torch python g77_search.py 2
uv run --locked python g77_panel.py 3
uv run --locked --with torch python g77_gate.py
uv run --locked --with torch python g77_alignment.py
uv run --locked python g77_settlement.py 2
uv run --locked python g77_wins.py
uv run --locked python g77_picks.py
uv run --locked python g77_cases.py
uv run --locked --with torch python g77_report.py
uv run --locked python g77_challenge.py
uv run --locked python g77_release.py
~~~

The optional delayed-setup challenge uses the historical self-play replay from the shared setup above. Its intervention is strictly for evaluation.

The local Apple Silicon archive at `runs/g77/Scratch77.zip` includes a CPU runner, frozen weights and aggregate evidence. Its release test extracts the package and replays one opening per hero and setting. The repository contains code and aggregate results. The live advisor is unchanged.
