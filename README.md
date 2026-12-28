# SpireJoy · Scratch 78

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Research checkpoint.** Neither hero cleared A10 in 1,000 independent starts. Ironclad cleared Act 1 in 107 runs and Act 2 in two. Silent cleared Act 1 in 38 and Act 2 in none. The fraction of satisfying wins among victories is undefined. No human evaluation was run.

All 43 victories in the main fine-tuning trajectories came from final-battle restarts. The victory term changed the direct reward gradient on six of 320 swept draft menus, all at late restarts. On the fixed 512-battle regression panel the main policy won 244 fights and the matched joy-only control won 248. Endgame practice has yet to produce victories from floor one.

[Evaluation report in Chinese](spirejoy/GRAPH78.md) · [Training protocol](spirejoy/GRAPH78_PLAN.md) · [Paired results](spirejoy/results/graph78.json) · [Menu interventions](spirejoy/results/graph78-panel.json) · [Code](spirejoy/g78_train.py)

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
 Full        random policy      →   J / 2        →   (J + W)/2
 Joy         same as Full       →   J / 2        →   J / 2
 Bare        graph off          →   J / 2        →   (J + W)/2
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

Stage two uses 32 batches of 32 trajectories. Half start on floor one. For each hero, the other half restart at an Act 2 draft, an Act 2 boss, a late draft and a point in the final battle. The last two move earlier as training progresses. Restart prefixes come from our own simulator runs and supply no gradient. Terminal practice uses successful continuations from just one opening per hero. Joy uses that same selection with the explicit victory term removed. Draft ranking temperature is 0.35.

The [optimizer](spirejoy/g78_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All four training arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Full uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term runs during fine-tuning. Both trials may agree by chance.

Search affects sampling and the reconstructed PPO log probabilities. It supplies no separate imitation loss.

## Independent floor-one evaluation

All settings use the same 1,000 held-out openings per hero. Full adds W after pretraining and Joy continues with J/2. Win uses W throughout. Base stops after the first stage. Strict uses the original mixture of restart positions. Cold and Sharpen lower the combat temperature for Full and Strict to 0.3. Off and Boost remove or quadruple the graph bias during inference. Bare trains with no graph. Turn caps count as losses. A dash marks an empty denominator. Results use one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 48 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1819 | 24.8% |
| Ironclad | base | 96 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2003 | 9.8% |
| Ironclad | strict | 96 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2042 | 9.2% |
| Ironclad | joy | 97 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2036 | 9.5% |
| Ironclad | full | 107 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2078 | 8.7% |
| Ironclad | sharpen | 112 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.21 | 8.6% |
| Ironclad | cold | 120 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2142 | 8.8% |
| Ironclad | off | 95 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1997 | 8.5% |
| Ironclad | boost | 99 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2057 | 8.9% |
| Ironclad | bare | 70 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1941 | 7.7% |
| Silent | win | 15 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2036 | 24.3% |
| Silent | base | 27 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2364 | 9.1% |
| Silent | strict | 46 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2401 | 9.0% |
| Silent | joy | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2385 | 9.1% |
| Silent | full | 38 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2465 | 8.7% |
| Silent | sharpen | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2464 | 8.3% |
| Silent | cold | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2495 | 8.5% |
| Silent | off | 38 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2452 | 8.8% |
| Silent | boost | 33 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2444 | 8.9% |
| Silent | bare | 26 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2418 | 6.6% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Joy | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 21.0% (37/176) | 13.8% (26/189) | 16.6% (31/187) | 16.5% (32/194) | 13.5% (26/193) | 19.9% (40/201) | 18.5% (39/211) |
| THRASH | 39.7% | 5.9% (1/17) | 12.9% (4/31) | 17.2% (5/29) | 15.6% (5/32) | 31.0% (9/29) | 18.2% (4/22) | 25.0% (10/40) |
| BLOODLETTING | 57.3% | 39.9% (71/178) | 57.1% (116/203) | 59.2% (119/201) | 60.7% (128/211) | 42.8% (83/194) | 59.2% (119/201) | 59.1% (117/198) |
| STOKE | 49.7% | 13.6% (3/22) | 25.6% (10/39) | 35.5% (11/31) | 24.3% (9/37) | 31.2% (10/32) | 13.2% (5/38) | 12.0% (3/25) |
| MASTER_PLANNER | 15.2% | 46.7% (7/15) | 30.8% (4/13) | 26.7% (4/15) | 36.8% (7/19) | 23.8% (5/21) | 46.7% (7/15) | 28.6% (4/14) |
| CORROSIVE_WAVE | 13.0% | 44.4% (8/18) | 42.9% (12/28) | 68.0% (17/25) | 52.0% (13/25) | 23.1% (6/26) | 52.0% (13/25) | 39.3% (11/28) |
| GRAND_FINALE | 3.7% | 21.4% (3/14) | 25.0% (6/24) | 27.8% (5/18) | 15.4% (4/26) | 47.8% (11/23) | 25.0% (6/24) | 12.5% (3/24) |
| PREPARED | 37.7% | 31.7% (144/454) | 49.9% (247/495) | 48.5% (253/522) | 49.4% (253/512) | 40.7% (208/511) | 48.1% (240/499) | 50.8% (264/520) |
| ACROBATICS | 45.0% | 36.8% (60/163) | 42.8% (77/180) | 44.9% (79/176) | 50.5% (96/190) | 33.5% (63/188) | 53.8% (106/197) | 45.5% (85/187) |
| ADRENALINE | 76.0% | 32.0% (8/25) | 32.1% (9/28) | 40.0% (8/20) | 41.2% (7/17) | 52.6% (10/19) | 41.2% (7/17) | 45.2% (14/31) |
| ENVENOM | 28.1% | 53.8% (7/13) | 56.2% (9/16) | 45.5% (5/11) | 55.0% (11/20) | 18.8% (3/16) | 63.2% (12/19) | 42.9% (6/14) |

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

The [protocol](spirejoy/GRAPH78_PLAN.md) fixes the two stages. The recipe restores each arm's own 64-batch self-play checkpoint and optimizer state. The development run creates these checkpoints from random initialization.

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
uv run --locked --with torch python g77_train.py full 3
uv run --locked python g78_front.py 8
uv run --locked python g78_schedule.py
for arm in full joy win bare; do
  uv run --locked --with torch python g78_train.py "$arm" 3
done
uv run --locked python g78_eval.py 4 full joy win strict bare off boost base cold sharpen prior
uv run --locked python g78_exam.py 4
uv run --locked python g78_distance.py 4
uv run --locked python g78_repeat.py 3
uv run --locked python g78_panel.py 3
uv run --locked --with torch python g78_gate.py
uv run --locked --with torch python g78_alignment.py
uv run --locked python g78_settlement.py 2
uv run --locked python g78_wins.py
uv run --locked python g78_picks.py
uv run --locked python g78_cases.py
uv run --locked --with torch python g78_report.py
uv run --locked python g78_release.py
~~~

The local Apple Silicon archive at `runs/g78/Scratch78.zip` includes a CPU runner, frozen weights and aggregate evidence. Its release test extracts the package and replays one opening per hero and setting. The repository contains code and aggregate results. The live advisor is unchanged.
