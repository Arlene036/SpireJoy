# SpireJoy · Scratch 76

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Offline research checkpoint.** Full and the episode-only Strict control both won 0 of 1,000 fresh runs per hero. Neither has a measurable highlight share among victories. The pure victory baseline received no winning returns and made zero optimizer updates. In the [paired boss test](spirejoy/results/graph76-exam.json), Full won 239 of 512 fights and Strict won 244. The [tower exchange](spirejoy/results/graph76-swap.json) and [search sensitivity study](spirejoy/results/graph76-search.json) isolate how build, combat and search affect the decisions.

Graph offsets changed the top-ranked card in about 66% of eligible Ironclad menus and 56% of Silent menus. With the offset removed, the [network's probability mass on graph leaders](spirejoy/results/graph76-alignment.json) was close to that of a policy trained without graph offsets. Results cover one initialization. Highlight counts use an independent rule proxy. There are no blind human ratings for this run.

[Evaluation report in Chinese](spirejoy/GRAPH76.md) · [Training protocol](spirejoy/GRAPH76_PLAN.md) · [Paired results](spirejoy/results/graph76.json) · [Menu interventions](spirejoy/results/graph76-panel.json) · [Code](spirejoy/g76_train.py)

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
 Full        random policy      →   J / 2        →   (J + W)/2  + local loss*
 Strict      same as Full       →   J / 2        →   (J + W)/2
 Combat      same initial net   →   W            →   W          + local loss*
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

 * Separate combat loss, stage 2 only, selected boss starts only
   [initial decision] [later choices] [fight ends] | rest of run
           |                 |             |           no local loss
    all legal branches    paired paths     Y = fight cleared
           |                 |
        Y_i − Σp_j Y_j     Y_a − Y_b
                clipped PPO → combat + shared parameters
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

The [optimizer](spirejoy/g76_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All six fine-tuning arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Full uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term runs during fine-tuning. Both trials may agree by chance.

Full, Free, Bare and Combat also use a separate clipped PPO loss with weight 0.55 for the current fight at boss restarts. The first fork centers the binary fight outcome under the sampling policy. Other fight decisions use the paired difference in clear outcomes. Credit ends at the fight boundary. Strict disables this term while keeping the same training starts and initial weights. Combat applies this term alongside run victory without the joy objective.

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint. Bare never uses the graph. Win uses victory alone with the same regularization as Full. Free removes the early draft penalty. Strict is the episode-only joy control. Off removes the graph at inference and Boost quadruples its weight. Old changes only the combat search. The comparison covers one training seed. One Strict Ironclad run reached the turn cap, reproduced on replay and counts as a loss. Highlights are evaluated only on victories. A dash indicates no wins.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 62 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1799 | 24.7% |
| Ironclad | base | 71 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.201 | 9.6% |
| Ironclad | free | 150 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2398 | 0.3% |
| Ironclad | full | 95 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2085 | 8.3% |
| Ironclad | bare | 79 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1961 | 6.7% |
| Ironclad | strict | 101 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2098 | 8.7% |
| Ironclad | combat | 60 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1808 | 24.7% |
| Ironclad | off | 68 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.206 | 8.7% |
| Ironclad | boost | 93 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2071 | 8.3% |
| Ironclad | old | 72 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2017 | 8.3% |
| Silent | win | 19 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2053 | 24.9% |
| Silent | base | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2343 | 9.3% |
| Silent | free | 48 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2767 | 0.3% |
| Silent | full | 41 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2399 | 8.0% |
| Silent | bare | 27 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2287 | 6.3% |
| Silent | strict | 44 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2415 | 8.9% |
| Silent | combat | 32 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2091 | 24.3% |
| Silent | off | 33 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2388 | 8.0% |
| Silent | boost | 41 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2392 | 8.2% |
| Silent | old | 21 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2353 | 8.9% |

Full skipped 8.3% of Ironclad and 8.0% of Silent card rewards. Free had higher mean J and cleared Act 1 more often, yet skipped just 0.3% for each hero. Mean J is an imperfect proxy for building a deck that feels good to play.

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Free | Bare | Off | Boost | Strict | Combat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 23.1% (43/186) | 18.5% (38/205) | 0.0% (0/236) | 13.3% (26/195) | 14.8% (30/203) | 22.9% (46/201) | 21.8% (43/197) | 22.9% (43/188) |
| THRASH | 39.7% | 13.6% (3/22) | 10.3% (3/29) | 42.1% (16/38) | 33.3% (9/27) | 38.5% (10/26) | 20.7% (6/29) | 14.7% (5/34) | 25.0% (6/24) |
| BLOODLETTING | 57.3% | 32.0% (57/178) | 54.8% (102/186) | 76.3% (167/219) | 39.4% (71/180) | 44.7% (84/188) | 52.1% (99/190) | 52.5% (96/183) | 35.6% (64/180) |
| STOKE | 49.7% | 4.2% (1/24) | 28.0% (7/25) | 58.5% (24/41) | 28.0% (7/25) | 36.4% (8/22) | 29.6% (8/27) | 40.9% (9/22) | 8.7% (2/23) |
| MASTER_PLANNER | 15.2% | 31.6% (6/19) | 12.5% (2/16) | 0.0% (0/15) | 16.7% (4/24) | 0.0% (0/22) | 18.8% (3/16) | 20.0% (5/25) | 50.0% (9/18) |
| CORROSIVE_WAVE | 13.0% | 38.5% (5/13) | 61.1% (11/18) | 68.8% (11/16) | 50.0% (11/22) | 52.6% (10/19) | 60.0% (12/20) | 52.4% (11/21) | 40.0% (8/20) |
| GRAND_FINALE | 3.7% | 4.2% (1/24) | 14.7% (5/34) | 13.3% (4/30) | 15.4% (4/26) | 19.2% (5/26) | 12.9% (4/31) | 21.4% (6/28) | 12.0% (3/25) |
| PREPARED | 37.7% | 33.0% (154/466) | 52.4% (261/498) | 72.7% (387/532) | 40.7% (209/514) | 44.5% (225/506) | 52.6% (264/502) | 53.2% (274/515) | 36.2% (175/483) |
| ACROBATICS | 45.0% | 33.9% (57/168) | 49.4% (81/164) | 55.1% (98/178) | 36.2% (59/163) | 38.5% (67/174) | 47.6% (79/166) | 53.2% (91/171) | 34.3% (58/169) |
| ADRENALINE | 76.0% | 11.1% (1/9) | 40.0% (8/20) | 70.6% (12/17) | 50.0% (10/20) | 59.1% (13/22) | 47.8% (11/23) | 47.1% (8/17) | 20.0% (3/15) |
| ENVENOM | 28.1% | 40.0% (8/20) | 17.6% (3/17) | 9.1% (2/22) | 35.0% (7/20) | 0.0% (0/19) | 44.4% (8/18) | 47.6% (10/21) | 37.5% (9/24) |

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

The [protocol](spirejoy/GRAPH76_PLAN.md) fixes the two stages. The recipe restores each arm's own 64-batch self-play checkpoint and optimizer state. The development run creates these checkpoints from random initialization.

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
uv run --locked python g76_eval.py 4 full strict combat win free bare base prior off boost old
uv run --locked python g76_exam.py 4
uv run --locked --with torch python g76_search.py 2
uv run --locked python g76_swap.py 4
uv run --locked python g76_panel.py 3
uv run --locked --with torch python g76_gate.py
uv run --locked --with torch python g76_alignment.py
uv run --locked python g76_settlement.py 2
uv run --locked python g76_wins.py
uv run --locked python g76_picks.py
uv run --locked python g76_cases.py
uv run --locked --with torch python g76_report.py
uv run --locked python g76_release.py
~~~

The local Apple Silicon archive at `runs/g76/Scratch76.zip` includes a CPU runner, frozen weights and aggregate evidence. Its release test extracts the package and replays one opening per hero and setting. The repository contains code and aggregate results. The live advisor is unchanged.
