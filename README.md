# SpireJoy · Scratch 75

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Status.** No setting cleared an entire run in the paired test of 1,000 openings per hero. The share of highlights among wins is undefined. The main model cleared Act 1 on 98 Ironclad and 35 Silent starts, compared with 56 and 17 for the scratch win-only control. The checkpoint before fine-tuning already cleared 94 and 33. The comparison uses one initialization. No model has been deployed to the live advisor.

Early draft regularization kept alternatives available, but the unregularized control cleared Act 1 more often (158 and 58). In 320 fine-tuning draft forks, full-run victory changed the direct policy gradient on only four menus, all from one Ironclad opening. On [four fresh continuations per option](spirejoy/results/graph75-select.json), swapping skip probabilities within similar menus barely changed mean reward. The graph altered card rankings at inference. There is little evidence of retained alignment after removing it.

[Evaluation report in Chinese](spirejoy/GRAPH75.md) · [Training protocol](spirejoy/GRAPH75_PLAN.md) · [Paired results](spirejoy/results/graph75.json) · [Menu interventions](spirejoy/results/graph75-panel.json) · [Code](spirejoy/g75_train.py)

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
 Main        random policy      →   J / 2        →   (J + W)/2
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

$W$ is full-run victory. The actor receives a single terminal return. No card name, human move, final HP, skip rate or deck size contributes to it.

Stage one uses 64 batches of 32 runs from floor one with ranking temperature 1 and a one-turn search. On informative batches we penalize the raw legal draft score range $d$ before graph projection by $0.30\times 0.03\,\mathbb E[(d-1.5)_+^2]$. The penalty treats all legal actions equally.

Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. The ranking temperature drops to 0.35. Full replaces one second-act draft per hero per batch with a third-act draft. These late prefixes come from only one simulated winning opening per hero. No prefix action enters the loss. Successful continuations from a reset do not count as held-out victories.

The [optimizer](spirejoy/g73_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All five fine-tuning arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Full uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term only runs during fine-tuning. Two samples may agree by chance. The [replication check](spirejoy/results/graph75-retest.json) measures skip advantages again on four unused streams.

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint. Bare never uses the graph. Win uses victory alone with the same regularization as Full. Free removes the early draft penalty. Standard retains two second-act draft starts per hero per fine-tuning batch. Off removes the graph at inference and Boost quadruples its weight. Old changes only the combat search. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 56 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.181 | 25.6% |
| Ironclad | base | 94 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2025 | 9.4% |
| Ironclad | free | 158 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2353 | 0.3% |
| Ironclad | full | 98 | 6 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.206 | 9.6% |
| Ironclad | bare | 71 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1987 | 6.9% |
| Ironclad | standard | 102 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2055 | 8.8% |
| Ironclad | off | 85 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2006 | 9.3% |
| Ironclad | boost | 98 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2051 | 9.5% |
| Ironclad | old | 93 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2038 | 9.4% |
| Silent | win | 17 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2042 | 26.0% |
| Silent | base | 33 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2308 | 10.2% |
| Silent | free | 58 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2797 | 0.2% |
| Silent | full | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2342 | 10.3% |
| Silent | bare | 36 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2355 | 6.4% |
| Silent | standard | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.238 | 9.2% |
| Silent | off | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2339 | 9.8% |
| Silent | boost | 35 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2333 | 10.2% |
| Silent | old | 31 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2383 | 9.6% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Free | Bare | Off | Boost | Standard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 24.8% (50/202) | 13.5% (31/229) | 0.8% (2/236) | 11.3% (25/222) | 9.5% (22/232) | 17.0% (38/223) | 13.8% (31/225) |
| THRASH | 39.7% | 15.8% (3/19) | 13.0% (3/23) | 35.7% (15/42) | 28.6% (8/28) | 29.4% (5/17) | 13.3% (4/30) | 18.5% (5/27) |
| BLOODLETTING | 57.3% | 42.9% (76/177) | 55.2% (107/194) | 76.1% (175/230) | 42.0% (87/207) | 46.5% (86/185) | 54.7% (110/201) | 54.4% (105/193) |
| STOKE | 49.7% | 19.0% (4/21) | 26.7% (8/30) | 41.2% (14/34) | 30.0% (6/20) | 42.9% (12/28) | 37.5% (12/32) | 30.8% (8/26) |
| MASTER_PLANNER | 15.2% | 21.1% (4/19) | 35.7% (5/14) | 11.1% (3/27) | 11.8% (2/17) | 12.5% (3/24) | 35.7% (5/14) | 28.6% (6/21) |
| CORROSIVE_WAVE | 13.0% | 35.7% (5/14) | 46.2% (6/13) | 68.4% (13/19) | 40.9% (9/22) | 30.8% (4/13) | 60.0% (9/15) | 43.8% (7/16) |
| GRAND_FINALE | 3.7% | 23.1% (3/13) | 16.0% (4/25) | 9.5% (2/21) | 36.4% (8/22) | 9.5% (2/21) | 16.7% (4/24) | 15.0% (3/20) |
| PREPARED | 37.7% | 32.2% (171/531) | 50.8% (256/504) | 73.5% (411/559) | 40.0% (201/503) | 45.6% (227/498) | 50.2% (257/512) | 48.2% (252/523) |
| ACROBATICS | 45.0% | 36.1% (52/144) | 50.9% (82/161) | 49.1% (81/165) | 31.6% (50/158) | 29.8% (45/151) | 49.4% (76/154) | 52.2% (82/157) |
| ADRENALINE | 76.0% | 10.5% (2/19) | 30.0% (6/20) | 56.2% (9/16) | 44.4% (8/18) | 52.9% (9/17) | 33.3% (7/21) | 50.0% (9/18) |
| ENVENOM | 28.1% | 38.5% (5/13) | 47.1% (8/17) | 0.0% (0/20) | 21.7% (5/23) | 5.6% (1/18) | 43.8% (7/16) | 56.2% (9/16) |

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

The training split is fixed in [the protocol](spirejoy/GRAPH75_PLAN.md). Prepare the scratch parents and the development screen actor. The development screen uses the main pretraining checkpoint. The main training arms do not restore any of those weights. Standard reuses Full's first 64 batches, including optimizer state.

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
for arm in full free bare win standard; do
  uv run --locked --with torch python g75_train.py "$arm" 3
done
uv run --locked python g75_eval.py 4 full free win base prior bare standard off boost old
uv run --locked python g75_panel.py 3
uv run --locked python g75_cases.py
uv run --locked python g75_retest.py 4
uv run --locked python g75_near.py 3
uv run --locked --with torch python g75_pressure.py
uv run --locked --with torch python g75_gate.py
uv run --locked python g75_wins.py
uv run --locked python g75_picks.py
uv run --locked --with torch python g75_report.py
uv run --locked --with torch python g75_select.py
# Rebuild the independent diagnostic menus only if they are missing.
uv run --locked --with torch python g74_train.py full 3
uv run --locked python g74_panel.py 3
uv run --locked --with torch python g75_gradient.py 2
uv run --locked python g75_release.py
~~~

The local Apple Silicon archive at `runs/g75/Scratch75.zip` includes a CPU runner, frozen weights and aggregate evidence. Its release test extracts the package and replays one opening per hero and setting. The repository contains code and aggregate results. The live advisor is unchanged.
