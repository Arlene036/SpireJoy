# SpireJoy · Scratch 74

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 212,947 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Offline research checkpoint.** Full recorded 0/1,000 A10 wins per hero, as did the matched win-only control. The highlight fraction among victories is undefined. Pulse assesses endgame highlights independently of the training score. Neither measure establishes human satisfaction.

The main training run contains 2,554 draft continuations in stage two. All lost. Holding those menus and continuations fixed, removing victory from their returns leaves every direct draft gradient unchanged. Victory still affects combat and shared representations. Two of 320 menus became sensitive to victory in a separate late-start treatment. Win-only made zero updates during the first 64 batches.

A separate take readout leaves skip probability below 0.5% on average on both [held-out panels](spirejoy/results/graph74-audit.json). It lowers mean rule scores relative to the shared readout for both characters. Changing the combat search alone increases first-act clears from 109 to 155 for Ironclad and from 43 to 59 for Silent. Training uses one initialization. Only the Ironclad interval for this search comparison excludes zero.

Among 237 independent menus with different graph scores for the offered cards, 46 gave higher J to skipping on both initial continuation streams. In [four additional streams](spirejoy/results/graph74-retest.json), skipping still improved mean J on 35 of those menus. The model gave skipping roughly 0.34% probability both where it looked beneficial and where it looked harmful. The directed graph changed the most likely action on 2,334 of 7,082 Ironclad menus and 1,520 of 5,814 Silent menus during evaluation. This measures direct reranking. We found no clear evidence for a retained preference for the highest graph score once the graph was removed.

[Evaluation report in Chinese](spirejoy/GRAPH74.md) · [Training protocol](spirejoy/GRAPH74_PLAN.md) · [Paired results](spirejoy/results/graph74.json) · [Menu interventions](spirejoy/results/graph74-panel.json) · [Code](spirejoy/g74_train.py)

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
    /                          \                     |
 Take head t               Rank head z           Combat head u
    |                           |                    |
 softmax(t)              z + graph bias g      public search bonus
    |                        T, softmax         clip((Q_i − max Q)/12, −9, 0)
    |                       over cards               |
    ├─ total card mass ──────── ×              softmax(u + bonus)
    |                           |
 [skip] [other]           [C+] [D] [E]

 Draft only. T = 1 in stage 1, T = 0.35 in stage 2 and evaluation.
 Other build decisions use z directly. Graph inputs never change t.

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

Two readouts share the contextual build tokens. On a card reward, one predicts scores $t$ for how much probability to allocate to the entire set of cards $A$ and to each alternative such as skipping. The other predicts $z$ for ranking the cards. They start as exact copies. For $i\in A$ the resulting distribution is

$$
\pi_i=\left(\sum_{a\in A}\operatorname{softmax}(t)_a\right)\operatorname{softmax}_{A}((z+g)/T)_i.
$$

Each non-card option keeps its probability from $t$. Other build menus use $z$ alone. The graph adds $g_i=1.2\,\mathrm{gap}_i+0.8\,\mathrm{supply}_i$ for matching edges. Each term takes the strongest applicable match. An incoming match has gap $1/(1+n)$ for $n$ cards in the corresponding group. For an outgoing edge to a group with $m$ cards, supply is $m/(m+2)$. Graph scores never enter the reward.

For each legal combat action the evaluator samples three hidden worlds. It tries four continuations in each world this turn and follows the best one for up to two more turns. It only executes the first choice. The local search uses a hand-coded battle heuristic, including immediate battle outcomes. Run victory is excluded from the main pretraining returns.

## Objective and data

[JoyRM](spirejoy/joyrm/settled30.py) measures realized combat events after each run, including losses. Each fight supplies bounded measures of effective burst damage $B$, resource conversion $C$, productive extra draws $F$ and repeated supported use $E$.

$$
J=\operatorname{mean}_{\mathrm{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

$$
R_{\mathrm{pre}}=J/2,\qquad R_{\mathrm{fine}}=(J+W)/2,\qquad R_{\mathrm{control}}=W
$$

$W$ is full-run victory. The actor receives a single terminal return. No card name, human move, final HP, skip rate or deck size contributes to it.

Stage one uses 64 batches of 32 runs from floor one with ranking temperature 1 and a one-turn search. Stage two uses 32 batches of 32 runs, half from floor one and half from training-only self-play prefixes. The ranking temperature drops to 0.35. Late replaces one second-act draft per hero per batch with a later self-play state. Second-act reward resets use the first eligible reward. Prefix moves receive no gradient. Only two Ironclad openings and one Silent opening supply winning routes for the final battle resets. Success after a reset never counts as a held-out win.

The [optimizer](spirejoy/g73_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All five fine-tuning arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Full uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term only runs during fine-tuning. Two samples may agree by chance. The [replication check](spirejoy/results/graph74-retest.json) measures skip advantages again on four unused streams.

## Independent floor-one evaluation

Each policy plays the same 1,000 unseen openings per hero with sampling. Base uses the pretraining checkpoint with the same evaluation settings. Bare never uses the graph. Win uses victory alone with the same regularization as Full. Rank shares a single readout for both tasks. Late changes the fine-tuning starts. Off removes the graph at inference and Boost quadruples its weight. Block changes combat search. The comparison covers one training seed.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 49 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1799 | 24.5% |
| Ironclad | base | 123 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2164 | 0.4% |
| Ironclad | rank | 133 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2295 | 0.3% |
| Ironclad | full | 109 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2187 | 0.3% |
| Ironclad | bare | 65 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2006 | 0.4% |
| Ironclad | late | 103 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2196 | 0.3% |
| Ironclad | off | 98 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2122 | 0.3% |
| Ironclad | boost | 106 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2159 | 0.3% |
| Ironclad | block | 155 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2194 | 0.3% |
| Silent | win | 18 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.205 | 24.3% |
| Silent | base | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2554 | 0.5% |
| Silent | rank | 38 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2825 | 0.2% |
| Silent | full | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2561 | 0.4% |
| Silent | bare | 29 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2457 | 0.4% |
| Silent | late | 37 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2606 | 0.3% |
| Silent | off | 28 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2492 | 0.4% |
| Silent | boost | 44 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.255 | 0.4% |
| Silent | block | 59 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2608 | 0.3% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Full | Rank | Bare | Off | Boost | Late |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 19.9% (35/176) | 9.3% (19/204) | 0.0% (0/216) | 9.3% (17/183) | 4.9% (10/205) | 16.3% (32/196) | 8.5% (17/200) |
| THRASH | 39.7% | 18.8% (3/16) | 24.1% (7/29) | 59.1% (26/44) | 23.5% (4/17) | 42.9% (9/21) | 23.3% (7/30) | 22.2% (6/27) |
| BLOODLETTING | 57.3% | 39.8% (72/181) | 61.5% (134/218) | 73.0% (157/215) | 45.4% (89/196) | 42.9% (99/231) | 60.2% (130/216) | 64.2% (145/226) |
| STOKE | 49.7% | 5.3% (1/19) | 14.7% (5/34) | 50.0% (17/34) | 41.2% (7/17) | 37.5% (9/24) | 10.0% (3/30) | 17.2% (5/29) |
| MASTER_PLANNER | 15.2% | 36.4% (4/11) | 16.7% (3/18) | 0.0% (0/15) | 5.3% (1/19) | 18.8% (3/16) | 23.5% (4/17) | 21.4% (3/14) |
| CORROSIVE_WAVE | 13.0% | 64.7% (11/17) | 48.0% (12/25) | 75.0% (18/24) | 37.5% (6/16) | 31.6% (6/19) | 39.3% (11/28) | 33.3% (8/24) |
| GRAND_FINALE | 3.7% | 8.3% (1/12) | 36.8% (7/19) | 20.0% (3/15) | 35.3% (6/17) | 54.2% (13/24) | 44.4% (8/18) | 35.0% (7/20) |
| PREPARED | 37.7% | 32.9% (159/483) | 56.6% (302/534) | 71.4% (389/545) | 59.3% (313/528) | 46.6% (245/526) | 56.1% (296/528) | 58.5% (311/532) |
| ACROBATICS | 45.0% | 31.1% (51/164) | 57.2% (103/180) | 50.3% (98/195) | 41.4% (72/174) | 40.4% (74/183) | 60.6% (106/175) | 48.0% (85/177) |
| ADRENALINE | 76.0% | 28.6% (4/14) | 60.0% (9/15) | 73.9% (17/23) | 61.9% (13/21) | 42.9% (6/14) | 40.0% (6/15) | 69.2% (9/13) |
| ENVENOM | 28.1% | 36.4% (4/11) | 22.2% (4/18) | 5.0% (1/20) | 20.0% (4/20) | 11.8% (2/17) | 42.9% (9/21) | 29.4% (5/17) |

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
uv run --locked --with torch python g73_train.py full 3
uv run --locked python g74_mix.py
uv run --locked --with torch python g74_train.py prepare
for arm in full rank bare win late; do
  uv run --locked --with torch python g74_train.py "$arm" 3
done
uv run --locked python g74_eval.py 4 full rank win base prior bare late off boost block
uv run --locked python g74_cross.py 4
uv run --locked python g74_panel.py 3
uv run --locked python g74_cases.py
uv run --locked python g74_retest.py 4
uv run --locked python g74_near.py 3
uv run --locked --with torch python g74_pressure.py
uv run --locked --with torch python g74_gate.py
uv run --locked python g74_wins.py
uv run --locked python g74_picks.py
uv run --locked --with torch python g74_report.py
uv run --locked python g74_release.py
~~~

The local Apple Silicon archive at `runs/g74/Scratch74.zip` includes a CPU runner, frozen weights and aggregate evidence. Its release test extracts the package and replays one opening per hero and setting. The repository contains code and aggregate results. The live advisor is unchanged.
