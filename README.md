# SpireJoy · Scratch 81

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Research checkpoint.** The strict two-stage policy clears Act 1 in 84 of 1,000 Ironclad runs and 42 of 1,000 Silent runs. The win-only control clears 58 and 25 respectively. No evaluated policy wins a full run from floor one. The fraction of wins that qualify as highlights is undefined. These rules have no human validation for this checkpoint.

All arms use the same starting states and one training seed. The strict policy starts with enjoyment alone, then adds victory. An independent run with checkpoint loading disabled reproduces every batch source and all saved exports. No human move is used as a training target.

[Evaluation report in Chinese](spirejoy/GRAPH81.md) · [Training protocol](spirejoy/GRAPH81_PLAN.md) · [Paired results](spirejoy/results/graph81.json) · [Menu interventions](spirejoy/results/graph81-panel.json) · [Code](spirejoy/g81_train.py)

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
            |             |                    average clipped gap over 3 worlds
        total take    softmax over cards at T         |
            |             |                    softmax(u + bonus)
            |─────── × ───┘
      [skip]      [C+] [D] [E]

 Draft only. T = 1 in stage 1, T = 0.35 in stage 2 and evaluation.
 Non-card actions keep their softmax(z) probabilities.

 Search    In each world, cap the gap to its best action at 108.
           Divide the negative mean gap by 12, then subtract
           its maximum across actions. Execute the first move only.

 Block     U = RMSNorm(X)                        2 heads × 16
           Q = U Wq, K = U Wk, V = U Wv
           Y = X + SelfAttention(Q, K, V)
           H = Y + SwiGLU(RMSNorm(Y))            32 → 80 → 32
 Head      wᵀ SiLU(Wo option + Wg global + Wk kind + b) + c

REWARD     Completed combat logs → separate, fixed JoyRM → J
           Run outcome → W

           A = Act 1 and Act 2 bosses cleared (0, 1, 2)

             Random seed 561216     Stage 1 (64)     Stage 2 (64)
 Strict      random policy      →   J / 2        →   (J + W)/2
 Full        same as Strict     →   J / 2        →   (J + W + A)/2
 Bare        graph off          →   J / 2        →   (J + W + A)/2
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

In stage two and evaluation each combat action gets a score in three sampled hidden worlds. Search tries four first-turn continuations and follows the best one for up to two more turns with three trials per turn. It only executes the first action. All actions use the same 108-point gap cap. Search estimates local battle outcomes even during the joy-only pretraining stage.

## Objective and data

[JoyRM](spirejoy/joyrm/settled30.py) measures realized combat events after each run, including losses. Each fight supplies bounded measures of effective burst damage $B$, resource conversion $C$, productive extra draws $F$ and repeated supported use $E$.

$$
J=\operatorname{mean}_{\mathrm{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

$$
R_{\mathrm{pre}}=J/2,\qquad R_{\mathrm{strict}}=(J+W)/2,\qquad R_{\mathrm{full}}=(J+W+A)/2,\qquad R_{\mathrm{control}}=W
$$

$W$ is full-run victory. Episode rewards are computed once per run. No card name, human move, final HP, skip rate or deck size contributes to it.

Stage one uses 64 batches of 32 runs from floor one with ranking temperature 1 and a one-turn search. On informative batches we penalize the raw legal draft score range $d$ before graph projection by $0.30\times 0.03\,\mathbb E[(d-1.5)_+^2]$. The penalty treats all legal actions equally.

Stage two uses 64 more batches of 32 runs with half the runs starting on floor one. Strict adds only $W$ to the joy objective before scaling. Full also adds $A$, the number of distinct Act 1 and Act 2 bosses cleared by act, from zero to two. This changes both the scale and the target. The reward is uncapped. Each hero gets two fresh draft starts, one fresh combat start and one fresh route start per batch. Four other starts restore three reward menus, one per act, and one boss fight. Each start produces two trajectories. Only the first gets an intervention. Draft ranking temperature is 0.35.

The fixed curriculum comes from retry-assisted exploration with the stage-one policy and the graph. All four arms share these states, including Win and Bare. Actions before a restart only restore the state. We never label actions from successful paths. Conditional training wins and post-hoc diagnostic replays are excluded from the main test.

The [optimizer](spirejoy/g81_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat, or map choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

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

All settings share 1,000 held-out openings per hero. Win uses W throughout. Base stops at batch 64. Cold and Sharpen lower combat temperature to 0.3 for Full and Strict. Off and Boost remove or quadruple the graph at inference. Bare follows Full with the graph disabled throughout. Turn caps count as losses. Highlights use a separate rule on victorious runs. A dash marks an empty denominator. We used one initialization.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 58 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1824 | 24.2% |
| Ironclad | base | 85 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1996 | 9.5% |
| Ironclad | strict | 84 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2031 | 9.4% |
| Ironclad | full | 83 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2013 | 9.2% |
| Ironclad | sharpen | 113 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2145 | 9.2% |
| Ironclad | cold | 100 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2042 | 9.8% |
| Ironclad | off | 89 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1968 | 9.5% |
| Ironclad | boost | 85 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2006 | 9.1% |
| Ironclad | bare | 84 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1982 | 6.4% |
| Silent | win | 25 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.208 | 23.8% |
| Silent | base | 29 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.234 | 9.7% |
| Silent | strict | 42 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2476 | 9.0% |
| Silent | full | 40 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2359 | 10.2% |
| Silent | sharpen | 44 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.249 | 8.9% |
| Silent | cold | 50 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2422 | 10.0% |
| Silent | off | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2347 | 10.1% |
| Silent | boost | 47 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2366 | 10.0% |
| Silent | bare | 34 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2336 | 6.3% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 25.5% (48/188) | 15.4% (32/208) | 19.6% (38/194) | 20.4% (37/181) | 21.5% (41/191) | 15.5% (31/200) |
| THRASH | 39.7% | 15.8% (3/19) | 20.0% (6/30) | 17.9% (5/28) | 13.2% (5/38) | 12.0% (3/25) | 26.5% (9/34) |
| BLOODLETTING | 57.3% | 36.5% (69/189) | 49.5% (94/190) | 50.3% (100/199) | 40.3% (79/196) | 49.0% (96/196) | 48.7% (96/197) |
| STOKE | 49.7% | 19.0% (4/21) | 28.1% (9/32) | 21.4% (6/28) | 35.5% (11/31) | 16.0% (4/25) | 34.5% (10/29) |
| MASTER_PLANNER | 15.2% | 29.4% (5/17) | 17.6% (3/17) | 17.6% (3/17) | 26.7% (4/15) | 18.8% (3/16) | 20.0% (4/20) |
| CORROSIVE_WAVE | 13.0% | 41.2% (7/17) | 59.1% (13/22) | 54.5% (12/22) | 21.1% (4/19) | 45.8% (11/24) | 48.1% (13/27) |
| GRAND_FINALE | 3.7% | 33.3% (5/15) | 30.0% (6/20) | 20.0% (4/20) | 27.8% (5/18) | 25.0% (5/20) | 18.2% (4/22) |
| PREPARED | 37.7% | 31.2% (150/481) | 54.1% (277/512) | 46.5% (229/493) | 37.5% (186/496) | 46.8% (230/491) | 46.7% (244/523) |
| ACROBATICS | 45.0% | 37.9% (64/169) | 46.6% (81/174) | 47.6% (78/164) | 37.1% (63/170) | 50.0% (84/168) | 41.9% (75/179) |
| ADRENALINE | 76.0% | 21.1% (4/19) | 30.0% (6/20) | 33.3% (3/9) | 30.0% (3/10) | 40.0% (6/15) | 25.0% (5/20) |
| ENVENOM | 28.1% | 27.8% (5/18) | 42.9% (9/21) | 50.0% (11/22) | 5.0% (1/20) | 52.4% (11/21) | 40.0% (10/25) |

## What happens after a draft

Fine-tuning expands all legal options on 640 of 8,971 observed draft decisions in Strict. Only nine comparisons have different full-run victory rates across choices. Those come from six distinct positions on two Ironclad openings. Neither hero has a pair of choices with the same strict win ordering on both continuations. Shared starts may already contain successful fights, so we exclude all training wins from the headline result.

Strict picks Master Planner on 3 of 17 offers. One run converts it into seven attributed discard triggers. Corrosive Wave is used in 11 of 13 runs that take it, with same-fight reuse in three. Removing graph scores on eligible Full menus changes the highest-ranked card on 61.3% of Ironclad and 51.8% of Silent menus. When the scores are removed, the policy assigns only 0.10 and 0.90 percentage points more conditional mass to the graph leaders than the graph-free control. These are different measurements.

[Swapping exported towers](spirejoy/results/graph81-swap.json) between the pretraining endpoint and Strict gives Silent Act 1 clear counts of 29 before fine-tuning, 40 with only the new build tower, 45 with only the new combat tower and 42 with both. The training arms share one initialization. Paired uncertainty reflects opening variability.

## Reproduction

From [spirejoy](spirejoy/) with the locked Python environment, game feature tables, fixed graph and local research simulator (`roll74`) available, run

~~~sh
mkdir -p runs/g81
gzip -dc results/graph81-plan.json.gz > runs/g81/plan.json
uv run --locked --with torch python g81_fresh.py strict --workers 5
~~~

The compressed schedule contains simulator-generated prefixes. It has no network weights or human play. Training uses a new output directory. It trains both stages in one process with `torch.load` disabled. The frozen stage-one reference is copied in memory. Other training arms are `full`, `bare` and `win`. The [research protocol](spirejoy/GRAPH81.md#reproduction) includes simulator preparation, matched controls and packaging. [Independent training check](spirejoy/results/graph81-fresh.json).

The local Apple Silicon bundle includes a CPU runner and checkpoints for offline use. The repository contains code and aggregate evidence. No changes are made to the live advisor.
