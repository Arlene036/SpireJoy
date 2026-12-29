# SpireJoy · Scratch 80

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Research checkpoint.** Across 1,000 paired A10 openings per hero, Strict cleared Act 1 in 66 Ironclad and 24 Silent runs. No setting finished the game. The highlight rate per start was zero and the conditional rate among wins was undefined. There was no human evaluation. The win-only control received no positive outcomes and made zero parameter updates. It represents the initial network with search and graph guidance.

Strict received no full-run victories in its 2,048 fine-tuning runs or 4,927 fork continuations. Its effective return remained J/2. With the same trained network, reverting the search change raised first-boss clears to 102 and 36. The live advisor remains unchanged.

[Evaluation report in Chinese](spirejoy/GRAPH80.md) · [Training protocol](spirejoy/GRAPH80_PLAN.md) · [Paired results](spirejoy/results/graph80.json) · [Menu interventions](spirejoy/results/graph80-panel.json) · [Code](spirejoy/g80_train.py)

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
           Use 36 for eligible early alternatives. Divide negative
           mean gap by 12 and subtract its maximum across actions.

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

In stage two and evaluation each combat action gets a score in three sampled hidden worlds. Search tries four first-turn continuations and follows the best one for up to two more turns with three trials per turn. It only executes the first action. On turns one and two, the smaller gap cap applies to an alternative when both its first-turn path and the leader remain in combat, the alternative covers at least as much incoming damage, scores at least as many kills and spends no potion. Potions and ending the turn are excluded. These tests use estimates from simulated play. Search uses immediate battle outcomes even during pretraining, which has no full-run victory term in Strict, Full or Bare.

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

Stage two uses 64 more batches of 32 runs from floor one. Strict adds only $W$ to the joy objective before scaling. Full also adds $A$, the number of distinct Act 1 and Act 2 bosses cleared by act, from zero to two. This changes both the scale and the target. The reward is uncapped. Per hero and batch we reserve three slots for card choices, two for combat, two for routes and one for a rest site. A slot needs at least one eligible menu. Draft ranking temperature is 0.35.

The [optimizer](spirejoy/g79_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat, map or rest-site choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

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
| Ironclad | win | 38 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1731 | 25.6% |
| Ironclad | base | 59 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.192 | 9.8% |
| Ironclad | strict | 66 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1967 | 8.8% |
| Ironclad | full | 83 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1981 | 10.7% |
| Ironclad | sharpen | 108 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2098 | 8.9% |
| Ironclad | cold | 110 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2071 | 10.8% |
| Ironclad | off | 69 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1945 | 10.9% |
| Ironclad | boost | 72 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1956 | 10.7% |
| Ironclad | bare | 67 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1957 | 7.1% |
| Silent | win | 20 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1961 | 25.3% |
| Silent | base | 24 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2253 | 8.8% |
| Silent | strict | 24 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2325 | 8.1% |
| Silent | full | 30 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2287 | 9.6% |
| Silent | sharpen | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2437 | 8.6% |
| Silent | cold | 49 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2424 | 10.5% |
| Silent | off | 18 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2259 | 9.6% |
| Silent | boost | 32 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2276 | 9.6% |
| Silent | bare | 24 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2227 | 7.2% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 21.0% (37/176) | 12.7% (25/197) | 11.3% (20/177) | 10.1% (19/189) | 17.1% (31/181) | 13.2% (28/212) |
| THRASH | 39.7% | 6.2% (1/16) | 13.0% (3/23) | 31.0% (9/29) | 25.0% (6/24) | 13.6% (3/22) | 25.9% (7/27) |
| BLOODLETTING | 57.3% | 34.9% (61/175) | 53.2% (101/190) | 52.9% (101/191) | 35.0% (63/180) | 50.8% (94/185) | 44.0% (84/191) |
| STOKE | 49.7% | 0.0% (0/15) | 13.0% (3/23) | 14.3% (5/35) | 17.4% (4/23) | 9.4% (3/32) | 22.2% (8/36) |
| MASTER_PLANNER | 15.2% | 22.2% (4/18) | 38.5% (5/13) | 31.2% (5/16) | 18.8% (3/16) | 52.9% (9/17) | 18.2% (4/22) |
| CORROSIVE_WAVE | 13.0% | 16.7% (2/12) | 64.7% (11/17) | 42.9% (6/14) | 33.3% (4/12) | 46.7% (7/15) | 50.0% (7/14) |
| GRAND_FINALE | 3.7% | 6.2% (1/16) | 11.8% (2/17) | 29.2% (7/24) | 22.7% (5/22) | 18.2% (4/22) | 16.7% (4/24) |
| PREPARED | 37.7% | 30.4% (151/497) | 53.9% (269/499) | 46.9% (240/512) | 37.6% (192/510) | 46.0% (237/515) | 43.8% (224/511) |
| ACROBATICS | 45.0% | 38.7% (60/155) | 50.9% (85/167) | 50.0% (85/170) | 30.5% (53/174) | 50.0% (85/170) | 46.4% (84/181) |
| ADRENALINE | 76.0% | 27.3% (3/11) | 46.7% (7/15) | 42.9% (6/14) | 46.2% (6/13) | 37.5% (6/16) | 50.0% (8/16) |
| ENVENOM | 28.1% | 33.3% (4/12) | 33.3% (7/21) | 35.3% (6/17) | 12.5% (2/16) | 36.8% (7/19) | 13.3% (2/15) |

## What happens after a draft

Strict took Master Planner on 5 of 13 offers. Four of the five decks had one or two discard sources at acquisition. Only one run played the card, with no attributable subsequent trigger in the log. Corrosive Wave saw play in 6 of 11 runs that picked it, with same-instance reuse in two. See the [post-pick audit](spirejoy/results/graph80-strict-settlement.json).

The graph changed the leading action in 2,245 of 6,604 Ironclad and 1,493 of 5,600 Silent draft menus under Full. With the graph removed at evaluation on an independent panel, the network trained with the graph assigned 0.15 percentage points more conditional card probability to the graph leaders for Ironclad and 1.61 points less for Silent than the network trained without it. [Checkpoint comparison](spirejoy/results/graph80-alignment.json). One initialization cannot establish why they differ.

Strict branched on 384 of 11,919 observed multi-option drafts during fine-tuning. For each menu we centered the option returns separately on two random streams. The [normalized agreement](spirejoy/results/graph80-repeat.json) of J was 0.292 for Ironclad and 0.202 for Silent. Estimates for the number of early acts cleared were close to zero. These diagnostics measure the repeatability of a training signal. They do not quantify player enjoyment.

## Reproduction

From [spirejoy](spirejoy/) with the locked Python environment, game feature tables, fixed graph and local research simulator (`roll74` and `safe80`) available, run

~~~sh
uv run --locked python g80_safe.py
uv run --locked --with torch python g80_fresh.py strict --workers 5
~~~

This command uses a new output directory. It trains both stages in one process with `torch.load` disabled. The frozen stage-one reference is copied in memory. Other training arms are `full`, `bare` and `win`. The [research protocol](spirejoy/GRAPH80.md#reproduction) includes simulator preparation, matched controls and packaging. [Independent training check](spirejoy/results/graph80-fresh.json).

The local Apple Silicon bundle includes a CPU runner and checkpoints for offline use. The repository contains code and aggregate evidence. No changes are made to the live advisor.
