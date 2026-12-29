# SpireJoy · Scratch 79

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**No policy won a complete run.** Strict cleared Act 1 on 90 of 1,000 Ironclad starts and 31 of 1,000 Silent starts. Adding intermediate boss credit gave 112 and 43. Only three of these 155 runs cleared Act 2. Average joy fell slightly under the extra objective. The win-only control never saw a positive return and kept its initial network. These results measure early survival against an untrained control. They cannot establish a preference for winning decks.

[Evaluation report in Chinese](spirejoy/GRAPH79.md) · [Training protocol](spirejoy/GRAPH79_PLAN.md) · [Paired results](spirejoy/results/graph79.json) · [Menu interventions](spirejoy/results/graph79-panel.json) · [Code](spirejoy/g79_train.py)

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

For each legal combat action the evaluator samples three hidden worlds. It tries four continuations in each world this turn and follows the best one for up to two more turns with three trials per turn. It only executes the first choice. The local search uses a hand-coded battle heuristic, including immediate battle outcomes. Run victory is excluded from the main pretraining returns.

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

All settings share 1,000 held-out openings per hero. Win uses W throughout. Base stops at batch 64. Mid stops at batch 96 of Full. Cold and Sharpen lower combat temperature to 0.3 for Full and Strict. Off and Boost remove or quadruple the graph at inference. Bare follows Full with the graph disabled throughout. Turn caps count as losses. Highlights use a separate rule on victorious runs. A dash marks an empty denominator. We used one initialization.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 47 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1807 | 24.9% |
| Ironclad | base | 77 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2002 | 9.7% |
| Ironclad | strict | 90 | 7 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.204 | 10.3% |
| Ironclad | mid | 100 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2016 | 8.9% |
| Ironclad | full | 112 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2028 | 9.8% |
| Ironclad | sharpen | 119 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2121 | 11.0% |
| Ironclad | cold | 114 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2088 | 9.0% |
| Ironclad | off | 85 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1979 | 9.5% |
| Ironclad | boost | 102 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2019 | 9.4% |
| Ironclad | bare | 86 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1969 | 7.9% |
| Silent | win | 28 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2102 | 25.2% |
| Silent | base | 22 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2353 | 10.4% |
| Silent | strict | 31 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2402 | 10.6% |
| Silent | mid | 39 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2344 | 9.7% |
| Silent | full | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2363 | 9.4% |
| Silent | sharpen | 57 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2485 | 9.8% |
| Silent | cold | 55 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.241 | 9.8% |
| Silent | off | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.232 | 9.5% |
| Silent | boost | 43 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2363 | 9.6% |
| Silent | bare | 40 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2305 | 7.8% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Mid | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JUGGLING | 11.1% | 17.6% (31/176) | 17.5% (34/194) | 15.6% (31/199) | 17.9% (36/201) | 14.3% (27/189) | 21.1% (41/194) | 17.9% (34/190) |
| THRASH | 39.7% | 23.5% (4/17) | 21.7% (5/23) | 21.4% (6/28) | 30.8% (8/26) | 33.3% (7/21) | 11.1% (3/27) | 10.0% (3/30) |
| BLOODLETTING | 57.3% | 33.9% (59/174) | 46.3% (87/188) | 49.8% (100/201) | 50.9% (108/212) | 33.3% (65/195) | 50.2% (106/211) | 51.1% (115/225) |
| STOKE | 49.7% | 45.5% (5/11) | 20.0% (4/20) | 22.2% (4/18) | 21.7% (5/23) | 21.1% (4/19) | 28.6% (6/21) | 40.0% (10/25) |
| MASTER_PLANNER | 15.2% | 20.0% (3/15) | 11.8% (2/17) | 28.6% (6/21) | 43.8% (7/16) | 41.2% (7/17) | 53.3% (8/15) | 19.0% (4/21) |
| CORROSIVE_WAVE | 13.0% | 50.0% (7/14) | 52.9% (9/17) | 55.6% (10/18) | 59.1% (13/22) | 31.6% (6/19) | 55.6% (10/18) | 59.1% (13/22) |
| GRAND_FINALE | 3.7% | 27.3% (3/11) | 8.3% (1/12) | 31.6% (6/19) | 5.3% (1/19) | 15.0% (3/20) | 9.5% (2/21) | 21.1% (4/19) |
| PREPARED | 37.7% | 29.8% (139/466) | 49.8% (243/488) | 43.4% (211/486) | 52.7% (251/476) | 45.5% (214/470) | 54.0% (262/485) | 49.8% (242/486) |
| ACROBATICS | 45.0% | 34.6% (56/162) | 41.3% (64/155) | 36.3% (57/157) | 40.8% (64/157) | 31.5% (52/165) | 43.1% (69/160) | 42.9% (70/163) |
| ADRENALINE | 76.0% | 33.3% (5/15) | 55.6% (10/18) | 73.3% (11/15) | 61.5% (8/13) | 64.3% (9/14) | 52.9% (9/17) | 72.7% (16/22) |
| ENVENOM | 28.1% | 46.7% (7/15) | 42.9% (9/21) | 40.9% (9/22) | 47.6% (10/21) | 27.8% (5/18) | 52.6% (10/19) | 46.2% (6/13) |

## What happens after a draft

The graph changed the leading action on 2,306 of 6,848 Ironclad menus and 1,463 of 5,756 Silent menus in the same-state inference check. Turning the graph off after training left little evidence of a learned preference. In a separate [combat replay](spirejoy/results/graph79-activation.json), all seven Master Planner acquisitions led to a legal play. At the first opportunity the mean policy probability was 13.02% before local search and 0.0265% after search. None played it immediately. In the four new paired continuations per position that took that action, only three of 28 showed a subsequent attributed trigger in the same fight. This small selected sample identifies an exploration problem. It cannot tell us whether taking or playing the card more often would help.

## Reproduction

From [spirejoy](spirejoy/) with the locked Python environment, game feature tables, fixed graph and local research simulator (`roll74`) available, run

~~~sh
uv run --locked --with torch python g79_fresh.py strict --workers 5
~~~

This command uses a new output directory. It trains both stages in one process with `torch.load` disabled. The frozen stage-one reference is copied in memory. Other training arms are `full`, `bare` and `win`. The [research protocol](spirejoy/GRAPH79.md#reproduction) includes simulator preparation, matched controls and packaging. [Independent training check](spirejoy/results/graph79-fresh.json).

The local Apple Silicon bundle includes a CPU runner and checkpoints for offline use. The repository contains code and aggregate evidence. No changes are made to the live advisor.
