# SpireJoy · Scratch 82

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

**Research checkpoint.** No policy cleared a full run in the paired floor-one test. The strict two-stage policy cleared Act 1 on 96 of 1,000 Ironclad openings and 34 of 1,000 Silent openings. The matched win-only policy cleared 42 and 17. Adding a bonus for the next two fights produced 87 and 31. The highlight share among wins is undefined. The scores here are rule proxies and have no human calibration.

[Evaluation report in Chinese](spirejoy/GRAPH82.md) · [Training protocol](spirejoy/GRAPH82_PLAN.md) · [Paired results](spirejoy/results/graph82.json) · [Menu interventions](spirejoy/results/graph82-panel.json) · [Code](spirejoy/g82_train.py)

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

           C = cleared neither (0), first only (0.25), both or won (1)
           C applies only to swept decisions in Full and Bare.
           Their other decisions use the Strict objective.

             Random seed 561216     Stage 1 (64)     Stage 2 (64)
 Strict      random policy      →   J / 2        →   (J + W)/2
 Full        same as Strict     →   J / 2        →   (J + W + C)/2
 Bare        graph off          →   J / 2        →   (J + W + C)/2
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

[JoyRM](spirejoy/joyrm/settled30.py) measures realized combat events after each run, including losses. Each fight supplies bounded measures of effective burst damage $B$, resource conversion $L$, productive extra draws $F$ and repeated supported use $E$.

$$
J=\operatorname{mean}_{\mathrm{fights}}(0.35B+0.30L+0.20F+0.15E)
$$

$$
R_{\mathrm{pre}}=J/2,\qquad R_{\mathrm{strict}}=(J+W)/2,\qquad R_{\mathrm{full}}=(J+W+\mathbf{1}_{\text{fork}}C)/2,\qquad R_{\mathrm{control}}=W
$$

$W$ is full-run victory. Episode rewards are computed once per run. No card name, human move, final HP, skip rate or deck size contributes to it.

Stage one uses 64 batches of 32 runs from floor one with ranking temperature 1 and a one-turn search. On informative batches we penalize the raw legal draft score range $d$ before graph projection by $0.30\times 0.03\,\mathbb E[(d-1.5)_+^2]$. The penalty treats all legal actions equally.

Stage two uses 64 batches of 32 trajectories. Strict adds the run outcome $W$ to the joy score before scaling. Full and Bare additionally score [the next two fights](spirejoy/joyrm/continuation82.py) on forked actions only. Count the current fight when in combat. A loss in the first yields $C=0$, clearing only the first yields $0.25$, clearing both or winning the run yields $1$. Compute the bonus per trajectory before averaging across streams. The maximum fork return increases to $1.5$. Other decisions keep the Strict objective.

Each batch gives each hero three starts on floor one for two draft forks and a route fork. Another five starts restore one draft per act and two battles preceding bosses. One is in Act 1 and one alternates between Acts 2 and 3. Each start produces two trajectories. Only the first gets an intervention. Draft ranking temperature is 0.35.

The fixed curriculum comes from retry-assisted exploration with the stage-one policy and the graph. All four arms share these states, including Win and Bare. Actions before a restart only restore the state. We never label actions from successful paths. Conditional training wins and post-hoc diagnostic replays are excluded from the main test.

The [optimizer](spirejoy/g82_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses two paired continuations per legal draft choice or one per legal combat or map choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All four training arms use this penalty, scaled by the draft weight of 0.30.

$$
D=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap on stream $u$. Every arm uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term runs during fine-tuning. Both trials may agree by chance.

Search affects sampling and the reconstructed PPO log probabilities. It supplies no separate imitation loss.

## Independent floor-one evaluation

All settings share 1,000 held-out openings per hero. Win uses W throughout. Base stops at batch 64. Cold and Sharpen lower combat temperature to 0.3 for Full and Strict. Off and Boost remove or quadruple the graph at inference. Bare follows Full with the graph disabled throughout. Turn caps count as losses. Highlights use a separate rule on victorious runs. A dash marks an empty denominator. We used one initialization. The pure win control had no nonzero rewards during stage one and took just 12 optimizer steps during stage two. Its full-run victory rate gives little information about policy quality.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 42 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1834 | 22.7% |
| Ironclad | base | 72 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1992 | 9.4% |
| Ironclad | strict | 96 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.204 | 9.0% |
| Ironclad | full | 87 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2011 | 8.0% |
| Ironclad | sharpen | 116 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2102 | 8.9% |
| Ironclad | cold | 96 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2056 | 7.8% |
| Ironclad | off | 72 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1982 | 8.1% |
| Ironclad | boost | 82 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2002 | 8.0% |
| Ironclad | bare | 82 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.199 | 7.3% |
| Silent | win | 17 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2052 | 23.9% |
| Silent | base | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2345 | 10.5% |
| Silent | strict | 34 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2432 | 8.9% |
| Silent | full | 31 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2403 | 7.3% |
| Silent | sharpen | 53 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2522 | 9.4% |
| Silent | cold | 61 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2454 | 7.8% |
| Silent | off | 32 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2387 | 7.4% |
| Silent | boost | 42 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2414 | 7.4% |
| Silent | bare | 47 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2404 | 6.8% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Juggling | 11.1% | 22.1% (40/181) | 18.6% (36/194) | 24.6% (48/195) | 18.8% (39/208) | 26.7% (51/191) | 20.3% (39/192) |
| Thrash | 39.7% | 12.5% (2/16) | 24.1% (7/29) | 25.9% (7/27) | 29.2% (7/24) | 14.3% (3/21) | 18.8% (6/32) |
| Bloodletting | 57.3% | 31.1% (64/206) | 56.8% (126/222) | 47.1% (96/204) | 45.7% (96/210) | 47.9% (104/217) | 50.4% (113/224) |
| Stoke | 49.7% | 21.7% (5/23) | 21.1% (8/38) | 27.6% (8/29) | 35.5% (11/31) | 28.1% (9/32) | 29.0% (9/31) |
| Master Planner | 15.2% | 38.5% (5/13) | 27.8% (5/18) | 33.3% (4/12) | 15.4% (2/13) | 37.5% (6/16) | 18.2% (4/22) |
| Corrosive Wave | 13.0% | 41.7% (5/12) | 41.2% (7/17) | 45.5% (10/22) | 47.4% (9/19) | 45.5% (10/22) | 52.2% (12/23) |
| Grand Finale | 3.7% | 20.0% (2/10) | 18.8% (3/16) | 21.1% (4/19) | 31.2% (5/16) | 25.0% (5/20) | 16.1% (5/31) |
| Prepared | 37.7% | 36.0% (182/506) | 54.0% (286/530) | 48.6% (260/535) | 40.9% (221/540) | 49.5% (273/551) | 48.7% (272/558) |
| Acrobatics | 45.0% | 35.1% (60/171) | 45.7% (85/186) | 39.9% (73/183) | 26.5% (50/189) | 44.8% (81/181) | 41.1% (78/190) |
| Adrenaline | 76.0% | 33.3% (3/9) | 58.8% (10/17) | 52.9% (9/17) | 45.0% (9/20) | 44.4% (8/18) | 39.1% (9/23) |
| Envenom | 28.1% | 29.4% (5/17) | 37.5% (9/24) | 40.0% (6/15) | 31.2% (5/16) | 47.4% (9/19) | 52.9% (9/17) |

## What happens after a draft

With the same weights, opening and random stream, disabling the graph changed at least one sampled draft in 730 Ironclad and 650 Silent runs. On the first disagreement, the graph favored an option with a lower raw policy logit in 454 and 359 cases respectively. These are [paired behavior checks](spirejoy/results/graph82-diverge.json). On separate eligible menus, the interval for the immediate effect on terminal J included zero for both heroes.

Strict showed a traceable discard and energy payoff in 39 of 1,000 Silent runs. Five repeated it across turns of the same fight. The win-only control recorded 23 and two. Strict took Master Planner in five runs and played it in two. The logs did not verify a subsequent attributed trigger. Strict compressed the live pool to at most eight cards after active exhaust in four of 352 Ironclad boss encounters. None met the same-turn damaging reuse test after compression. No card-specific targets are used.

The extra two-fight term changed the draft score gradient at 318 of 640 training menus. Removing the episode win term affected only nine. In the [independent handoff test](spirejoy/results/graph82-exam.json), starting one fight before a boss, Full beat the intended boss 184 times in 512 cases and Strict did so 176 times. The paired 95% interval for the difference spans −0.98 to +4.10 percentage points. These are conditional starts. Neither local survival nor a higher event score establishes that a player enjoyed the build.

Lowering the combat sampling temperature from 1 to 0.3 raised the Strict Act 1 clear count from 96 to 116 for Ironclad and from 34 to 53 for Silent. On the [fixed boss panel](spirejoy/results/graph82-temperature.json), Strict cleared only eight of 128 Silent Act 2 boss starts at either temperature. Separate combat execution tests are needed before interpreting a draft change as better long-term planning.

## Reproduction

From [spirejoy](spirejoy/) with the locked Python environment, game feature tables, fixed graph and local research simulator (`roll74`) available, run

~~~sh
mkdir -p runs/g82
gzip -dc results/graph82-plan.json.gz > runs/g82/plan.json
uv run --locked --with torch python g82_fresh.py strict --workers 4
~~~

The compressed schedule contains simulator-generated prefixes. It has no network weights or human play. Training uses a new output directory. It trains both stages in one process with `torch.load` disabled. The frozen stage-one reference is copied in memory. The Strict run reproduced every saved export and all 128 per-batch policy hashes, objective labels and update counts. Other training arms are `full`, `bare` and `win`. The [research protocol](spirejoy/GRAPH82.md#reproduction) includes simulator preparation, matched controls and packaging. [Independent training check](spirejoy/results/graph82-fresh.json).

The local Apple Silicon bundle includes a CPU runner and checkpoints for offline use. The repository contains code and aggregate evidence. No changes are made to the live advisor.
