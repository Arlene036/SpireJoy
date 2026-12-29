# SpireJoy · Scratch 83

A single policy plays Ironclad and Silent in a local A10 simulator. The build and combat towers share the first Transformer layer. All 209,810 trainable parameters start from a reproducible random initialization. The independent reward model is a fixed function of combat logs. The graph only changes how the training and evaluation policies divide the probability of taking a card among the cards on offer.

The Strict policy learns from terminal joy alone for 64 batches and from joy plus full-run victory for another 64. In 1,000 matched A10 starts per hero it cleared Act 1 in 102 Ironclad and 37 Silent runs. Win-only cleared it in 53 and 14. Full adds a small act objective on draft forks and reached 104 and 32. None completed a run. The share of highlight wins among victories remains undefined. These are research checkpoints for offline evaluation.

[Evaluation report in Chinese](spirejoy/GRAPH83.md) · [Training protocol](spirejoy/GRAPH83_PLAN.md) · [Paired results](spirejoy/results/graph83.json) · [Menu interventions](spirejoy/results/graph83-panel.json) · [Code](spirejoy/g83_train.py)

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

           D = 1 if a forked draft in Act 1 or 2 clears that act
               0 on all other decisions, including Act 3
           Only Full and Bare use D for stage-two draft forks.

             Random seed 561216     Stage 1 (64)     Stage 2 (64)
 Strict      random policy      →   J / 2        →   (J + W)/2
 Full        same as Strict     →   J / 2        →   (J + W + 0.10 D)/2
 Bare        graph off          →   J / 2        →   (J + W + 0.10 D)/2
 Win only    same initial net   →   W            →   W
                                     |                |
                   paired PPO + all legal forks
                   stage 1   raw draft range penalty
                   stage 2   reference KL + combat range penalty
                       shared updates to both towers

 Stage 2             Draft menu with n choices
                    [A]   [B]   [C]   [skip]
                  Four paired rollouts for each
                       /               \
               Mean of all 4        Mean 1,2 and mean 3,4
                     |                    |
             Center by policy      Compare every pair
                     |               Same sign only
                Fork PPO loss       Clipped pair loss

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
R_{\mathrm{pre}}=J/2,\qquad R_{\mathrm{strict}}=(J+W)/2,\qquad R_{\mathrm{full}}=(J+W+0.10D)/2,\qquad R_{\mathrm{control}}=W
$$

$W$ is full-run victory. Episode rewards are computed once per run. No card name, human move, final HP, skip rate or deck size contributes to it.

Stage one uses 64 batches of 32 runs from floor one with ranking temperature 1 and a one-turn search. On informative batches we penalize the raw legal draft score range $d$ before graph projection by $0.30\times 0.03\,\mathbb E[(d-1.5)_+^2]$. The penalty treats all legal actions equally.

Stage two uses 64 batches of 32 trajectories. Strict adds the run outcome $W$ to the joy score before scaling. Full and Bare add a [terminal indicator](spirejoy/g83_policy.py) on enumerated Act 1 and Act 2 reward drafts. $D=1$ if that act was cleared. $D=0$ elsewhere, including combat and route actions. Only the draft advantage and ranking loss see this bonus. Each trajectory is scored before averaging across streams.

Each batch gives each hero three starts on floor one for two draft forks and a route fork. Another five starts restore one draft per act and two battles preceding bosses. One is in Act 1 and one alternates between Acts 2 and 3. Each start produces two trajectories. Only the first gets an intervention. Draft ranking temperature is 0.35.

The fixed curriculum comes from retry-assisted exploration with the stage-one policy and the graph. All four arms share these states, including Win and Bare. Actions before a restart only restore the state. We never label actions from successful paths. Conditional training wins and post-hoc diagnostic replays are excluded from the main test.

The [optimizer](spirejoy/g83_policy.py) uses clipped PPO with paired terminal returns. At a selected decision it samples one continuation per legal choice in stage one. In stage two it uses four paired continuations per legal draft choice or one per legal combat or map choice and centers the returns under the previous action distribution. Other reward drafts do not receive a direct gradient. Combat forks have a separate uniform-action objective. Stage two penalizes excessive combat logit ranges and anchors other out-of-combat decisions to the frozen pretraining distribution. Training and sampling use the same graph and search offsets.

For a reward menu, $q$ is the frozen policy, $p$ the current policy and $A$ the set of cards. Collapse all card choices into a single take action in each starred distribution. All four training arms use this penalty, scaled by the draft weight of 0.30.

$$
K=0.10\left[D_{\mathrm{KL}}(q^{*}\Vert p^{*})+q(A)D_{\mathrm{KL}}(q(\cdot\mid A)\Vert p(\cdot\mid A))\right].
$$

For each pair of legal offers, including a legal skip, let $d^u_{ij}=R_i^u-R_j^u$ be the return gap averaged over stream pair $u$ (first and second versus third and fourth). Every arm uses the mean returns for PPO. It also adds a pair loss with coefficient $0.075$ to train on actions with low initial probability. Define $\ell_i$ as the policy log ratio clipped to $[-0.2,0.2]$. For a menu of size $n$ the loss is

$$
-\frac{1}{n^2}\sum_{i<j}\mathbf{1}[d^1_{ij}d^2_{ij}>0]\operatorname{sgn}(d^1_{ij})\min(|d^1_{ij}|,|d^2_{ij}|)(\ell_i-\ell_j).
$$

The pair term runs during fine-tuning. Both pairs may agree by chance.

Search affects sampling and the reconstructed PPO log probabilities. It supplies no separate imitation loss.

## Independent floor-one evaluation

All settings share 1,000 held-out openings per hero. Win uses W throughout. Base stops at batch 64. Cold and Sharpen lower combat temperature to 0.3 for Full and Strict. Off and Boost remove or quadruple the graph at inference. Bare follows Full with the graph disabled throughout. Turn caps count as losses. Highlights use a separate rule on victorious runs. A dash marks an empty denominator. We used one initialization. Win-only made zero updates in stage one and 18 in stage two. Strict made 128 updates per stage. See the report for actual update counts.

| Hero | Policy | Act-1 | Act-2 | Wins | Highlights/win | Highlights/start | Mean-J | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 53 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.1813 | 23.5% |
| Ironclad | base | 88 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2007 | 9.5% |
| Ironclad | strict | 102 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2045 | 8.7% |
| Ironclad | full | 104 | 3 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2086 | 9.5% |
| Ironclad | sharpen | 126 | 6 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2129 | 9.1% |
| Ironclad | cold | 117 | 5 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2104 | 9.3% |
| Ironclad | off | 84 | 4 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2054 | 9.3% |
| Ironclad | boost | 115 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.209 | 9.3% |
| Ironclad | bare | 68 | 2 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.195 | 6.9% |
| Silent | win | 14 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2079 | 23.1% |
| Silent | base | 30 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2333 | 9.4% |
| Silent | strict | 37 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2389 | 9.3% |
| Silent | full | 32 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.242 | 9.0% |
| Silent | sharpen | 48 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2443 | 9.0% |
| Silent | cold | 41 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2467 | 8.7% |
| Silent | off | 35 | 0 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2399 | 8.9% |
| Silent | boost | 43 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2416 | 9.1% |
| Silent | bare | 33 | 1 | 0.0% (0/1000) | — | 0.0% (0/1000) | 0.2318 | 6.8% |

## Reward drafts

Pick rates are conditional on an offer. The [community sample](spirejoy/results/graph15.json) uses a different mix of floors and deck states. These reference statistics only enter the report.

| Card | Community | Win-only | Strict | Full | Off | Boost | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Juggling | 11.1% | 30.3% (54/178) | 19.3% (40/207) | 18.0% (35/194) | 10.1% (20/198) | 22.0% (45/205) | 16.1% (30/186) |
| Thrash | 39.7% | 9.1% (2/22) | 32.0% (8/25) | 9.7% (3/31) | 30.0% (6/20) | 16.1% (5/31) | 16.2% (6/37) |
| Bloodletting | 57.3% | 35.3% (65/184) | 53.8% (114/212) | 63.4% (142/224) | 52.9% (108/204) | 55.5% (121/218) | 52.4% (111/212) |
| Stoke | 49.7% | 6.5% (2/31) | 24.4% (10/41) | 28.6% (12/42) | 47.1% (16/34) | 28.9% (13/45) | 29.8% (14/47) |
| Master Planner | 15.2% | 23.1% (3/13) | 17.4% (4/23) | 9.5% (2/21) | 17.6% (3/17) | 20.0% (3/15) | 17.6% (3/17) |
| Corrosive Wave | 13.0% | 35.3% (6/17) | 41.2% (7/17) | 25.0% (4/16) | 30.0% (6/20) | 26.3% (5/19) | 44.4% (12/27) |
| Grand Finale | 3.7% | 28.6% (6/21) | 3.6% (1/28) | 4.5% (1/22) | 18.2% (4/22) | 8.3% (2/24) | 22.7% (5/22) |
| Prepared | 37.7% | 35.7% (170/476) | 51.1% (248/485) | 55.3% (272/492) | 47.5% (233/491) | 52.5% (267/509) | 54.8% (284/518) |
| Acrobatics | 45.0% | 27.2% (41/151) | 41.7% (68/163) | 43.8% (67/153) | 33.1% (55/166) | 44.1% (71/161) | 46.8% (80/171) |
| Adrenaline | 76.0% | 29.4% (5/17) | 41.2% (7/17) | 27.3% (3/11) | 41.7% (5/12) | 35.3% (6/17) | 50.0% (9/18) |
| Envenom | 28.1% | 31.2% (5/16) | 52.6% (10/19) | 35.7% (5/14) | 11.8% (2/17) | 35.0% (7/20) | 38.1% (8/21) |

## What happens after a draft

On 256 historical Act 2 menus, replacing Strict with Full changed the first choice on 20 menus with the graph disabled. At the default strength 19 of those differences disappeared and five new differences appeared. Holding the downstream policy fixed, Full shifted Act 2 completion by −0.023 percentage points for Ironclad and +0.017 for Silent. Both paired intervals include zero. These are conditional diagnostics. A second set of fresh openings tests graph sensitivity without selecting for boss arrival.

In 1,000 starts per hero, removing the graph from Full changed a sampled reward choice in 757 Ironclad and 635 Silent runs. With twice the usual graph weights, Full cleared Act 1 in 105 Ironclad and 41 Silent runs. [Paired evaluation](spirejoy/results/graph83-double.json).

Of 640 enumerated Full drafts, the act term affected the direct gradient on 178 menus. The end-of-run win flag affected 13. None of Silent's 5,124 draft continuations won the run. In the Strict arm, four Silent runs took Master Planner. Only one had attributed follow-up triggers. Among 363 Ironclad boss battles, three reached eight or fewer circulating cards after active exhaustion. None showed repeated damage with the same original instance on the same turn after compression. The graph can strongly change immediate actions while learned differences remain small. The [fixed-menu study](spirejoy/results/graph83-late.json) and [graph sweep](spirejoy/results/graph83-scale.json) separate these effects.

## Reproduction

From [spirejoy](spirejoy/) with the locked Python environment, game feature tables, fixed graph and local research simulator (`roll74`) available, run

~~~sh
mkdir -p runs/g82 runs/g83
gzip -dc results/graph82-plan.json.gz > runs/g82/plan.json
uv run --locked --with torch python g83_fresh.py strict --workers 4
~~~

The compressed schedule contains simulator-generated prefixes. It has no network weights or human play. Training uses a new output directory. It trains both stages in one process with `torch.load` disabled. The frozen stage-one reference is copied in memory. The Strict run reproduced every saved export and all 128 per-batch policy hashes, objective labels and update counts. Other training arms are `full`, `bare` and `win`. The [research protocol](spirejoy/GRAPH83.md#reproduction) includes simulator preparation, matched controls and packaging. [Independent training check](spirejoy/results/graph83-fresh.json).

The local Apple Silicon bundle includes a CPU runner and checkpoints for offline use. The repository contains code and aggregate evidence. No changes are made to the live advisor.
