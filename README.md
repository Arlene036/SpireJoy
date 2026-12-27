# SpireJoy · Scratch 64

SpireJoy trains one Ironclad and Silent policy from random weights. A directed knowledge graph modifies draft scores. A separate rule model scores combat events at the end of a run. All training decisions come from simulator self-play. Training excludes pretrained champions, player demonstrations, named-card incentives and rewards for remaining HP, deck size or skipping.

The primary policy cleared Act 1 in 268 of 1,000 Ironclad runs and 81 of 1,000 Silent runs. The matched win-only policy cleared 29 and 18. All nine configurations finished with zero wins over 18,000 runs on shared openings. The conditional highlight rate is undefined. These are offline research weights.

Replaying all 64 joy-only batches from the random seed recovered the same policy tensors. On fixed draft states, mean skip probabilities fell from 17.72% to 0.90% for Ironclad and from 19.77% to 1.07% for Silent during this first stage. After the final continuation they stayed below 0.03% with the graph removed and temperature reset to one. At draft temperature 3 the primary weights skipped 96 times across both heroes. At temperature 1 they skipped once.

Against a matched one-turn planner, the two-turn policy gained 4.7 percentage points in Act 1 clears for Ironclad and lost 3.0 for Silent. In two runs with Master Planner the primary actor had 19 legal decisions and never played the card. This study has no human enjoyment ratings for the tested runs.

[Full study and community draft rates](spirejoy/GRAPH64.md) · [Protocol](spirejoy/GRAPH64_PLAN.md) · [Results](spirejoy/results/graph64.json) · [Pretraining replay](spirejoy/results/graph64-pretrain.json) · [Temperature and graph diagnostics](spirejoy/results/graph64-transfer.json) · [Card-level estimates](spirejoy/results/graph64-picks.json) · [Controlled replays](spirejoy/results/graph64-followup.json) · [Victory checks](spirejoy/results/graph64-wins.json)

## Joint policy

~~~text
POLICY     One bracket denotes one token. Counts depend on the visible state.

 Build   [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
         [take C+] [take D] [take E] [skip]
 Combat  [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice  [combat state ...] [discard Y] [discard Z]

      Per token   ID / kind / section / pooled IDs + numeric MLP
                  32 categorical fields, 210 numeric incl. 48 static
                     [x0] [x1] [x2] … [xn]   width 32
                                  |
                       Shared Transformer block 1
                  /                                  \
        Build block 2B                       Combat block 2C
             RMSNorm                              RMSNorm
     [option_i, global, kind_i]           [option_i, global, kind_i]
        Build MLP → z_i                      Combat MLP → z_i
                 |                                    |
      + 1.2 gap_i + 0.8 supply_i         + clip((Q_i − max Q)/12, −9, 0)
         directed graph                     public combat search
                 |                                    |
      ÷ 3 for drafts, else 1                     temperature 1
       legal action softmax                   legal action softmax

 Each block   U = RMSNorm(X)                     2 heads × 16
              Q = U Wq, K = U Wk, V = U Wv
              Y = X + SelfAttention(Q, K, V)
              H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32

TRAINING   Both heroes, same weights. No author checkpoint.

 Stage 1    Random init → 2,048 trajectories with J / 2
 Stage 2    6,400 with (J + W) / 2 → 1,536 with (J + W) / 2
                                     8 fresh pairs + 8 restart pairs per batch

       Combat records → independent terminal JoyRM → J
       Game outcome   → victory indicator          → W
                                 |
               Paired returns + all legal actions at sampled menus
                                 |
                Clipped PPO + 0.25 menu loss in final 48 batches
                                 |
                        Both towers + shared block

TEST       Floor-one starts. Frozen Pulse evaluates wins only.
~~~

The [model](spirejoy/g26_model.py) shares embeddings and one attention block. Each tower has a separate second block, normalization and legal-option head. Each head reads the option vector, global vector and option type. The two fixed score offsets are included in sampling and PPO probability recomputation.

**Draft.** For each candidate, an existing component can point to a missing role. A target role with $n$ existing copies gets a gap feature of $1/(1+n)$. In the opposite direction, a role with $m$ existing partners gives supply $m/(m+2)$. Each feature takes the maximum over matched relations or zero for no match. Only these two of ten graph coefficients are active. The graph targets v0.115.0 and the simulator v0.111.0. Some relations can be missing.

**Combat.** The primary policy tries every legal first action under three sampled hidden worlds. It keeps the best of two continuations per world, with up to two turns per continuation. The continuations try different eligible second actions when possible. The simulator samples later actions and recomputes the entire plan after every real decision.

The [search](spirejoy/g64_mix.py) uses effective damage, defense, reductions in public threat, kills, potions used and fight outcomes. It charges the second turn's initial incoming threat against the defense score before applying the 0.75 discount. This removes a source of credit for merely keeping attackers alive to block their next attack. The score only shifts action logits.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) computes a terminal proxy. Each fight contributes four capped values. They measure peak effective damage per turn divided by 60, productive links in adjacent turns divided by 3, productive extra draws divided by 4 and distinct reused instances with support divided by 4. [Human playthroughs](spirejoy/HORIZON_VIDEO.md) motivate checks for resource recovery and delayed effects. No human enjoyment rating is inferred from a replay.

$$
J=\operatorname{mean}_{\text{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

[Pretraining](spirejoy/g56_train.py) masks full-run victory on primary and forked trajectories for 2,048 runs. The [strict route](spirejoy/g61_strict.py) uses another 6,400 runs of paired PPO with victory added to the proxy. The win-only control shares the same random initialization and uses the same graph and matched lookahead. The three formulas give the complete episode rewards for these comparisons.

$$
R_{\text{pre}}=J/2,\qquad R_{\text{strict}}=(J+W)/2,\qquad R_{\text{control}}=W
$$

The [curriculum](spirejoy/g64_schedule.py) adds 48 batches of 32 trajectories to stage two. Half the pairs start on floor one. The rest resume from late drafts, final battles and Act 2. All arms use the same cuts generated by scratch policies. Each hero has just one distinct successful opening for the near-win starts. The full fight history contributes to J. Only actions after the cut enter the update. The win-only prefix had no informative victory comparisons and remained at its random initialization until the restart curriculum.

The [pretraining replay](spirejoy/g64_pretrain.py) regenerates all 2,048 joy-only trajectories from the original seed, checks update statistics and compares every final tensor. The replay contributes no extra training budget.

The [loss](spirejoy/g63_ppo.py) uses the difference between paired terminal rewards. At selected draft and combat menus, every legal option receives a continuation. Those decisions integrate advantages under the old distribution, subtracting the old-policy mean return. The PPO ratio is clipped to [0.8, 1.2]. Weights for draft, other build and combat are 0.30, 0.15 and 0.55. Each batch takes up to two Adam steps at 0.00065.

On a swept menu let $R_a$ denote one terminal return for each legal option and $\rho_a$ the new-to-old probability ratio. The additional loss gives each option equal initial weight. This is a biased auxiliary gradient and may amplify noisy outcomes.

$$
L=L_{\mathrm{PPO}}-\lambda\,\mathbb E_{\mathrm{menus}}\left[\frac{1}{n}\sum_a(R_a-\bar R)\operatorname{clip}(\log\rho_a,-0.2,0.2)\right].
$$

Every trained arm uses the 0.25 auxiliary coefficient during the 48-batch continuation. The control and primary policy share the same search settings and draft temperature. Combat and other decisions always use unit temperature in this experiment.

| Actor | Terminal target | Continuations per world | Draft T in continuation | Draft T at test |
| --- | --- | --- | --- | --- |
| base | Frozen joint prefix | 4 × 1 turn | — | 1 |
| full | (J + W) / 2 | 2 × 2 turns | 3 | 3 |
| win | W | 2 × 2 turns | 3 | 3 |
| unit | (J + W) / 2 | 2 × 2 turns | 1 | 1 |
| plain | (J + W) / 2 | 4 × 1 turn | 3 | 3 |
| cold | full weights | 2 × 2 turns | 3 | 1 |
| warm | unit weights | 2 × 2 turns | 1 | 3 |
| off / boost | full weights, graph disabled / quadrupled | 2 × 2 turns | 3 | 3 |

## Independent evaluation

Each row uses 1,000 starts. The same four blocks of 250 A10 openings are used throughout. Every test starts at floor one. Mean J includes losses. A separate frozen Pulse test scores winners. A dash denotes an empty denominator. Compare cold with unit and full with warm to hold inference temperature fixed.

| Hero | Actor | Act 1 | Act 2 | Wins | Pulse / wins | Pulse / starts | Mean J | Skip rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | base | 256 | 8 | 0 | — | 0.0% | 0.2770 | 0.15% |
| Ironclad | win | 29 | 0 | 0 | — | 0.0% | 0.1736 | 22.54% |
| Ironclad | unit | 249 | 6 | 0 | — | 0.0% | 0.2738 | 0.00% |
| Ironclad | plain | 221 | 6 | 0 | — | 0.0% | 0.2757 | 0.34% |
| Ironclad | full | 268 | 7 | 0 | — | 0.0% | 0.2851 | 0.61% |
| Ironclad | cold | 265 | 6 | 0 | — | 0.0% | 0.2912 | 0.01% |
| Ironclad | warm | 249 | 8 | 0 | — | 0.0% | 0.2613 | 0.29% |
| Ironclad | off | 265 | 9 | 0 | — | 0.0% | 0.2834 | 0.79% |
| Ironclad | boost | 267 | 7 | 0 | — | 0.0% | 0.2854 | 0.44% |
| Silent | base | 94 | 0 | 0 | — | 0.0% | 0.3336 | 0.39% |
| Silent | win | 18 | 0 | 0 | — | 0.0% | 0.1941 | 23.79% |
| Silent | unit | 78 | 0 | 0 | — | 0.0% | 0.3307 | 0.00% |
| Silent | plain | 111 | 2 | 0 | — | 0.0% | 0.3524 | 0.70% |
| Silent | full | 81 | 0 | 0 | — | 0.0% | 0.3314 | 0.67% |
| Silent | cold | 77 | 0 | 0 | — | 0.0% | 0.3357 | 0.00% |
| Silent | warm | 85 | 0 | 0 | — | 0.0% | 0.3171 | 0.65% |
| Silent | off | 81 | 0 | 0 | — | 0.0% | 0.3306 | 0.70% |
| Silent | boost | 84 | 2 | 0 | — | 0.0% | 0.3327 | 0.44% |

## Reproduction

Use the project's local simulator build trees and the locked environment inside `spirejoy/`. Start with fresh output directories. The prefix builder produces two blocks. Only the first enters the policies in this study. The isolated [event reader](spirejoy/g57_uid.py) uses instance IDs for overlapping plays.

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
uv run --locked python g64_pilot.py 6
uv run --locked python g64_reset.py 3
uv run --locked python g64_play.py
for arm in full win unit plain; do
  uv run --locked --with torch python g64_train.py "$arm" 3
done
uv run --locked --with torch python g64_pretrain.py 3
for job in replay audit breakdown transfer validate; do
  uv run --locked --with torch python "g64_${job}.py"
done
uv run --locked python g64_run.py 6 base win unit plain full cold warm off boost
uv run --locked python g64_review.py 3 win unit plain full
uv run --locked python g64_review.py merge
uv run --locked python g64_execution.py
uv run --locked python g64_search.py
uv run --locked python g64_wins.py
uv run --locked python g64_picks.py
uv run --locked python g64_report.py
~~~

The fixed-case diagnostic uses the original local discovery records. The first two commands below recreate them if absent.

~~~sh
uv run --locked --with torch python g62_train.py full 2
uv run --locked python g62_run.py 4 full
uv run --locked python g64_followup.py
uv run --locked python g64_release.py
~~~

The offline Apple Silicon macOS package lives at `spirejoy/runs/g64/Scratch64.zip` on the training machine. Follow `START.md` after extraction. Packaging verifies 18 first-opening replays. GitHub stores code and aggregate results. The live game advisor remains unchanged.
