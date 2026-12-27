# SpireJoy · Scratch 63

SpireJoy trains one Ironclad and Silent policy from random weights. A directed knowledge graph modifies draft scores. A separate rule model scores combat events at the end of a run. All training decisions come from simulator self-play. Training excludes pretrained champions, player demonstrations, named-card incentives and rewards for remaining HP, deck size or skipping.

**A10 evaluation.** All nine configurations recorded zero victories in 18,000 runs on shared openings. The fraction of wins qualifying as highlights is undefined. The primary two-turn policy cleared Act 1 in 200 of 1,000 Ironclad starts and 65 of 1,000 Silent starts. The matched victory-only control cleared 22 and 2. The strongest early result came from the one-turn auxiliary arm at 269 and 113. It cleared Act 2 only four times on Ironclad and never on Silent. These are offline research weights.

**What the policy learned.** Six of 256 swept draft menus in the primary arm gave different victory outcomes across options. All six came from one Ironclad opening. None of the 128 combat sweeps produced a difference in full-run victory. The auxiliary loss improved some early results but reduced the mass assigned to rare, repeatedly above-average alternatives in held-out menus under two-turn search. Disabling the graph changed 11 of 160 Ironclad and 3 of 160 Silent draft recommendations at fixed states.

**Execution.** The one-turn auxiliary policy drafted Grand Finale in 23 Silent runs. Only two offered a legal play. The primary policy drafted Master Planner once. Quadrupling graph weights at inference led to three acquisitions and zero deliberate plays across 25 eligible decisions. The study measures simulator outcomes and a rule proxy. It has no direct human rating of these runs.

[Full study and community pick rates](spirejoy/GRAPH63.md) · [Protocol](spirejoy/GRAPH63_PLAN.md) · [Results](spirejoy/results/graph63.json) · [Graph and rare menus](spirejoy/results/graph63-audit.json) · [Reset audit](spirejoy/results/graph63-reset.json) · [Controlled replays](spirejoy/results/graph63-followup.json) · [Victory checks](spirejoy/results/graph63-wins.json)

**Within-state crossover.** We forced the first available Master Planner play on a previously selected Silent turn. The table shows fight wins over 32 continuations per cell. Each column specifies plans per hidden world and turns per plan.

| Frozen actor | 2 × 1 | 4 × 1 | 2 × 2 | 4 × 2 |
| --- | --- | --- | --- | --- |
| short | 19 | 19 | 4 | 8 |
| full | 18 | 17 | 4 | 8 |

Increasing depth reduced fight wins at both widths in this single state. Playing the card immediately ranked first by fight wins among the six actions in every cell. In the primary setting the network assigned it 18.4% probability and the planner offset reduced that to 0.0114%. The two extra conditions consume different search budgets and changing width also changes later hidden-world draws. This selected case is excluded from training.

## Policy

~~~text
PUBLIC TOKENS   One bracket = one token. Entity lists vary with the state.
 Build  [hero + run] [map node] [boss] [deck A ×2] [deck B+] [relic] [potion]
        [take C+] [take D] [take E] [skip]
 Combat [hero + run] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice [combat entities ...] [discard Y] [discard Z]

      Per token  ID / kind / section / pooled IDs + numeric MLP
                 32 categorical fields, 210 numeric incl. 48 static
                       [x0] [x1] [x2] … [xn]   width 32
                                   |
                        Shared Transformer block 1
                    /                              \
           Build block 2B                    Combat block 2C
                RMSNorm                            RMSNorm
      [option_i, global, kind_i]         [option_i, global, kind_i]
           Build MLP → z_i                    Combat MLP → z_i
                    |                              |
         + 1.2 gap_i + 0.8 supply_i       + clip((Q_i − max Q)/12, −9, 0)
           draft offers only                  combat lookahead only
                    |                              |
        ÷ T_draft or T_other             ÷ T_combat
        softmax over legal options       softmax over legal options
           including skip                     including end turn

 Per block   U = RMSNorm(X)                     2 heads × 16
             Q = U Wq, K = U Wk, V = U Wv
             Y = X + SelfAttention(Q, K, V)
             H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32

 LEARNING
  Phase 1                 Terminal J / 2                 2,048 runs
  Phase 2                 Terminal (J + W) / 2           6,400 runs
  Phase 2 continuation    Same objective                 1,024 rolls

      8 new start pairs              8 restored state pairs
         from floor 1       [draft] [late draft] [Act 2 draft] [combat]
              |                      |  no prefix actions in gradient
              +-----------+----------+
                          |
         Two policy streams + all options at sampled menus
                          |
      Full fight history → independent rule model J + victory W
                          |
       Clipped PPO + optional uniform menu loss → both towers

 EVALUATION   From floor one. The frozen Pulse test uses wins only.
~~~

The [model](spirejoy/g26_model.py) shares embeddings and one attention block. Each tower has a separate second block, normalization and legal-option head. Each head reads the option vector, global vector and option type. The two fixed score offsets are included in sampling and PPO probability recomputation.

**Draft.** For each candidate, an existing component can point to a missing role. A target role with $n$ existing copies gets a gap feature of $1/(1+n)$. In the opposite direction, a role with $m$ existing partners gives supply $m/(m+2)$. Each feature takes the maximum over matched relations or zero for no match. Only these two of ten graph coefficients are active. The graph targets v0.115.0 and the simulator v0.111.0. Some relations can be missing.

**Combat.** Every legal action gets three sampled hidden worlds. Within each world the planner keeps the best result from four one-turn continuations or two two-turn continuations. The second turn carries a 0.75 discount. Effective damage, defense, reductions in incoming threats, kills, potion use and fight outcomes affect the score. The offset is applied again at each decision. Both schedules allow up to 12 simulated turns per action. Wall time and realized depth vary.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) computes a terminal proxy. Each fight contributes four capped values. They measure peak effective damage per turn divided by 60, productive links in adjacent turns divided by 3, productive extra draws divided by 4 and distinct reused instances with support divided by 4. [Human playthroughs](spirejoy/HORIZON_VIDEO.md) motivate checks for resource recovery and delayed effects. No human enjoyment rating is inferred from a replay.

$$
J=\operatorname{mean}_{\text{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

[Pretraining](spirejoy/g56_train.py) masks full-run victory on primary and forked trajectories for 2,048 runs. The [strict route](spirejoy/g61_strict.py) uses another 6,400 runs of paired PPO with victory added to the proxy. The win-only control shares the same random initialization and uses the same graph and matched lookahead. The three formulas give the complete episode rewards for these comparisons.

$$
R_{\text{pre}}=J/2,\qquad R_{\text{strict}}=(J+W)/2,\qquad R_{\text{control}}=W
$$

The [curriculum](spirejoy/g63_schedule.py) adds 1,024 trajectories to the second stage. Per hero and batch, four roots are new openings and four restore simulator states before decisions. These include drafts near the end of successful training trajectories. Restoration replays the history, keeps the prefix in the terminal score and excludes its actions from policy optimization. The W controls receive the same selected states. Their first 8,448 runs had no informative W comparisons and left weights at initialization. They are sparse-reward controls. No external policy enters training.

The protocol specified the first eligible menu. Inspection showed that the simulator uses reservoir sampling to select one matching menu across the suffix. This applies equally to all arms. The [fixed-state diagnostic](spirejoy/g63_followup.py) separately forces the exact decision index.

The [loss](spirejoy/g63_ppo.py) uses the difference between paired terminal rewards. At selected draft and combat menus, every legal option receives a continuation. Those decisions integrate advantages under the old distribution, subtracting the old-policy mean return. The PPO ratio is clipped to [0.8, 1.2]. Weights for draft, other build and combat are 0.30, 0.15 and 0.55. Each batch takes up to two Adam steps at 0.00065.

On a swept menu let $R_a$ denote one terminal return for each legal option and $\rho_a$ the new-to-old probability ratio. The optional loss gives each option equal initial weight. This is a biased auxiliary gradient and may amplify noisy outcomes.

$$
L=L_{\mathrm{PPO}}-\lambda\,\mathbb E_{\mathrm{menus}}\left[\frac{1}{n}\sum_a(R_a-\bar R)\operatorname{clip}(\log\rho_a,-0.2,0.2)\right].
$$

| Actor | Continuation reward | Simulated turns | Auxiliary weight |
| --- | --- | --- | --- |
| base | Frozen two-stage parent | 1 | — |
| short | (J + W) / 2 | 1 | 0 |
| wide | (J + W) / 2 | 1 | 0.25 |
| long | (J + W) / 2 | 2 | 0 |
| full | (J + W) / 2 | 2 | 0.25 |
| win | W | 1 | 0 |
| win2 | W | 2 | 0.25 |

## Independent evaluation

Four blocks of 250 unseen A10 openings per hero, paired across actors. Each run starts on floor one. The full actor is evaluated with normal, disabled (off) and quadrupled (boost) graph coefficients at inference. Mean J includes losses. The frozen Pulse indicator examines winning runs only. A dash means there are no wins to score.

| Hero | Actor | Act 1 clears | Act 2 clears | Wins | Pulse / wins | Pulse / starts | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | win | 31 | 0 | 0 | — | 0.0% | 0.1789 |
| Ironclad | win2 | 22 | 0 | 0 | — | 0.0% | 0.1720 |
| Ironclad | base | 217 | 6 | 0 | — | 0.0% | 0.2743 |
| Ironclad | short | 244 | 6 | 0 | — | 0.0% | 0.2856 |
| Ironclad | wide | 269 | 4 | 0 | — | 0.0% | 0.2916 |
| Ironclad | long | 165 | 2 | 0 | — | 0.0% | 0.2613 |
| Ironclad | full | 200 | 4 | 0 | — | 0.0% | 0.2665 |
| Ironclad | off | 197 | 3 | 0 | — | 0.0% | 0.2648 |
| Ironclad | boost | 215 | 3 | 0 | — | 0.0% | 0.2687 |
| Silent | win | 8 | 0 | 0 | — | 0.0% | 0.1970 |
| Silent | win2 | 2 | 0 | 0 | — | 0.0% | 0.1861 |
| Silent | base | 95 | 0 | 0 | — | 0.0% | 0.3274 |
| Silent | short | 85 | 0 | 0 | — | 0.0% | 0.3370 |
| Silent | wide | 113 | 0 | 0 | — | 0.0% | 0.3458 |
| Silent | long | 49 | 0 | 0 | — | 0.0% | 0.3056 |
| Silent | full | 65 | 0 | 0 | — | 0.0% | 0.3131 |
| Silent | off | 64 | 0 | 0 | — | 0.0% | 0.3106 |
| Silent | boost | 64 | 0 | 0 | — | 0.0% | 0.3144 |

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
uv run --locked python g63_pilot.py 4
uv run --locked python g63_bank.py 8
uv run --locked python g63_front.py 8
uv run --locked python g63_reset.py 2
uv run --locked python g63_play.py
for arm in win win2 short long wide full; do
  uv run --locked --with torch python g63_train.py "$arm" 2
done
uv run --locked --with torch python g63_replay.py
uv run --locked --with torch python g63_audit.py
uv run --locked --with torch python g63_breakdown.py
uv run --locked --with torch python g63_validate.py
uv run --locked python g63_run.py 6 base win win2 short wide long full off boost
uv run --locked python g63_review.py 2 win2 short wide long full
uv run --locked python g63_review.py merge
uv run --locked python g63_execution.py
uv run --locked python g63_search.py
uv run --locked python g63_wins.py
uv run --locked python g63_report.py
~~~

The optional fixed-case study needs the original local discovery records. Recreate them with the following commands if absent.

~~~sh
uv run --locked --with torch python g62_train.py full 2
uv run --locked python g62_run.py 4 full
uv run --locked python g63_followup.py
uv run --locked python g63_release.py
~~~

The verified Apple Silicon macOS bundle lives in `spirejoy/runs/g63/Scratch63.zip` in the training workspace. Extract it and follow `START.md`. The packager verifies 18 first-opening replays. GitHub stores code and aggregate research results. The live advisor remains unchanged.
