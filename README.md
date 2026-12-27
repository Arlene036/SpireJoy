# SpireJoy · Scratch 62

SpireJoy trains one Ironclad and Silent policy from random weights. A directed knowledge graph modifies draft scores. A separate rule model scores combat events at the end of a run. All training decisions come from simulator self-play. Training excludes pretrained champions, player demonstrations, named-card incentives and rewards for remaining HP, deck size or skipping.

**A10 result.** The mixed-restart policy cleared Act 1 on 219 of 1,000 Ironclad starts and 80 of 1,000 Silent starts. With the same schedule and the latest victory term masked, the counts were 260 and 112. All 14 configurations recorded zero full wins over 28,000 evaluation runs on shared openings. The strategy remains experimental.

**Where victory reached PPO.** In 32 batches, mixed restarts produced 16 primary training wins. Fifteen began in the last fight. All variation in victory outcomes came from one opening per hero. Replaying the full optimizer sequence found 1,173 combat, 22 other build and 14 draft decisions with nonzero victory advantage. Only one batch exposed drafting to this signal. In a separate test of 149 final-fight states with four fresh streams each, all six actors won twice.

**Delayed effects.** In the sole sampled `full` run that drafted Master Planner, the neural policy ranked it first on four of seven legal decisions. One-turn lookahead reduced its average probability from 18.81% to 0.0087%. [Replaying the first opportunity](spirejoy/results/graph62-followup.json) with 128 fresh streams per legal action yielded 79 fight wins after immediate play and 35 after the recorded action. This combat comparison describes one selected state. No card-specific override is used.

[Study, formulas and community picks](spirejoy/GRAPH62.md) · [Protocol](spirejoy/GRAPH62_PLAN.md) · [Metrics](spirejoy/results/graph62.json) · [Gradients](spirejoy/results/graph62-credit.json) · [Graph tests](spirejoy/results/graph62-audit.json) · [Lookahead](spirejoy/results/graph62-search.json) · [Replays](spirejoy/results/graph62-reset.json) · [Transfer](spirejoy/results/graph62-transfer.json) · [Win audit](spirejoy/results/graph62-wins.json)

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

      1/2 new starts              1/2 self-play restarts
       from floor 1           [Act 2] [Act 3] [boss] [final]
              |                     |  prefix excluded from PPO
              +----------+----------+
                         |
        Two new policy streams + all options at sampled menus
                         |
        Full fight history → independent terminal J and W
                         |
         Paired or menu advantages → clipped PPO → both towers

 EVALUATION   No saved prefix. The frozen Pulse test uses winning runs only.
~~~

The [model](spirejoy/g26_model.py) shares embeddings and one attention block. Each tower has a separate second block, normalization and legal-option head. Each head reads the option vector, global vector and option type. The two fixed score offsets are included in sampling and PPO probability recomputation.

**Draft.** For each candidate, an existing component can point to a missing role. A target role with $n$ existing copies gets a gap feature of $1/(1+n)$. In the opposite direction, a role with $m$ existing partners gives supply $m/(m+2)$. Each feature takes the maximum over matched relations or zero for no match. Only these two of ten graph coefficients are active. The graph targets v0.115.0 and the simulator v0.111.0. Some relations can be missing.

**Combat.** For each legal option, the planner samples three worlds consistent with visible information, tries four randomized one-turn continuations per world and averages the best score in each world. It scores effective damage, defense, cancelled threats, kills, potions spent and battle outcomes. Search stays active during pretraining.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) computes a terminal proxy. Each fight contributes four capped values. They measure peak effective damage per turn divided by 60, productive links in adjacent turns divided by 3, productive extra draws divided by 4 and distinct reused instances with support divided by 4. [Human playthroughs](spirejoy/HORIZON_VIDEO.md) motivate checks for resource recovery and delayed effects. No human enjoyment rating is inferred from a replay.

$$
J=\operatorname{mean}_{\text{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

[Pretraining](spirejoy/g56_train.py) masks full-run victory on primary and forked trajectories for 2,048 runs. The [strict route](spirejoy/g61_strict.py) uses another 6,400 runs of paired PPO with victory added to the proxy. The win-only control shares the same random initialization and uses the same graph and one-turn lookahead. The three formulas give the complete episode rewards for these comparisons.

$$
R_{\text{pre}}=J/2,\qquad R_{\text{strict}}=(J+W)/2,\qquad R_{\text{control}}=W
$$

The [training schedule](spirejoy/g62_schedule.py) adds 32 batches of 16 paired starts to each trainable arm. Eight start pairs per batch use new openings. For each hero four others draw from Act 2, Act 3 and the two final bosses. Some starts are inside successful training trajectories. The simulator restores history, then collects two new suffixes. Only the suffix enters PPO. J includes all fights. Controls without restarts use identical initial seeds and begin at floor one. Episode counts match, while decision counts and simulation cost differ.

The [loss](spirejoy/g27_train.py) uses the difference between paired terminal rewards. At selected draft and combat menus, every legal option receives a continuation. Those decisions integrate advantages under the old distribution, subtracting the old-policy mean return. The PPO ratio is clipped to [0.8, 1.2]. Weights for draft, other build and combat are 0.30, 0.15 and 0.55. Each batch takes up to two Adam steps at 0.00065.

| Actor | Incoming weights | Continuation | Objective |
| --- | --- | --- | --- |
| `base` | Two-stage | None | Frozen |
| `full` | Two-stage | Mixed restarts | (J + W) / 2 |
| `joy` | Two-stage | Mixed restarts | J / 2 |
| `open` | Two-stage | Floor one | (J + W) / 2 |
| `win` | Win only | Mixed restarts | W |
| `pure` | Win only | Floor one | W |

The win-only parent received no victory signal in 8,448 primary runs and remained at initialization. Both win-only branches share selected seeds with the two-stage arms. The `win` branch also shares later states created by the two-stage explorer. Neither represents a mature win-maximizing policy.

## Independent evaluation

All 14 configurations start at floor one on the same 1,000 A10 openings per hero. Act counts are cumulative. Mean J includes losses. The independent Pulse rule evaluates the last two bosses in winning runs. Its conditional rate is undefined without wins. Neither metric is a human rating. This study uses one training initialization.

On 160 fixed regular draft menus per hero, quadrupling the graph changed the top recommendation on 14 Ironclad and 7 Silent menus. Removing the graph changed it on 5 and 2. The neural score changes had near-zero mean cosine with graph scores after excluding skips and ties. These tests measure inference effects and alignment. They do not identify what the policy would have learned without the graph.

The sampled policies use unit temperature. The `off` and `boost` configurations set graph strength to zero and four times the training value during inference with `full`. Each `top` actor chooses the highest score of its namesake. The `greedy` actor does this for `full`.

| Hero | Actor | Act 1 | Act 2 | Wins | Pulse wins | Skip rate | Mean J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | `pure` | 31 | 1 | 0 | 0 | 19.11% | 0.1785 |
| Ironclad | `win` | 28 | 1 | 0 | 0 | 18.98% | 0.1779 |
| Ironclad | `base` | 243 | 8 | 0 | 0 | 0.18% | 0.2782 |
| Ironclad | `open` | 251 | 5 | 0 | 0 | 0.08% | 0.2838 |
| Ironclad | `joy` | 260 | 10 | 0 | 0 | 0.02% | 0.2909 |
| Ironclad | `full` | 219 | 10 | 0 | 0 | 0.02% | 0.2832 |
| Ironclad | `off` | 213 | 8 | 0 | 0 | 0.04% | 0.2820 |
| Ironclad | `boost` | 244 | 10 | 0 | 0 | 0.00% | 0.2855 |
| Ironclad | `topPure` | 118 | 1 | 0 | 0 | 0.13% | 0.2056 |
| Ironclad | `topWin` | 122 | 5 | 0 | 0 | 0.15% | 0.2093 |
| Ironclad | `topBase` | 301 | 11 | 0 | 0 | 0.00% | 0.2947 |
| Ironclad | `topOpen` | 335 | 13 | 0 | 0 | 0.00% | 0.3103 |
| Ironclad | `topJoy` | 326 | 17 | 0 | 0 | 0.00% | 0.3188 |
| Ironclad | `greedy` | 302 | 9 | 0 | 0 | 0.00% | 0.3097 |
| Silent | `pure` | 11 | 0 | 0 | 0 | 20.05% | 0.2054 |
| Silent | `win` | 12 | 0 | 0 | 0 | 19.92% | 0.2049 |
| Silent | `base` | 94 | 0 | 0 | 0 | 0.32% | 0.3268 |
| Silent | `open` | 114 | 1 | 0 | 0 | 0.15% | 0.3312 |
| Silent | `joy` | 112 | 2 | 0 | 0 | 0.01% | 0.3447 |
| Silent | `full` | 80 | 0 | 0 | 0 | 0.03% | 0.3325 |
| Silent | `off` | 81 | 0 | 0 | 0 | 0.03% | 0.3323 |
| Silent | `boost` | 81 | 1 | 0 | 0 | 0.03% | 0.3322 |
| Silent | `topPure` | 56 | 1 | 0 | 0 | 0.02% | 0.2473 |
| Silent | `topWin` | 58 | 0 | 0 | 0 | 0.02% | 0.2483 |
| Silent | `topBase` | 135 | 0 | 0 | 0 | 0.00% | 0.3559 |
| Silent | `topOpen` | 150 | 1 | 0 | 0 | 0.00% | 0.3576 |
| Silent | `topJoy` | 136 | 3 | 0 | 0 | 0.00% | 0.3807 |
| Silent | `greedy` | 130 | 1 | 0 | 0 | 0.00% | 0.3664 |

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
uv run --locked python g62_reset.py 2
uv run --locked python g62_play.py
uv run --locked python g62_panel.py hold 3
for arm in pure win open joy full; do
  uv run --locked --with torch python g62_train.py "$arm" 2
done
uv run --locked --with torch python g62_gradient.py 2
uv run --locked --with torch python g62_credit.py 3
uv run --locked --with torch python g62_first.py 2
uv run --locked --with torch python g62_validate.py
uv run --locked --with torch python g62_audit.py
uv run --locked python g62_path.py 2
uv run --locked python g62_transfer.py 3 base pure win open joy full
uv run --locked python g62_transfer.py merge
uv run --locked python g62_run.py 6 base pure win open joy full off boost topBase topPure topWin topOpen topJoy greedy
uv run --locked python g62_review.py 3 base full joy open
uv run --locked python g62_review.py merge
uv run --locked python g62_execution.py
uv run --locked python g62_search.py
uv run --locked python g62_followup.py
uv run --locked python g62_wins.py
uv run --locked python g62_report.py
~~~

With the local Chinese labels installed, run `uv run --locked python g62_example.py` to generate the localized training example, then `uv run --locked python g62_release.py` for the bundle. The case study reproduces a selected trajectory from this run. Its checks require the same simulator, seeds and deterministic checkpoints.

The offline Apple Silicon macOS bundle is `spirejoy/runs/g62/Scratch62.zip`. Extract it and follow `START.md`. The packager checks 28 replays after extraction. GitHub contains code and aggregate research results. No live advisor was updated.
