# SpireJoy · Scratch 57

Can a randomly initialized deck-building and combat policy learn before it wins its first run? SpireJoy uses one shared policy for Ironclad and Silent, a directed knowledge graph at draft time, and an independent terminal rule model. All training trajectories come from the local simulator. There are no champion weights, human decisions or named-card incentives.

**Result.** With 1,000 paired A10 starts per hero, strict two-stage PPO moved Act 1 clears from 29 to 85 for Ironclad and from 9 to 32 for Silent. Adding progress feedback in the second stage raised these counts to 135 and 66. Combining progress with search distillation gave 137 and 64. No configuration won a run. The share of highlight wins among all wins is undefined, and no human preference assessment has been made. These are offline research policies. The live advisor remains unchanged.

The win-only control received no positive return in 4,096 main trajectories or 4,341 continuations. Its parameters stayed at initialization. In the strict arm all second-stage updates still came from the rule score. The experiment cannot measure a benefit from the full-run win signal yet.

[Study and community picks](spirejoy/GRAPH57.md) · [Protocol](spirejoy/GRAPH57_PLAN.md) · [Full results](spirejoy/results/graph57.json) · [Held-out menus](spirejoy/results/graph57-audit.json) · [Deck context](spirejoy/results/graph57-context.json) · [Skip experiment](spirejoy/results/graph57-skip.json) · [Replay validation](spirejoy/results/graph57-validate.json) · [Card usage](spirejoy/results/graph57-usage.json)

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
        softmax over legal options       softmax over legal options
           including skip                     including end turn

 Per block   U = RMSNorm(X)                     2 heads × 16
             Q = U Wq, K = U Wk, V = U Wv
             Y = X + SelfAttention(Q, K, V)
             H = Y + SwiGLU(RMSNorm(Y))          32 → 80 → 32


 Stage 1    Fight events → terminal JoyRM → J/2 → PPO on both towers
 Stage 2    Same weights, reset Adam
            Strict     (J + win)/2         → PPO on both towers
            Course     Strict + .30 C      → PPO on both towers
            Distill    Strict PPO          + combat KL after PPO
            Full       Course PPO          + combat KL after PPO
 Combat KL  [search offset_i] → softmax(1.5 × offset) → target
            [combat z_i]      → softmax(z)            → student
            Updates the shared encoder and combat path only
 Control    win → PPO throughout, same planner, graph and openings
~~~

The [two towers](spirejoy/g26_model.py) share the input encoder and one self-attention block. Each path has its own second block, normalization and legal-option readout. No learned query or extra actor selects the action. Build, combat and discard decisions are sampled over the legal menu. The fixed offsets are replayed inside PPO.

**Draft.** A directed graph increases a candidate logit when it fills a gap or has existing support. For a supported target group with $n$ existing copies the gap is $1/(1+n)$. The supply score for $m$ existing partners is $m/(m+2)$. Each channel takes its maximum over matched relations, with zero for no match. Eight other channels have zero coefficients, including the separate order signal. The graph targets v0.115.0 and the simulator targets v0.111.0, which leaves some relationships unmapped.

**Combat.** For each legal action, search samples three hidden states consistent with public observations. Each state contributes the best of four randomized one-turn continuations. Their mean is $Q_i$. The planner considers effective damage, damage blocked, threats cancelled, kills, potions spent and combat outcomes. The planner runs again at the next decision. Short-term search remains active during Joy-only pretraining.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) scores the complete trajectory once at the end of the run, including failed runs. Its capped components measure burst damage, observed resource chains, productive draws and supported reuse. Public gameplay [observations](spirejoy/HORIZON_VIDEO.md) motivate the delayed payoff audit. Neither the rule model nor PPO rewards following the graph, skipping, a smaller deck or remaining HP.

$$
J=\mathrm{mean}_b(0.35B_b+0.30C_b+0.20F_b+0.15E_b)
$$

$$
R_1=J/2,\quad R_{\mathrm{strict}}=(J+W)/2,\quad R_{\mathrm{win}}=W
$$

All policies start with the same random weights and static game tables. The [pretraining run](spirejoy/g56_train.py) masks full-run victory on main and branched trajectories. Four [second-stage experiments](spirejoy/g57_train.py) use that same prefix. Each stage uses 64 batches of 32 trajectories. Adam resets at the boundary. Win-only trains from the same initialization on both blocks. Each selected menu includes every legal alternative. The learner uses paired returns and, at swept decisions, all probability-weighted centered action returns. PPO clips ratios to 0.8–1.2. Draft, other build and combat weights are 0.30, 0.15 and 0.55. Adam uses a learning rate of 0.00065 for up to two updates per batch.

**Progress** adds $0.30C_t$ at termination during stage two. Over the 64 batches $t$ rises linearly from zero to one. Here $f$ is the number of fights cleared and $a$ counts the first two completed acts.

$$
C_t=(1-t)\min(1,f/4)+t(0.5\min(1,f/10)+0.5a/2)
$$

**Distillation** adds a separate post-PPO optimization step on up to 1,024 self-play combat menus per batch, in groups of 64. An independent Adam optimizer at 0.0015 updates the combat path and shared encoder. It matches raw network logits $z$ to one-turn search offsets $b$. The combined arm uses both interventions. Rollout budgets match. Compute and optimizer step counts differ.

$$
L_{\mathrm{combat}}=\mathbb{E}_s D_{\mathrm{KL}}(\mathrm{softmax}(1.5b_s)\Vert\mathrm{softmax}(z_s))
$$

## Independent A10 evaluation

Each row uses the same 1,000 held-out starts per character. J averages the terminal proxy over wins and losses. Skip rates here use all recorded draft menus. The report also gives rates on menus where skipping was legal.

| Hero | Training and inference | Act 1 clears | Act 2 clears | Wins | Skip rate | Mean J |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 29 | 1 | 0 | 20.31% | 0.1763 |
| Ironclad | Joy pretraining | 65 | 1 | 0 | 0.95% | 0.1994 |
| Ironclad | Strict two-stage | 85 | 0 | 0 | 0.40% | 0.2294 |
| Ironclad | Progress | 135 | 1 | 0 | 0.07% | 0.2227 |
| Ironclad | Distillation | 129 | 2 | 0 | 0.27% | 0.2370 |
| Ironclad | Combined | 137 | 2 | 0 | 1.03% | 0.2178 |
| Ironclad | Combined, graph off | 132 | 1 | 0 | 1.67% | 0.2168 |
| Ironclad | Strict, search off | 0 | 0 | 0 | 0.60% | 0.0864 |
| Ironclad | Combined, search off | 2 | 0 | 0 | 0.55% | 0.1603 |
| Silent | Win only | 9 | 0 | 0 | 21.07% | 0.1975 |
| Silent | Joy pretraining | 27 | 0 | 0 | 0.97% | 0.2350 |
| Silent | Strict two-stage | 32 | 0 | 0 | 0.31% | 0.2830 |
| Silent | Progress | 66 | 0 | 0 | 0.02% | 0.2786 |
| Silent | Distillation | 57 | 1 | 0 | 0.17% | 0.2995 |
| Silent | Combined | 64 | 0 | 0 | 0.98% | 0.2750 |
| Silent | Combined, graph off | 56 | 0 | 0 | 1.11% | 0.2722 |
| Silent | Strict, search off | 0 | 0 | 0 | 0.49% | 0.0843 |
| Silent | Combined, search off | 1 | 0 | 0 | 0.95% | 0.1893 |

## Reproduction

Use the local simulator build trees and the locked environment inside `spirejoy/`. Run with fresh output directories. The combat swap uses an isolated [instance-aware event reader](spirejoy/g57_uid.py) for overlapping plays. Only the first 64 batches of the prefix builder enter the stage-two experiments. The remaining batches are irrelevant to these policies. The training manifest verifies the prefix and static code hashes.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict course distill full; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
uv run --locked python g57_panel.py 3
uv run --locked --with torch python g57_audit.py
uv run --locked --with torch python g57_validate.py
uv run --locked python g57_eval.py 6 win pre strict course distill full off early swapBuild raw cool bareStrict barePre bareWin bareCourse bareDistill
uv run --locked python g57_uid.py 6
uv run --locked python g57_context.py
uv run --locked --with torch python g57_skip.py 4
uv run --locked python g57_case.py 3
uv run --locked python g57_review.py 4
uv run --locked python g57_report.py
uv run --locked python g57_release.py
~~~

The local macOS Apple Silicon package is `spirejoy/runs/g57/Scratch57.zip`. Extract and follow `START.md`. The packager verifies the first test opening for each of the 34 model and hero combinations using the archived weights. Only sources and aggregate reports are committed. The simulator, raw runs and checkpoints remain local.
