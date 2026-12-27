# SpireJoy · Scratch 58

Can a randomly initialized deck-building and combat policy learn before it wins its first run? SpireJoy uses one shared policy for Ironclad and Silent, a directed knowledge graph at draft time, and an independent terminal rule model. All training trajectories come from the local simulator. There are no champion weights, human decisions or named-card incentives.

**Status.** No complete A10 wins in any of the 16 primary configurations. Highlight wins per start are zero. The share among wins is undefined. Human enjoyment has not been validated. These are offline research policies. The live advisor remains unchanged.

With 1,000 matched starts per hero, strict two-stage PPO cleared Act 1 in 97 Ironclad and 29 Silent games. Win-only cleared 30 and 6. Its weights never moved because none of the 4,096 main runs or 4,341 branches won. The strict arm also received zero positive victory signals. These experiments measure early progress and cannot identify an effect of the stage transition itself.

Private combat distillation with terminal progress yielded 139 and 51 clears. Extra draft fitting reduced these to 33 and 7. Transplanting only the combat path from the combined model into the private arm preserved 144 and 53 clears. Transplanting the entire build path yielded just 27 and 13. Changing only camp and upgrade decisions cut Ironclad Act 1 clears from 139 to 99. The current draft objective is unsuitable for deployment.

[Study and community picks](spirejoy/GRAPH58.md) · [Protocol](spirejoy/GRAPH58_PLAN.md) · [Full results](spirejoy/results/graph58.json) · [Held-out menus](spirejoy/results/graph58-audit.json) · [Deck context](spirejoy/results/graph58-context.json) · [Skip experiment](spirejoy/results/graph58-skip.json) · [Replay validation](spirejoy/results/graph58-validate.json) · [Card usage](spirejoy/results/graph58-usage.json)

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


 Stage 1    Fight events → independent terminal JoyRM → J/2
            Paired PPO → shared encoder + both towers
 Stage 2    Keep the weights and reset Adam
            PPO on both towers → optional private KL steps below

           Draft branch returns                 One-turn simulation
        [R_take A] [R_take B] [R_skip]     [b_play X] [b_play Y] [b_end]
          softmax(R / 0.05)                       softmax(1.5 b)
                 |                                       |
          KL to softmax(z_build)                KL to softmax(z_combat)
                 |                                       |
          Block 2B + norm + head                Block 2C + norm + head
                 └────── No KL update to the shared encoder ──────┘

 Return    Strict     (J + win)/2
           Progress   Strict + 0.30 × terminal progress
 Control   Win only   win in both stages, same planner and graph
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

All policies start with the same random weights and static game tables. The [pretraining run](spirejoy/g56_train.py) masks full-run victory on main and branched trajectories. All [second-stage experiments](spirejoy/g58_train.py) use that same prefix. The [control trainer](spirejoy/g57_train.py) supplies the matched reference checkpoints. Each stage uses 64 batches of 32 trajectories. Adam resets at the boundary. Win-only trains from the same initialization on both blocks. Each selected menu includes every legal alternative. The learner uses paired returns and, at swept decisions, all probability-weighted centered action returns. PPO clips ratios to 0.8–1.2. Draft, other build and combat weights are 0.30, 0.15 and 0.55. Adam uses a learning rate of 0.00065 for up to two updates per batch.

**Progress** adds $0.30C_t$ at termination during stage two. Over the 64 batches $t$ rises linearly from zero to one. Here $f$ is the number of fights cleared and $a$ counts the first two completed acts.

$$
C_t=(1-t)\min(1,f/4)+t(0.5\min(1,f/10)+0.5a/2)
$$

**Distillation** adds a separate post-PPO optimization step on up to 1,024 self-play combat menus per batch, in groups of 64. An independent Adam optimizer at 0.0015 updates only the second combat block, its norm and its head. A matched control also updates the shared encoder. It matches raw network logits $z$ to one-turn search offsets $b$. The combined arm also fits draft targets. Rollout budgets match. Compute and optimizer step counts differ.

$$
L_{\mathrm{combat}}=\mathbb{E}_s D_{\mathrm{KL}}(\mathrm{softmax}(1.5b_s)\Vert\mathrm{softmax}(z_s))
$$

**Draft training** uses the latest 128 all-action self-play menus and one continuation per action. After PPO, four batches of up to 32 menus update only the second build block, its norm and its head. Adam uses 0.00065. The explicit graph offset stays outside this loss. The uniform control has the same optimizer budget. Every auxiliary step group checks for changes outside its assigned parameters. All build decisions use the same readout.

$$
L_{mathrm{draft}}=mathbb E_s D_{mathrm{KL}}(mathrm{softmax}(R_s / 0.05)Vert mathrm{softmax}(z_s))
$$

## Independent A10 evaluation

Each row uses the same 1,000 held-out starts per character. J averages the terminal proxy over wins and losses. Skip rates here use all recorded draft menus. The report also gives rates on menus where skipping was legal.

| Hero | Training and inference | Act 1 clears | Act 2 clears | Wins | Skip rate | Mean J |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 30 | 0 | 0 | 19.78% | 0.1721 |
| Ironclad | Joy pretraining | 59 | 0 | 0 | 1.17% | 0.1973 |
| Ironclad | Strict two-stage | 97 | 2 | 0 | 0.52% | 0.2336 |
| Ironclad | Progress | 160 | 1 | 0 | 0.04% | 0.2251 |
| Ironclad | Progress + shared combat distillation | 133 | 2 | 0 | 1.06% | 0.2218 |
| Ironclad | Progress + private combat distillation | 139 | 4 | 0 | 0.47% | 0.2296 |
| Ironclad | Progress + draft fitting | 28 | 1 | 0 | 17.47% | 0.1749 |
| Ironclad | Private + uniform draft targets | 25 | 1 | 0 | 21.88% | 0.1696 |
| Ironclad | Private + branch targets | 33 | 0 | 0 | 19.66% | 0.1757 |
| Ironclad | Combined, graph off | 28 | 0 | 0 | 24.47% | 0.1696 |
| Ironclad | Private, search off | 0 | 0 | 0 | 0.55% | 0.1478 |
| Ironclad | Combined, search off | 0 | 0 | 0 | 20.46% | 0.1323 |
| Silent | Win only | 6 | 0 | 0 | 21.35% | 0.2044 |
| Silent | Joy pretraining | 22 | 1 | 0 | 1.16% | 0.2339 |
| Silent | Strict two-stage | 29 | 0 | 0 | 0.42% | 0.2837 |
| Silent | Progress | 51 | 0 | 0 | 0.05% | 0.2738 |
| Silent | Progress + shared combat distillation | 56 | 0 | 0 | 1.00% | 0.2739 |
| Silent | Progress + private combat distillation | 51 | 0 | 0 | 0.29% | 0.2843 |
| Silent | Progress + draft fitting | 15 | 0 | 0 | 16.88% | 0.2107 |
| Silent | Private + uniform draft targets | 8 | 0 | 0 | 23.12% | 0.1993 |
| Silent | Private + branch targets | 7 | 0 | 0 | 21.08% | 0.2077 |
| Silent | Combined, graph off | 4 | 0 | 0 | 24.64% | 0.2033 |
| Silent | Private, search off | 0 | 0 | 0 | 0.44% | 0.1826 |
| Silent | Combined, search off | 0 | 0 | 0 | 20.78% | 0.1463 |

[Component swaps](spirejoy/results/graph58-split.json) isolate draft decisions from all other build decisions with combat fixed. Further [localized swaps](spirejoy/results/graph58-routes.json) measure map, rest and shop effects separately. A [paired decomposition](spirejoy/results/graph58-attribute.json) splits the average one-decision return change into skip probability and relative card weights, averaging over both replacement orders. These exploratory tests reuse the evaluation starts or the fixed menus. Their intervals condition on these weights and continuations.

## Reproduction

Use the local simulator build trees and the locked environment inside `spirejoy/`. Run with fresh output directories. Evaluation uses an isolated [instance-aware event reader](spirejoy/g57_uid.py) for overlapping plays. Only the first 64 batches of the prefix builder enter the stage-two experiments. The remaining batches are irrelevant to these policies. The training manifest verifies the prefix and static code hashes.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict course distill full; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
uv run --locked --with torch python g57_validate.py
for arm in private rank combined flat; do
  uv run --locked --with torch python g58_train.py "$arm" 3
done
uv run --locked python g58_panel.py 3
uv run --locked --with torch python g58_audit.py
uv run --locked --with torch python g58_attribute.py
uv run --locked --with torch python g58_validate.py
uv run --locked python g58_run.py 6 win pre strict course shared private rank flat full off swapBuild swapCombat raw barePrivate bareShared privateOff
uv run --locked python g58_context.py
uv run --locked --with torch python g58_skip.py 4
uv run --locked python g58_split.py 4
uv run --locked python g58_routes.py 4
uv run --locked python g58_case.py 3
uv run --locked python g58_review.py 4
uv run --locked python g58_report.py
uv run --locked python g58_release.py
~~~

The local macOS Apple Silicon package is `spirejoy/runs/g58/Scratch58.zip`. Extract and follow `START.md`. The packager verifies the first test opening for each of the 32 model and hero combinations using the archived weights. Only sources and aggregate reports are committed. The simulator, raw runs and checkpoints remain local.
