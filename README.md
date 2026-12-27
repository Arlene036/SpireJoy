# SpireJoy · Scratch 60

SpireJoy trains one Ironclad and Silent policy from random weights. A directed graph modifies draft logits. An independent rule model scores combat events at the end of a run. Training uses simulator self-play only. It excludes pretrained champions, demonstration targets, named-card incentives and bonuses for health, deck size and skipping.

**A10 offline research policy.** With the same 1,000 starts per hero, the joint policy cleared Act 1 in 214 Ironclad and 89 Silent runs at unit temperature. Greedy selection reached 349 and 146 clears. None of the 16 primary configurations finished a run. An exploratory fourfold graph multiplier produced one Ironclad win and no Silent wins. The reproduced win fell below the frozen Pulse cutoff for a highlight. The target of over 70% highlight wins remains unmet. No live advisor was changed.

The strict two-stage comparison uses the same starts. Act 1 clears rose from 59 and 18 after joy pretraining to 157 and 42 after strict fine-tuning. No fine-tuning rollout or fork won the full run. The victory term supplied no gradient. The binary control retained random network weights with graph and combat search active.

[Study, formulas and community picks](spirejoy/GRAPH60.md) · [Protocol](spirejoy/GRAPH60_PLAN.md) · [Results](spirejoy/results/graph60.json) · [Held-out branches](spirejoy/results/graph60-audit.json) · [Policy checks](spirejoy/results/graph60-validate.json) · [Card usage](spirejoy/results/graph60-usage.json)

[Stage comparison](spirejoy/results/graph60-stages.json) · [Graph context](spirejoy/results/graph60-context.json) · [Win audit](spirejoy/results/graph60-wins.json) · [Action sensitivity](spirejoy/results/graph60-signal.json) · [Graph multiplier check](spirejoy/results/graph60-boost.json) · [Temperature pilot](spirejoy/results/graph60-pilot.json)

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


 Stage 1    Joint PPO, shared parameters and both towers   J / 2
 Stage 2    Same policy, paired PPO                        (J + win) / 2
            Progress arm adds a terminal progress bonus.
            Local arm adds a centered encounter term on combat rows.
            No extra neural heads. JoyRM runs only at the episode boundary.
~~~

The [model](spirejoy/g26_model.py) shares embeddings and one attention block. Each tower has a separate second block, normalization and legal-option head. Each head reads the option vector, global vector and option type. The two fixed score offsets are included in sampling and PPO probability recomputation.

**Draft.** For each candidate, an existing component can point to a missing role. A target role with $n$ existing copies gets a gap feature of $1/(1+n)$. In the opposite direction, a role with $m$ existing partners gives supply $m/(m+2)$. Each feature takes the maximum over matched relations or zero for no match. Only these two of ten graph coefficients are active. The graph targets v0.115.0 and the simulator v0.111.0. Some relations can be missing. Disabling graph scores changed at least one draft choice in 454 Ironclad and 308 Silent runs on matched starts at unit temperature. This measures direct reliance at inference. Learning the underlying relationships requires separate evidence.

**Combat.** For each legal option, the planner samples three worlds consistent with visible information, tries four randomized one-turn continuations per world and averages the best score in each world. It scores effective damage, defense, cancelled threats, kills, potions spent and battle outcomes. Search stays active during pretraining.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) computes a terminal proxy. Each fight contributes four capped values. They measure peak effective damage per turn divided by 60, productive links in adjacent turns divided by 3, productive extra draws divided by 4 and distinct reused instances with support divided by 4. [Human playthroughs](spirejoy/HORIZON_VIDEO.md) motivate checks for resource recovery and delayed effects. No human enjoyment rating is inferred from a replay.

$$
J=\operatorname{mean}_{\text{fights}}(0.35B+0.30C+0.20F+0.15E)
$$

[Pretraining](spirejoy/g56_train.py) masks full-run victory on primary and forked trajectories for 2,048 runs. [Fine-tuning](spirejoy/g57_train.py) and its [continuation](spirejoy/g59_train.py) run for 4,096 more. Adam resets every 2,048 runs. The win-only control has the same initialization and search. No training branch won, so its advantages were zero and the control received no updates.

$$
R_{\text{pre}}=J/2,\qquad R_{\text{strict}}=(J+W)/2,\qquad R_{\text{control}}=W
$$

Progress adds $0.30 C_t$. With $f$ cleared encounters and $a$ cleared acts out of the first two, $t$ increases linearly from zero to one during the first 64 fine-tuning batches and remains one afterwards.

$$
C_t=(1-t)\min(1,f/4)+t(0.5\min(1,f/10)+0.25a)
$$

The [last 40 batches](spirejoy/g60_train.py) add 1,280 runs per arm, for 7,424 primary runs per arm in total. The four progress arms share a 6,144-run checkpoint. They cross two interventions.

* **Encounter credit** adds a centered result for the current fight to combat advantages only. The [baseline](spirejoy/joyrm/combat60.py) uses prior batches for that hero, act and room type, with one pseudo-win and one pseudo-loss. On swept combat menus the same term is centered under the old policy. Shared weights can propagate these gradients to build decisions.
* **Family temperatures** divide the complete scores by 0.30 in combat, 3.0 in drafting and 0.40 in other build menus. The control uses unit temperatures. The [sampler](spirejoy/g60_mix.py) and [PPO](spirejoy/g60_ppo.py) both include graph and planner offsets before scaling.

$$
A_{\mathrm{combat}}=R(\tau)-R(\tau')+\lambda\left(w_{\mathrm{fight}}-\frac{1+\mathrm{wins}}{2+\mathrm{visits}}\right),
\qquad \lambda\in\{0,0.25\}
$$

On each selected menu every legal action receives a continuation. Its advantage is the difference between its return and the return expected under the rollout probabilities. At other menus two independent streams with the same hero and opening provide the run-level difference. PPO clips the probability ratio to [0.8, 1.2] for the surrogate, weights draft, other build and combat losses by 0.30, 0.15 and 0.55, and takes up to two Adam steps per batch at 0.00065.

## Independent evaluation

Each row uses the same 1,000 A10 starts per hero. The model names match the offline runner. Act counts and wins are cumulative. Mean J includes losses. The primary comparison uses unit inference temperatures. The split columns in the study distinguish inference effects from changes to the learned parameters. These estimates cover one initialization.

| Hero | Policy | Act 1 | Act 2 | Wins | Skip rate | Mean J |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Win only (`win`) | 31 | 0 | 0 | 19.52% | 0.1771 |
| Ironclad | Progress prefix (`base`) | 196 | 6 | 0 | 0.07% | 0.2286 |
| Ironclad | Progress (`course`) | 201 | 2 | 0 | 0.02% | 0.2426 |
| Ironclad | Encounter credit (`local`) | 211 | 6 | 0 | 0.02% | 0.2533 |
| Ironclad | Split training (`temp`) | 191 | 4 | 0 | 0.01% | 0.2473 |
| Ironclad | Both interventions (`full`) | 214 | 6 | 0 | 0.02% | 0.2536 |
| Ironclad | Both, graph disabled (`off`) | 217 | 10 | 0 | 0.04% | 0.2534 |
| Ironclad | Win only, split inference (`winMixed`) | 28 | 0 | 0 | 21.71% | 0.1749 |
| Ironclad | Split training and inference (`warm`) | 196 | 6 | 0 | 1.69% | 0.2434 |
| Ironclad | Both, split inference (`mixed`) | 246 | 14 | 0 | 1.40% | 0.2558 |
| Ironclad | Both, draft T = 3 (`draft`) | 200 | 3 | 0 | 1.43% | 0.2411 |
| Ironclad | Both, combat T = 0.30 (`fight`) | 264 | 8 | 0 | 0.02% | 0.2650 |
| Ironclad | Both, other T = 0.40 (`route`) | 256 | 12 | 0 | 0.03% | 0.2631 |
| Ironclad | Win only, greedy (`topWin`) | 113 | 5 | 0 | 0.24% | 0.2076 |
| Ironclad | Progress, greedy (`topCourse`) | 247 | 6 | 0 | 0.00% | 0.2506 |
| Ironclad | Both, greedy (`greedy`) | 349 | 15 | 0 | 0.00% | 0.2876 |
| Silent | Win only (`win`) | 8 | 0 | 0 | 20.34% | 0.2012 |
| Silent | Progress prefix (`base`) | 118 | 0 | 0 | 0.19% | 0.3084 |
| Silent | Progress (`course`) | 83 | 1 | 0 | 0.03% | 0.3104 |
| Silent | Encounter credit (`local`) | 84 | 2 | 0 | 0.01% | 0.3279 |
| Silent | Split training (`temp`) | 82 | 3 | 0 | 0.01% | 0.3242 |
| Silent | Both interventions (`full`) | 89 | 0 | 0 | 0.01% | 0.3256 |
| Silent | Both, graph disabled (`off`) | 90 | 1 | 0 | 0.00% | 0.3230 |
| Silent | Win only, split inference (`winMixed`) | 8 | 0 | 0 | 24.97% | 0.1999 |
| Silent | Split training and inference (`warm`) | 92 | 1 | 0 | 1.59% | 0.3218 |
| Silent | Both, split inference (`mixed`) | 113 | 0 | 0 | 1.69% | 0.3322 |
| Silent | Both, draft T = 3 (`draft`) | 80 | 2 | 0 | 1.26% | 0.3089 |
| Silent | Both, combat T = 0.30 (`fight`) | 112 | 1 | 0 | 0.03% | 0.3403 |
| Silent | Both, other T = 0.40 (`route`) | 98 | 1 | 0 | 0.01% | 0.3376 |
| Silent | Win only, greedy (`topWin`) | 38 | 1 | 0 | 0.11% | 0.2403 |
| Silent | Progress, greedy (`topCourse`) | 135 | 0 | 0 | 0.00% | 0.3362 |
| Silent | Both, greedy (`greedy`) | 146 | 3 | 0 | 0.00% | 0.3612 |

## Reproduction

Use the project's local simulator build trees and the locked environment inside `spirejoy/`. Start with fresh output directories. The prefix builder produces two blocks. Only the first enters the policies in this study. The isolated [event reader](spirejoy/g57_uid.py) uses instance IDs for overlapping plays.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict course; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
for arm in victory strict course; do
  uv run --locked --with torch python g59_train.py "$arm" 2
done
uv run --locked python g60_mix.py
uv run --locked python g60_pilot.py 3
for arm in victory course local temp joint; do
  uv run --locked --with torch python g60_train.py "$arm" 2
done
uv run --locked python g60_bank.py hold 2
uv run --locked --with torch python g60_audit.py
uv run --locked --with torch python g60_validate.py
uv run --locked --with torch python g60_rank.py
uv run --locked --with torch python g60_signal.py
uv run --locked python g60_run.py 6 win base course local temp full off winMixed warm mixed draft fight route topWin topCourse greedy
uv run --locked python g60_stages.py 2
uv run --locked python g60_boost.py 3
uv run --locked python g60_boost_usage.py
uv run --locked python g60_wins.py
uv run --locked python g60_review.py 3 full base course local temp
uv run --locked python g60_review.py merge
uv run --locked python g60_report.py
uv run --locked python g60_release.py
~~~

On macOS Apple Silicon, extract `spirejoy/runs/g60/Scratch60.zip` and follow `START.md`. The packager verifies replays for all 34 hero and policy combinations. The extra `boost` actor multiplies graph scores by four with frozen weights. The local archive includes the executable, weights and study. GitHub contains only code and aggregate research results.
