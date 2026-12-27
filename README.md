# SpireJoy · Scratch 59

SpireJoy trains one Ironclad and Silent policy from random weights. A directed graph modifies draft logits. An independent rule model scores combat events at the end of a run. Training uses simulator self-play only. It excludes pretrained champions, demonstration targets, named-card incentives and bonuses for health, deck size and skipping.

**A10 research checkpoint.** With 1,000 paired starts per hero, the progress policy cleared Act 1 in 200 Ironclad and 104 Silent runs, up from 143 and 48 before the final block. Only 6 Ironclad and 1 Silent run cleared Act 2. Greedy inference lifted Act 1 clears to 269 and 154, but skipped zero rewards in 9,055 and 7,976 draft menus. None of the 15 configurations finished a run. The enjoyable fraction of wins remains undefined. The policy is available for offline testing. No live adviser was changed.

[Study, formulas and community picks](spirejoy/GRAPH59.md) · [Protocol](spirejoy/GRAPH59_PLAN.md) · [Results](spirejoy/results/graph59.json) · [Held-out branches](spirejoy/results/graph59-audit.json) · [Policy checks](spirejoy/results/graph59-validate.json) · [Deck context](spirejoy/results/graph59-context.json) · [Card usage](spirejoy/results/graph59-usage.json)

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


 Stage 1    Joint PPO, shared parameters and both towers   J / 2
 Stage 2    Same policy, paired PPO                        (J + win) / 2
            Progress and duration variants change the terminal reward.

 Separate experiment on the progress checkpoint
   Frozen encoder + Build block 2B → copy of Build MLP for draft only
   [take A] [take B] [take C] [skip]      two continuations per option
         └── stabilized positive advantages → soft KL targets
   Other build menus + combat keep their original parameters.
~~~

The [model](spirejoy/g26_model.py) shares embeddings and one attention block. Each tower has a separate second block, normalization and legal-option head. Each head reads the option vector, global vector and option type. The two fixed score offsets are included in sampling and PPO probability recomputation.

**Draft.** For each candidate, an existing component can point to a missing role. A target role with $n$ existing copies gets a gap feature of $1/(1+n)$. In the opposite direction, a role with $m$ existing partners gives supply $m/(m+2)$. Each feature takes the maximum over matched relations or zero for no match. Only these two of ten graph coefficients are active. The graph targets v0.115.0 and the simulator v0.111.0. Some relations can be missing. Turning the graph off at inference changed draft trajectories in 536 Ironclad and 422 Silent runs on the isolated draft variant. This experiment does not establish that the network internalized the graph.

**Combat.** For each legal option, the planner samples three worlds consistent with visible information, tries four randomized one-turn continuations per world and averages the best score in each world. It scores effective damage, defense, cancelled threats, kills, potions spent and battle outcomes. Search stays active during pretraining. The delay experiment extends the same planner by one turn with a 0.65 discount.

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

The [sustain variant](spirejoy/joyrm/sustained59.py) changes the last 64 batches only. It attenuates short-run joy and extends the progress horizon together. All reported J values use the original unscaled proxy.

$$
e=\min(1,f/16),\qquad R_s=0.5(W+(0.25+0.75e)J)+0.30(0.5e+0.25a)
$$

Each batch pairs two action streams across eight starts and two heroes. [PPO](spirejoy/g27_train.py) uses paired terminal return differences. At selected menus, it sweeps every legal option and uses centered action returns weighted by the old policy. It clips ratios to 0.8–1.2, weights draft, other build and combat at 0.30, 0.15 and 0.55, and takes up to two steps at 0.00065.

**Isolated draft experiment.** Starting from the 4,096-run progress checkpoint, [fit a copy of the readout](spirejoy/g59_fit.py) on 487 menus with 3,912 continuations. Only the draft path uses this copy. The target mixes the original probabilities with normalized squared positive advantages shared by both continuations. Mixing is capped at 35%. All 3,137 trainable parameters belong to that head. Other menus retain the parent policy. Neither the single-stream fit nor the paired fit uses human decisions.

## Independent evaluation

Each row uses the same 1,000 held-out A10 starts per hero. All policies sample at temperature 1 except the rows labeled greedy, which use the highest score for every decision. J includes losses. The paired intervals in the study condition on one training run.

| Hero | Policy | Act 1 clears | Act 2 clears | Wins | Mean J |
| --- | --- | ---: | ---: | ---: | ---: |
| Ironclad | Win only | 41 | 0 | 0 | 0.1750 |
| Ironclad | Strict two-stage | 169 | 3 | 0 | 0.2721 |
| Ironclad | Progress | 200 | 6 | 0 | 0.2322 |
| Ironclad | Sustain | 174 | 6 | 0 | 0.2292 |
| Ironclad | Progress before extension | 143 | 4 | 0 | 0.2259 |
| Ironclad | Isolated paired draft | 137 | 2 | 0 | 0.2264 |
| Ironclad | Isolated paired draft, graph off | 126 | 3 | 0 | 0.2218 |
| Ironclad | Isolated paired draft, two turns | 188 | 4 | 0 | 0.2316 |
| Ironclad | Win only, greedy | 126 | 3 | 0 | 0.2080 |
| Ironclad | Progress, greedy | 269 | 11 | 0 | 0.2481 |
| Ironclad | Sustain, greedy | 237 | 5 | 0 | 0.2374 |
| Silent | Win only | 6 | 0 | 0 | 0.1990 |
| Silent | Strict two-stage | 58 | 0 | 0 | 0.3166 |
| Silent | Progress | 104 | 1 | 0 | 0.3065 |
| Silent | Sustain | 87 | 0 | 0 | 0.2843 |
| Silent | Progress before extension | 48 | 0 | 0 | 0.2772 |
| Silent | Isolated paired draft | 49 | 0 | 0 | 0.2767 |
| Silent | Isolated paired draft, graph off | 50 | 0 | 0 | 0.2740 |
| Silent | Isolated paired draft, two turns | 49 | 1 | 0 | 0.2681 |
| Silent | Win only, greedy | 52 | 0 | 0 | 0.2447 |
| Silent | Progress, greedy | 154 | 4 | 0 | 0.3284 |
| Silent | Sustain, greedy | 140 | 0 | 0 | 0.3016 |

## Reproduction

Use the project's local simulator build trees and the locked environment inside `spirejoy/`. Start with fresh output directories. The prefix builder produces two blocks. Only the first enters the policies in this study. The isolated [event reader](spirejoy/g57_uid.py) uses instance IDs for overlapping plays.

~~~sh
uv run --locked python g56_runner.py
uv run --locked python g56_mix.py
uv run --locked --with torch python g56_train.py wide 3
for arm in victory strict course; do
  uv run --locked --with torch python g57_train.py "$arm" 3
done
uv run --locked python g59_pilot.py 3
for arm in victory strict course sustain; do
  uv run --locked --with torch python g59_train.py "$arm" 2
done
uv run --locked python g59_bank.py train 3
uv run --locked python g59_bank.py hold 3
uv run --locked --with torch python g59_fit.py
uv run --locked --with torch python g59_audit.py
uv run --locked --with torch python g59_validate.py
uv run --locked --with torch python g59_rank.py
uv run --locked python g59_run.py 6 win topWin strict course greedy sustain topSustain base topBase full topFull off delay single early
uv run --locked python g59_review.py 3 full base delay strict course sustain
uv run --locked python g59_review.py merge
uv run --locked python g59_report.py
uv run --locked python g59_release.py
~~~

On macOS Apple Silicon, extract `spirejoy/runs/g59/Scratch59.zip` and follow `START.md`. The packager replays one opening for each of 30 hero and policy combinations. The archive, raw trajectories and checkpoints stay local. This repository contains the code and evaluation summaries.
