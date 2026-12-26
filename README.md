# SpireJoy · Scratch 53

Ironclad and Silent share an A10 policy with separate combat and draft Transformer blocks. A separate rule model scores the completed run. The policy starts from a random draw. The experiment uses static game data and simulation, with no champion weights, human actions, human rating targets or card-specific preferences. It leaves the live advisor unchanged.

**Research status** — All 16 configurations finished without a full victory on 1,000 A10 openings per hero. The 32,000 evaluations reuse 2,000 hero–opening combinations. Two capped games in one auxiliary control were replayed and counted as failures. Highlight wins per start are zero. The conditional rate among victories is undefined. No new human ratings were collected.

[Results, picks and denominators](spirejoy/GRAPH53.md) · [Evaluation](spirejoy/results/graph53.json) · [Fixed menus](spirejoy/results/graph53-panel.json) · [Post-hoc replay](spirejoy/results/graph53-usage.json) · [Development screen](spirejoy/results/graph53-screen.json)

## Model

~~~text
PUBLIC TOKENS     One bracket per token. Variable-length entity lists.
 Build   [run + hero] [map] [boss] [deck A ×2] [deck B+] [relic] [potion]
         [take C+] [take D] [take E] [skip]
 Combat  [run + hero] [enemy] [power] [hand X] [pile] [play X] [end turn]
 Choice  [combat state ...] [discard Y] [discard Z]

          ID + kind + section + pools + numeric MLP
          32 categorical fields, 210 numeric incl. 48 static
                    [x0] [x1] [x2] ... [xn]    width 32
                               |
                    Shared Transformer block 1
                   /                          \
      Draft option tokens                 Combat tokens
          + edgeᵢ L                         |
          L learned 10 → 32                  |
              |                              |
       Build block 2B                 Combat block 2C
              |                              |
    [optionᵢ, h0, kindᵢ]             [optionᵢ, h0, kindᵢ]
         shared MLP                      shared MLP
          /     \                             |
   card score   skip logit                 logit / 0.45
       |           |                           |
       |        sigmoid                        |
       |           |                           |
  card softmax   P(skip)                legal softmax
       × (1 − P(skip))                play or secondary choice

  Per block   U = RMSNorm(X)                   2 heads × 16
              Q = U Wq, K = U Wk, V = U Wv
              Y = X + SelfAttention(Q, K, V)
              H = Y + SwiGLU(RMSNorm(Y))       32 → 80 → 32

  Map only   [run] [map nodes ...] [option A] [option B] ...
             frozen copy of embed + blocks 1, 2B + head → legal softmax
  Other build decisions   frozen self-play actor → legal softmax
  Training only           independent terminal rules → J and W → PPO
~~~

The graph describes directed relations between current holdings, acquisition order and each offer. Its ten values enter through a learned projection before the draft block. The assisted edge actor has no direct score offset. Only menus with one decline option and otherwise all cards use the conditional distribution. If the decline logit is $s$ and card logits are $z$, then $P(\mathrm{skip})=\sigma(s)$ and $P(i)=(1-\sigma(s))\,\mathrm{softmax}(z)_i$. Other legal menus retain a categorical softmax. The simulator targets v0.111.0 and the graph targets v0.115.0. Unmapped relations have no direct bonus.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) scores terminal combat histories, including failed runs. J averages four capped fight-level signals with weights 0.35 for burst damage, 0.30 for resource chains that deliver outcomes, 0.20 for productive draw and 0.15 for reuse. Health, deck size, skipping, card names and graph agreement earn no reward.

The strict PPO comparison starts both policies with seed 511203. The victory control uses W for 4,096 episodes. The two-stage policy uses J/2 for 2,048 episodes followed by (J+W)/2 for the same number. The victory term was zero throughout natural runs and all forks. The control made no gradient steps. This is a cold-start comparison. Both checkpoints come from our own random initialization and share the same fixed graph prior during this phase.

The assisted edge actor starts from the joy-only checkpoint. It practices on 43,323 public combat states with blinded one-turn simulations, then fits equal-weight combat and draft cross-entropies with 1,519 draft menus, 6,083 actions and two continuations each. The data came from project self-play, including policies trained with progress. A matched control zeros the graph during joint rehearsal and subsequent PPO. Both share the previous warm-up.

A separate map actor learns from 1,023 matched decisions, 2,577 legal options and 5,154 continuations. Its target is the softmax of the mean terminal return divided by 0.02. The progress-assisted variant adds 0.25 per act cleared and 0.015 per final floor before scaling. These terms apply only to the auxiliary navigation objective. Both joint actors use this same frozen navigation model while updating combat and draft with clipped PPO for 2,048 episodes each. The objective remains (J+W)/2. At 256 menus per actor every legal action receives three continuations. Sampling and recomputed logits agree within 0.00002.

## Measurements

Each row reports mean floor, mean terminal rule score and counts of games that cleared each act. Search uses extra compute for every multi-action combat choice. The final row also uses a separate self-trained policy for non-map, non-draft decisions outside combat.

| Policy | Ironclad floor | Silent floor | Ironclad J | Silent J | Act 1 I / S | Act 2 I / S |
| --- | --- | --- | --- | --- | --- | --- |
| Victory PPO | 1.95 | 1.58 | 0.0872 | 0.0819 | 0 / 0 | 0 / 0 |
| Joy pretraining | 6.10 | 5.83 | 0.1294 | 0.1533 | 0 / 0 | 0 / 0 |
| Strict two-stage PPO | 6.23 | 6.09 | 0.1426 | 0.1743 | 0 / 1 | 0 / 0 |
| Assisted, no graph after warm-up | 8.86 | 8.00 | 0.1924 | 0.2249 | 5 / 2 | 0 / 0 |
| Assisted, learned graph input | 9.12 | 8.26 | 0.1932 | 0.2219 | 7 / 1 | 0 / 0 |
| Assisted, graph disabled at inference | 9.12 | 8.28 | 0.1931 | 0.2229 | 5 / 1 | 0 / 0 |
| Assisted, graph scaled by four | 9.08 | 8.28 | 0.1926 | 0.2207 | 6 / 1 | 0 / 0 |
| Assisted with search | 12.54 | 11.06 | 0.2398 | 0.2771 | 73 / 27 | 0 / 0 |
| Search and auxiliary decisions | 14.13 | 12.70 | 0.2599 | 0.3136 | 168 / 70 | 4 / 1 |

Against inference with the graph disabled, the projection changed 24 of 1,020 top choices on a common draft panel and at least one sampled pick in 237 of 2,000 paired games. Scaling it fourfold changed 73 top choices and 579 games. The stronger input lowered estimated returns on the fixed panel for both heroes. The aligned graph had no clear advantage over rotating the same features among offered cards. These comparisons use one training seed and a common continuation policy for the fixed panel.

## Reproduction

Run from `spirejoy/` with the matching [local simulator build trees and self-play prerequisites](spirejoy/GRAPH50_SETUP.md), game data and clean run folders. The strict baseline needs the scratch30 simulator. Auxiliary controls also require the project's self-play banks. The following commands cover the full comparison.

~~~sh
uv run --locked --with torch python g51_fresh.py fresh 3
uv run --locked --with torch python g51_fresh.py victory 3
uv run --locked python g50_search.py
uv run --locked python g50_bank.py 9 train panel
uv run --locked python g50_extend.py build
uv run --locked python g50_extend.py 8
uv run --locked python g50_branch.py
uv run --locked python g50_data.py 8
uv run --locked python g51_runner.py
uv run --locked python g51_infer.py
uv run --locked python g51_bank.py 8 train panel
uv run --locked python g52_infer.py
uv run --locked --with torch python g52_train.py
uv run --locked --with torch python g52_ppo.py 6
uv run --locked --with torch python g52_ablate.py
uv run --locked python g52_panel.py 4
uv run --locked python g53_runner.py
uv run --locked python g53_screen.py 7
uv run --locked python g53_data.py 9 train panel
uv run --locked --with torch python g53_nav.py
uv run --locked --with torch python g53_plain.py
uv run --locked --with torch python g53_ppo.py 5 edge plain
uv run --locked --with torch python g53_audit.py
uv run --locked python g53_eval.py 6 win pre strict parent terminal progress edge off gain plain search map all learned pilot team
uv run --locked python g53_usage.py
uv run --locked python g53_report.py
uv run --locked python g53_release.py
~~~

The local Apple Silicon bundle is written to `spirejoy/runs/g53/Scratch53.zip`. Extract it and follow `START.md`. The packager replays every actor on both heroes and checks the pick sequence, outcome, floor and terminal rule score. We publish the source and aggregate results. The weights, simulator and raw trajectories stay local.
