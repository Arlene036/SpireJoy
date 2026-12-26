# SpireJoy · Scratch 52

Ironclad and Silent share an A10 policy with separate combat and draft Transformer blocks. A separate rule model scores the completed run. The policy starts from a random draw. The experiment uses static game data and simulation, with no champion weights, human actions, human rating targets or card-specific preferences. It leaves the live advisor unchanged.

**Research status** — No complete victories across 22 configurations on the same 1,000 openings per hero. These 44,000 evaluations share 2,000 hero–opening combinations. The share of highlights among victories is undefined. The rule score has no new human validation.

[Report with pick rates and denominators](spirejoy/GRAPH52.md) · [Main evaluation](spirejoy/results/graph52.json) · [Matched decisions](spirejoy/results/graph52-audit.json) · [Graph attribution](spirejoy/results/graph52-channels.json) · [Graph interventions](spirejoy/results/graph52-isolate.json)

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
    + edgeᵢ w       |                          |
    w fixed     sigmoid                        |
       |           |                           |
  card softmax   P(skip)                legal softmax
       × (1 − P(skip))                play or secondary choice

  Per block   U = RMSNorm(X)                   2 heads × 16
              Q = U Wq, K = U Wk, V = U Wv
              Y = X + SelfAttention(Q, K, V)
              H = Y + SwiGLU(RMSNorm(Y))       32 → 80 → 32

  Other build decisions → frozen joy-only checkpoint → legal softmax
  Training only         → independent terminal rules → J and W → PPO

~~~

The graph describes directed relations between current holdings, acquisition order and each offer. Its ten values enter through a learned projection before the draft block and a fixed score on each card. Only menus with one decline option and otherwise all cards use the conditional distribution. If the decline logit is $s$ and card logits are $z$, then $P(\mathrm{skip})=\sigma(s)$ and $P(i)=(1-\sigma(s))\,\mathrm{softmax}(z)_i$. Other legal menus retain a categorical softmax. The simulator targets v0.111.0 and the graph targets v0.115.0. Unmapped relations have no direct bonus.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) scores terminal combat histories, including failed runs. J averages four capped fight-level signals with weights 0.35 for burst damage, 0.30 for resource chains that deliver outcomes, 0.20 for productive draw and 0.15 for reuse. Health, deck size, skipping, card names and graph agreement earn no reward.

The strict PPO comparison starts both policies with seed 511203. The victory control uses W for 4,096 episodes. The two-stage policy uses J/2 for 2,048 episodes followed by (J+W)/2 for the same number. The victory term was zero throughout.

The assisted actor starts at the joy-only checkpoint. It fits action values from masked one-turn simulations on 43,323 combat decisions, then jointly practices combat and 1,519 matched draft menus. The two cross-entropy losses have equal weight. Its warm-up uses additional self-play data from progress-trained actors. A final 2,048 on-policy episodes use clipped PPO on draft and combat with (J+W)/2 and three continuations per option at 256 sampled draft states. This adds 3,075 branch continuations. No run or continuation returned a nonzero W. Sampling and recomputation agree to within 0.000015 logit units. Online search is a separate evaluation mode.

## Measurements

| Policy | Ironclad mean floor | Silent mean floor | Ironclad J | Silent J | Act 1 clears I / S |
| --- | ---: | ---: | ---: | ---: | ---: |
| Victory PPO | 1.97 | 1.55 | 0.0849 | 0.0804 | 0 / 0 |
| Joy pretraining | 5.98 | 5.78 | 0.1255 | 0.1545 | 0 / 0 |
| Strict two-stage PPO | 6.29 | 5.88 | 0.1433 | 0.1728 | 0 / 0 |
| Joint rehearsal | 6.91 | 6.43 | 0.1411 | 0.1595 | 0 / 1 |
| Assisted PPO | 7.88 | 6.86 | 0.1780 | 0.2111 | 3 / 0 |
| Assisted PPO, graph off | 7.80 | 6.85 | 0.1810 | 0.2121 | 5 / 0 |
| Assisted PPO with online search | 10.73 | 9.31 | 0.2178 | 0.2608 | 51 / 11 |

**Graph compensation.** Among 834 non-tied card comparisons in 376 held-out menus, the learned signal opposed the fixed one in 823 comparisons after rehearsal and 809 after PPO. Repeating rehearsal with the same initial weights and the fixed offset removed reduced this to 139. Only 56/2,000 openings then changed a pick when the learned graph input was removed. The comparisons within a menu are correlated. These results support compensation under this initialization. They do not establish general understanding of synergies.

**Decision quality.** The trained actor's top choice was to take a card at all 21 sampled menus where declining beat every offer under three paired continuations. Declining more frequently is insufficient evidence of better decisions. The number of clear decline cases is small.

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
uv run --locked --with torch python g52_neutral.py
uv run --locked --with torch python g52_ablate.py
uv run --locked python g52_panel.py 4
uv run --locked --with torch python g52_audit.py
uv run --locked --with torch python g52_channels.py
uv run --locked python g52_eval.py 8 victory51 pre51 two51 combat52 split52 flat52 off52 fixed52 fixedflat52 search52 probe52 flatplan52
uv run --locked python g52_more.py 8 tuned52 tunedoff52 heavy52 equal52 tunedplan52 route52
uv run --locked python g52_isolate.py 8
uv run --locked python g52_report.py
uv run --locked python g52_release.py
~~~

The local Apple Silicon bundle is written to `spirejoy/runs/g52/Scratch52.zip`. Extract it and follow `START.md`. The packager replays each actor on both heroes and checks the pick sequence, outcome, floor and terminal score. We publish source and aggregate results. The weights, simulator and raw trajectories stay local.
