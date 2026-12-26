# SpireJoy · Scratch 55

**Can predicting the next three fights improve a draft?** On held-out Silent menus the new forecast reduced mean squared error for the next fight by 10.4% against a constant predictor. After removing differences between menus the reduction was just 0.3%. No configuration cleared an entire A10 run.

[Report and pick distributions](spirejoy/GRAPH55.md) · [Protocol](spirejoy/GRAPH55_PLAN.md) · [Run results](spirejoy/results/graph55.json) · [Forecast tests](spirejoy/results/graph55-audit.json) · [Usage](spirejoy/results/graph55-usage.json) · [Play opportunities](spirejoy/results/graph55-choices.json) · [Draft replays](spirejoy/results/graph55-offers.json)

## Policy

Ironclad and Silent share a two-tower Transformer. Every bracket in the input represents one public entity or action. Entity lists vary by state. The draft tower projects ten directed graph features for each option, based on the current deck, acquisition history and available choices. Missing relationships contribute zero. The learned projection enters the option token before the second attention block. The assisted actor has no direct graph score. The graph targets v0.115.0 and the simulator targets v0.111.0, so entity mapping remains a limitation.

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
  Search on    Combat logits + blinded rollout scores → best legal action
  Search off   Sample an action from the tower distribution

  Training only, both towers
     [optionᵢ 32] [global 32] [action kindᵢ 32]
              ├── actor readout above → action cross-entropy
              └── shared MLP 96 → 64 → SiLU → 7 sigmoid outputs
                  [clear 1] [clear 2] [clear 3] [next boss]
                  [chain] [productive draw] [supported reuse]

  Independent JoyRM   Completed fight events → J at episode end
                      Fixed rules, no trainable weights
~~~

The optional planner samples three hidden-state completions from the public position. For each legal action, it takes the best of four random continuations per completion and averages across completions. The main evaluation uses one turn. An additional replay diagnostic discounts the second turn's incremental score by half. Effective damage, blocks, kills, potion costs and combat outcomes determine this short-term score. The policy breaks close calls. The planner executes one action before recomputing. Planning requires extra compute.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) scores the entire combat history at run end, including failed runs. J averages four capped signals across fights. The weights are 35% for peak effective damage, 30% for resource chains that produce outcomes, 20% for productive draw and 15% for repeated use with support. The reward excludes named cards, health, deck size, skipping and graph agreement. Training uses no human gameplay, ratings or author-trained weights.

**Strict comparison.** [PPO](spirejoy/g51_fresh.py) initializes both actors from the same random seed 511203 with static game content and a fixed graph prior. The control receives victory W alone for 4,096 episodes. The two-stage arm uses J/2 for 2,048 episodes with victory removed from all return calculations, then (J+W)/2 for 2,048 episodes. No main or fork trajectory won. The victory control received zero gradient updates and the second stage had no advantage from W. These are frozen checkpoints evaluated on new openings.

**Assisted training.** The parent starts from our own joy-only checkpoint and includes additional combat and draft practice followed by joint PPO. The map and remaining out-of-combat actors stay frozen during the additional fit. Their training included auxiliary progression objectives. The assisted and strict training budgets differ.

[Four additional fits](spirejoy/g55_train.py) use the same self-play initialization, batch order and 320 AdamW updates. They jointly train the combat and draft blocks offline. Each minibatch includes ten menus per hero per decision family. For each sampled menu the simulator tries all legal actions, including skipping where available. Two matched continuations per action yield 22,568 training trajectories from 2,544 eligible menus. Held-out diagnostics use three continuations on 633 different menus.

The training-only forecast head estimates the probabilities of clearing one, two and three fights and the next unresolved boss. It also predicts resource chains, productive draw and supported reuse. Define G as the mean of the four progression targets with double weight for the boss, normalized by five.

- **Terminal** uses S = (J + W)/2. The prediction head sees detached features.
- **Predict** lets the auxiliary loss update the towers while keeping S fixed.
- **Joint** adds 0.20 G to S. This auxiliary objective leaves the independent JoyRM unchanged.
- **Open** also removes the parent logit prior from the combat training target. It retains the parent initialization and the draft prior.

The draft label is softmax over parent logits plus mean S divided by 0.03. Combat mixes 65% of this distribution with 35% of the one-turn planner distribution at temperature 18. Each tower contributes half the total loss. Its loss is the action cross-entropy plus 0.4 times the forecast loss. Forecasts use binary cross-entropy plus twice the mean squared error after subtracting the within-menu mean error. No future observations enter the deployed policy.

## A10 results

All 14 configurations used the same 1,000 held-out openings per hero. Each pair of columns shows Ironclad and Silent, respectively. J is the rule proxy averaged over all attempts. The highlight-win rate per attempt was zero throughout. The share among wins is undefined and no new human judgments were collected.

| Actor | First act cleared | Second act cleared | Run wins | Mean J |
| --- | --- | --- | --- | --- |
| win | 0 / 0 | 0 / 0 | 0 / 0 | 0.0854 / 0.0824 |
| strict | 1 / 0 | 0 / 0 | 0 / 0 | 0.1457 / 0.1777 |
| raw | 16 / 10 | 0 / 0 | 0 / 0 | 0.1999 / 0.2433 |
| return | 15 / 4 | 0 / 0 | 0 / 0 | 0.1961 / 0.2356 |
| predict | 19 / 6 | 0 / 0 | 0 / 0 | 0.1967 / 0.2355 |
| joint | 7 / 6 | 0 / 0 | 0 / 0 | 0.1941 / 0.2367 |
| off | 7 / 6 | 0 / 0 | 0 / 0 | 0.1945 / 0.2361 |
| open | 0 / 0 | 0 / 0 | 0 / 0 | 0.1153 / 0.1230 |
| team | 157 / 85 | 2 / 0 | 0 / 0 | 0.2573 / 0.3103 |
| rplan | 172 / 99 | 3 / 1 | 0 / 0 | 0.2642 / 0.3178 |
| pplan | 169 / 100 | 2 / 1 | 0 / 0 | 0.2631 / 0.3185 |
| full | 163 / 101 | 1 / 1 | 0 / 0 | 0.2603 / 0.3128 |
| poff | 163 / 104 | 2 / 2 | 0 / 0 | 0.2600 / 0.3131 |
| oplan | 167 / 79 | 2 / 2 | 0 / 0 | 0.2584 / 0.3136 |

The strict comparison uses `win` and `strict`. In the assisted comparison `raw` is the parent and `team` adds one-turn planning. The planned versions of `return`, `predict`, `joint` and `open` are `rplan`, `pplan`, `full` and `oplan`. The graph is disabled at inference for `off` and `poff`, matched to `joint` and `full`.

Adding planning to Joint improved first-act clearance by 15.6 and 9.5 percentage points. Relative to Terminal with the same planner, Joint lowered mean J by 0.00395 and 0.00500. Turning the graph on changed the top choice on 11 of 314 held-out draft menus. Scaling it by four changed 33 relative to graph-off, with lower estimated continuation scores for both heroes than at normal strength.

**Post-evaluation check.** On 24 distinct missed Master Planner offers we replayed every legal option under four matched streams. Holding the initial draft choice fixed to that option, the one-turn planner played it in 3 of 96 continuations and the two-turn planner in 16. We traced subsequent marked-card activations in 0 and 4 continuations respectively. Both cleared the next boss 9 times. This test was conducted after training and is excluded from all training data. The live advisor remains unchanged.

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
uv run --locked python g54_runner.py
uv run --locked python g55_bank.py 9 train panel
uv run --locked --with torch python g55_train.py
uv run --locked --with torch python g55_audit.py
uv run --locked python g55_suite.py 9 win strict raw team return predict joint off rplan pplan full poff open oplan
uv run --locked python g55_review.py 6
uv run --locked python g55_windows.py
uv run --locked python g55_offers.py 6
uv run --locked python g55_report.py
uv run --locked python g55_release.py
~~~

The Apple Silicon research bundle is written to `spirejoy/runs/g55/Scratch55.zip`. Extract it and follow `START.md`. Packaging checks all 28 actor and hero combinations against the recorded first opening, including the draft sequence, floor, outcome and terminal J. The code and aggregate results are published. The simulator, local weights and raw trajectories remain local.
