# SpireJoy · Scratch 54

**Can a victory signal reach the draft policy from the last fight?** In this experiment adding the victory term changed the top choice on one of 1,020 fixed draft menus. All 7,572 draft continuations lost. Only two Ironclad openings supplied final-boss decisions with different win rates across legal actions.

[Full report and card pick rates](spirejoy/GRAPH54.md) · [Training and evaluation](spirejoy/results/graph54.json) · [Paired diagnostics](spirejoy/results/graph54-audit.json) · [Legal play windows](spirejoy/results/graph54-usage.json) · [First opportunity forks](spirejoy/results/graph54-choices.json)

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

  Training                        Parameters receiving gradients
  Draft fork returns → CE         Shared block, graph L, Build block and head
  Combat rollouts    → CE         Shared block, Combat block and head
  Last boss forks    → CE         Shared block, Combat block and head
  End of run         → JoyRM      Fixed rules, no gradients to the judge
~~~

The optional planner samples three hidden-state completions from the public position. For each legal action, it takes the best of four random continuations per completion and averages across completions. The two-turn setting discounts the second turn's incremental score by half. Effective damage, blocks, kills, potion costs and combat outcomes determine this short-term score. The policy breaks close calls. The planner executes one action before recomputing. Planning requires extra compute.

## Training

[JoyRM](spirejoy/joyrm/settled30.py) scores the entire combat history at run end, including failed runs. J averages four capped signals across fights. The weights are 35% for peak effective damage, 30% for resource chains that produce outcomes, 20% for productive draw and 15% for repeated use with support. The reward excludes named cards, health, deck size, skipping and graph agreement. Training uses no human gameplay, ratings or author-trained weights.

**Strict comparison.** [PPO](spirejoy/g51_fresh.py) initializes both actors from the same random seed 511203 with static game content and a fixed graph prior. The control receives victory W alone for 4,096 episodes. The two-stage arm uses J/2 for 2,048 episodes with victory removed from all return calculations, then (J+W)/2 for 2,048 episodes. No main or fork trajectory won. The victory control received zero gradient updates and the second stage had no advantage from W. These are frozen checkpoints evaluated on new openings.

**Assisted training.** The parent starts from our own joy-only checkpoint and includes additional combat and draft practice followed by joint PPO. The map and remaining out-of-combat actors stay frozen during the additional fit. Their training included auxiliary progression objectives. The assisted and strict training budgets differ.

[Three matched fits](spirejoy/g54_train.py) start from this parent with identical data, minibatch order and 384 AdamW steps. The offline objective combines 55% combat cross-entropy, 35% draft cross-entropy and 10% final-boss cross-entropy. It uses 27,132 combat decisions, 899 standard draft menus and 152 final-boss decision records. Short and long use one-turn and two-turn combat targets respectively. Mixed uses the long target and enables W in the additional fit.

- Combat targets mix 65% softmax over simulation scores at temperature 18 and 35% uniform over maximizing actions.
- Draft and final-boss targets add mean (J + bW)/2 divided by temperature to the frozen parent logits before softmax. Only mixed sets b to one. Draft uses 0.015 and final combat uses 0.05. The final-boss term only updates combat and shared parameters directly.

## A10 evaluation

Each row uses the same 1,000 new openings per hero. Counts below are cumulative progress from the first floor. Across 22,000 evaluations there were **zero victories**. Rule-based highlight wins per start were zero and their fraction among wins is undefined. One capped Ironclad run in the one-turn parent was reproduced and counted as a loss. No human preference evaluation was performed. The live advisor is unchanged.

| Actor | Online planner | Ironclad Act I / II clears | Silent Act I / II clears | Ironclad mean J | Silent mean J |
| --- | --- | ---: | ---: | ---: | ---: |
| Victory only (win) | Off | 0 / 0 | 0 / 0 | 0.0845 | 0.0796 |
| Strict two-stage (strict) | Off | 0 / 0 | 0 / 0 | 0.1429 | 0.1757 |
| Parent (raw) | Off | 16 / 0 | 2 / 0 | 0.2037 | 0.2482 |
| Parent (team) | One turn | 165 / 2 | 74 / 1 | 0.2574 | 0.3145 |
| Parent (dual) | Two turns | 172 / 1 | 68 / 0 | 0.2596 | 0.3093 |
| Short (single) | Off | 18 / 0 | 1 / 0 | 0.1987 | 0.2405 |
| Long (future) | Off | 12 / 0 | 2 / 0 | 0.2019 | 0.2480 |
| Mixed (joint) | Off | 8 / 0 | 5 / 0 | 0.2028 | 0.2453 |
| Mixed, graph off (off) | Off | 13 / 0 | 6 / 0 | 0.2029 | 0.2460 |
| Long (guided) | Two turns | 152 / 2 | 73 / 0 | 0.2584 | 0.3147 |
| Mixed (full) | Two turns | 156 / 0 | 68 / 0 | 0.2601 | 0.3140 |

**What transferred?** Turning off the graph at inference changed the top action on 30 of 1,020 fixed draft menus. Multiplying the graph features by four changed 87 relative to graph off, but lowered the estimated return against normal scale for both heroes under the fixed continuation policy.

**What did the last fight teach?** We replayed verified prefixes from practice runs and tried all 836 legal options across 152 final-boss menus with four continuations each. Only 11 menus had differing win rates. Adding W changed the target's top action on eight of those menus and the trained policy's top action on three. Reusing the same 38 prefixes with fresh policy streams gave the same single victory in 152 attempts for each of four actors. These conditional replays share four starting positions. They are excluded from the floor-one results.

**What did the policy actually play?** The mixed model with online planning drafted Master Planner in four runs and never played it despite 26 legal decisions. Forcing it at the first opportunity in each run produced 14 of 16 suffixes with a later discard. Only five showed a traceable automatic play of a newly marked card. Card names select post-evaluation diagnostics only. These tests cannot determine an optimal strategy.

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
uv run --locked python g54_prefix.py 8
uv run --locked python g54_runner.py
uv run --locked python g54_roll.py 8
uv run --locked python g54_late.py 8
uv run --locked python g54_probe.py
uv run --locked python g54_bank.py 7
uv run --locked python g54_terminal.py 7
uv run --locked --with torch python g54_train.py
uv run --locked python g54_tail.py build
uv run --locked python g54_tail.py 4
uv run --locked --with torch python g54_audit.py
uv run --locked python g54_eval.py 8 win strict raw team dual single future joint off guided full
uv run --locked python g54_usage.py
uv run --locked python g54_choices.py 6
uv run --locked python g54_report.py
uv run --locked python g54_release.py
~~~

The Apple Silicon research bundle is written to `spirejoy/runs/g54/Scratch54.zip`. Extract it and follow `START.md`. The packager replays every actor on both heroes and checks the pick sequence, floor, outcome and terminal J. Source and summary results are published. The simulator, local weights and raw trajectories stay local.
