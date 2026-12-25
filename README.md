# SpireJoy · Scratch 27

SpireJoy studies enjoyable deck building and combat through self-play in *Slay the Spire 2*. One Transformer serves Ironclad and Silent. A directed graph supplies optional draft information. A separate rule model scores witnessed combat outcomes at the end of a run. All policy weights originate in random initialization. Training excludes pretrained policies from the game AI author, human decisions and card-specific rewards.

**Experimental checkpoint.** The agent is still learning Act 1. All full A10 evaluations ended without a victory. The proportion of enjoyable wins is undefined. A stronger graph prior changed draft behavior, but the observed survival gains mainly followed the combat policy in tower swaps.

[Architecture, loss and card distributions](spirejoy/GRAPH27.md) · [Main experiment](spirejoy/GRAPH27_PLAN.md) · [Graph study](spirejoy/GRAPH27_GRAPH.md) · [Results](spirejoy/results/graph27.json)

## Model
```text
RUN      [hero, A10, act, floor, HP, gold] [boss] [map] [relic] [potion] ...
BUILD    [deck A ×2] [deck B+] [offer A] [offer B+] [offer C] [skip] ...
COMBAT   [enemy] [power] [hand A] [hand B+] [pile] [play A → enemy] [end turn] ...

      ID + category + section + numerical MLP (including 48 static features)
                     [x₀] [x₁] [x₂] ... [xₙ]  width 32
                                 │
                   Shared Transformer block 1
                   U = RMSNorm(X)
                   Q = U Wq    K = U Wk    V = U Wv
                   Y = X + SelfAttention(Q, K, V)   2 heads × 16
                   X′ = Y + SwiGLU(RMSNorm(Y))      32 → 80 → 32
                         ┌───────┴─────────┐
           Build Transformer 2B      Combat Transformer 2C
           self-attention + FFN      self-attention + FFN
                    RMSNorm                   RMSNorm
                       │                         │
         SiLU(option + state + kind)    SiLU(option + state + kind)
                  Linear 32 → 1               Linear 32 → 1
                       │                         │
[ordered deck] → 10 graph fields                 │
[offer]        → w · fields ──→ + (draft only)   │
                       │                         │
             softmax over legal actions on the active tower
                                 │
      terminal fight logs → fixed ScratchJoy → J     full victory → W
                     pretrain J26   |   fine-tune (milestone + J27) / 2
                        paired returns + menu branches → clipped PPO
```

Both roles share 209,820 parameters. The two branches start from one common Transformer block. The selected branch contextualizes the state and scores legal actions. For draft options, a ten-dimensional graph projection can also use public acquisition order, missing support and existing coverage. The simulator targets 0.111.0 and the graph covers 0.115.0. Unmapped candidates get zero graph features.

## Reward and training

[The rule model](spirejoy/joyrm/scratch27.py) evaluates the first eight turns of each recorded encounter, including a final loss. It averages the results once per run. Each component is capped at one. A fight without attributable damage gets zero.

~~~text
B = peak attributed damage in a turn / 60
C = peak number of productive transfer edges in adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = reused productive instances with direct support on a repeat / 4
J = mean over encounters of (.35 B + .30 C + .20 F + .15 E)
~~~

A repeat must involve a new play of the same instance, a direct resource link from another instance on the repeat and actual damage or absorbed incoming damage. The proxy has no reward for health, deck size, skip rate or following graph advice. It has no independent human validation.

All arms share an initial 512 games of joy-only pretraining. Pretraining credits productive repeats before the extra support condition is introduced. Each fine-tuning arm resets Adam and samples 1,536 new games across 48 updates. Matched openings use two independent policy streams. On a subset of drafts, every legal choice gets a full continuation with paired randomness. The trainer replaces the sampled advantage at these menus with the expectation over legal actions, centered on the old policy. Suffix decisions never enter the ordinary PPO batches.

Clipped PPO weights drafts, other build decisions and combat at 0.30, 0.15 and 0.55. The curriculum uses (J + target) / 2. For 16 updates each, the target is completed fights capped at eight and divided by eight, then the average of that term and the fraction of the first two acts cleared, then a full victory. The strict arm uses (J + victory) / 2 throughout fine-tuning. The victory-only control received no informative returns and stayed at the shared midpoint.

## Main A10 evaluation

Each role uses 1,000 previously unseen matched starts per checkpoint. Actions are sampled. All checkpoint rows had zero full victories.

| Fine-tuning | Ironclad floor | Ironclad J | Silent floor | Silent J |
| --- | ---: | ---: | ---: | ---: |
| Victory only | 5.228 | 0.1252 | 5.425 | 0.1424 |
| Strict mixed reward | 6.119 | 0.1443 | 5.869 | 0.1776 |
| Curriculum | 5.933 | 0.1426 | 6.171 | 0.1746 |

The curriculum reached slightly deeper floors on Silent and shallower floors on Ironclad than strict mixing. Neither role showed a clear J gain against strict mixing. The curriculum reached an act clear only once in natural training, after the act term was removed. No arm received positive full-victory feedback.

## Graph intervention

On a separate panel of 1,000 starts per role, two curriculum arms used a fixed zero or positive readout during fine-tuning. The positive adjustment is 1.2 times the largest forward gap plus 0.8 times reverse support. Both arms share graph exposure during joy-only pretraining. Each actor was evaluated with and without that adjustment. Pick rates below use only menus containing at least one supported candidate.

| Training / inference | Ironclad supported pick | Ironclad floor | Silent supported pick | Silent floor |
| --- | ---: | ---: | ---: | ---: |
| Off / off | 43.4% | 5.422 | 42.1% | 5.712 |
| Off / on | 63.5% | 5.443 | 62.4% | 5.707 |
| Strong / off | 45.5% | 6.206 | 38.4% | 5.880 |
| Strong / on | 66.2% | 6.229 | 62.4% | 5.912 |

[Crossed results](spirejoy/results/graph27-cross.json) · [Identical menus](spirejoy/results/graph27-menus.json) · [Tower swaps](spirejoy/results/graph27-towers.json) · [Matched branch case](spirejoy/results/graph27-case.json)

With the direct adjustment removed, swapping only the combat export into the off-trained actor increased mean floor by 0.792 on Ironclad and 0.164 on Silent. Swapping only the build export changed those values by 0.012 and 0.029. Each export includes its own copy of the shared block. The strongly guided arm recorded lower transfer and reuse scores than the off-trained arm. This study used a single initialization. Paired intervals in the report cover evaluation starts only.

## Local replay

Extract the Apple Silicon package. Run `chmod +x scratch27` if the executable bit was lost. The first command replays the only Silent act clear in the strong/on panel. The second keeps the policy and removes the direct graph adjustment.

~~~sh
uv run --no-project python play.py Silent 117403396 --model strong-on
uv run --no-project python play.py Silent 117403396 --model strong-off
~~~

The default model is `curriculum`. The package contains nine inference variants and the independent scorer. It does not install an assistant in the game.

## Reproduction

Run in `spirejoy` with a fresh output workspace. The local simulator, public encoder, game content table, graph mapping, event recorder and the self-play pretraining midpoint are prerequisites. Git tracks source and aggregates. The [pretraining recipe](spirejoy/GRAPH26_PLAN.md) and [runner](spirejoy/g26_train.py) identify the midpoint. Rebuilding requires the corresponding local simulator sources.

~~~sh
uv run --locked python g27_build.py
for mode in win strict curriculum; do
  uv run --locked --with torch python g27_train.py "$mode"
done
uv run --locked python g27_eval.py 4 win strict curriculum fight mid strict-off curriculum-off
uv run --locked --with torch python g27_summary.py
for mode in blind strong; do
  uv run --locked --with torch python g27_graph.py "$mode"
done
uv run --locked python g27_cross.py 4 blind-off blind-on strong-off strong-on
uv run --locked --with torch python g27_cross.py report
uv run --locked --with torch python g27_menus.py
uv run --locked python g27_swap.py build_only
uv run --locked python g27_swap.py combat_only
uv run --locked python g27_swap.py report
uv run --locked python g27_case.py
uv run --locked python g27_release.py
~~~

If the victory-only control updates, evaluate `pre` as well before running the summary. The replay case requires an observed Act 1 clear and matching public states at the first divergent draft.
