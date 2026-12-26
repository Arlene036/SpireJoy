# SpireJoy · Scratch 34

A shared Transformer learns to build decks and fight as Ironclad and Silent from self-play. A directed graph modifies draft scores. A separate, deterministic reward model measures combat outcomes. Both towers start from random parameters. No author-trained weights, player decisions or preference labels enter training.

**Research checkpoint.** Keep the starting self-play policy. Ironclad cleared Act 1 in 57/1,000 tests and Silent in 12/1,000. Later milestones reached 63 and 20, with both paired intervals including zero. No policy cleared Act 2 in the primary test. The live advisor is unchanged.

[Report and card distributions](spirejoy/GRAPH34.md) · [Protocol](spirejoy/GRAPH34_PLAN.md) · [Results](spirejoy/results/graph34.json) · [Initialization](spirejoy/results/graph32-origin.json) · [Fixed menus](spirejoy/results/graph34-fixed.json) · [Boss replays](spirejoy/results/graph34-cases.json)

## Architecture

~~~text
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
             softmax over legal actions in the active tower

    Independent rule model → J from observed combat consequences
    Run outcomes → W and optional progress milestones
    Paired run PPO + local battle PPO + hard-fight replay PPO
    Optional pairwise loss on rare draft winners
                 gradients → both towers and shared block
~~~

The [policy](spirejoy/g26_model.py) embeds public state and legal action tokens. The build and combat towers have distinct second Transformer blocks and action heads. Each decision uses the shared block and one tower. Of 209,820 parameters, 209,810 are trainable. The [graph](spirejoy/knowledge/README.md) has ten fixed coefficients. The default adds 1.2 times the strongest missing support signal and 0.8 times the reverse supply signal to each draft logit. PPO recomputes the same adjustment. Unmapped cards get zero adjustment. The graph targets 0.115.0 and the simulator uses 0.111.0.

## Independent rule model

The [scorer](spirejoy/joyrm/settled30.py) averages over all recorded battles, including losses. It counts only the first eight turns, caps each component at one and requires attributed positive damage. It tracks delayed damage at settlement and verifies links from generated or newly marked instances to realized outcomes. Missing evidence can hide real effects.

~~~text
B = peak attributed damage in one turn / 60
C = peak productive resource transfers across adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = productive instances reused with an incoming resource link / 4
J_b = .35 B + .30 C + .20 F + .15 E
J   = mean(J_b)
~~~

There is no reward for a particular name, agreement with the graph, skipping, deck size or remaining HP. J has no human calibration. It does not directly score build completeness.

## Training

A single self-play checkpoint supplies both towers to all five arms. It has seen 12,800 runs, including joy-only pretraining and local combat training. Each arm resets Adam and trains on 32 batches of eight openings per hero with two independent samples per opening. Temperature is one. The 1,024 natural runs per arm remain intact. On one sampled draft per eligible first path, every legal action gets three paired continuations. This includes skipping when available.

~~~text
W = full-run victory
Early = .5 (W + J) + .15 any_elite + .35 act1
Later = .5 (W + J) + .10 act1 + .20 act2 + .20 clip((floor - 1) / 48, 0, 1)
Loss = .30 draft + .15 other + .20 combat + .35 local + .12 replay + optional pairwise term
~~~

The victory control uses W, drops local and replay training and assigns .55 to run-level combat. Draft advantages subtract the old policy expectation from each action's mean score. Sampled combat decisions include all legal actions. Hard encounters use four attempts from the first decision. PPO clips ratios to [0.8, 1.2] with at most two passes, a 0.012 KL stop and learning rate 0.00065.

Two arms add a [pairwise term](spirejoy/g34_train.py) to Later. A repeated winner beats every other action on all three draws with an initial probability below 1%. The single winner arm randomly samples as many rare first-draw winners as there are repeated winners in its own batch. The realized counts may differ across policies. The term sums softplus(old top logit minus challenger logit), scaled by 0.01 and divided by all swept menus. Both scores use the current network and the same graph adjustment as rollout.

## Evaluation

One sample for each of two blocks of 500 held-out A10 openings per hero. No search or retries. Linked clears average the fraction of fights won with a productive resource transfer during the first three turns. J is a proxy with no human calibration. No arm won a full run. Enjoyable wins per start are zero and the proportion among wins is undefined. The victory control made zero updates. Its tests reuse the identical starting export.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 57 | 0 | 11.439 | 0.2426 | 23.8% | 0.0% (3/6042) |
| Ironclad | Early milestones | 0/1000 | 45 | 0 | 10.894 | 0.2374 | 23.8% | 0.1% (4/5871) |
| Ironclad | Later milestones | 0/1000 | 63 | 0 | 11.504 | 0.2514 | 26.3% | 0.0% (1/6008) |
| Ironclad | Single winner | 0/1000 | 42 | 0 | 10.721 | 0.2193 | 18.9% | 2.4% (131/5545) |
| Ironclad | Repeated winner | 0/1000 | 51 | 0 | 10.642 | 0.2247 | 20.7% | 3.8% (217/5644) |
| Silent | Victory only | 0/1000 | 12 | 0 | 9.648 | 0.2975 | 47.4% | 0.0% (0/5074) |
| Silent | Early milestones | 0/1000 | 11 | 0 | 9.373 | 0.2946 | 46.0% | 0.0% (1/5117) |
| Silent | Later milestones | 0/1000 | 20 | 0 | 9.720 | 0.2960 | 46.2% | 0.0% (1/5096) |
| Silent | Single winner | 0/1000 | 7 | 0 | 9.164 | 0.2552 | 36.5% | 3.1% (145/4734) |
| Silent | Repeated winner | 0/1000 | 3 | 0 | 9.083 | 0.2749 | 42.5% | 3.1% (149/4751) |

Compare one training initialization only. The selection rule prioritizes more complete wins, then more Act 2 clears without fewer Act 1 clears in aggregate. The same blocks inform model selection and reporting.

## Offline replay

The local Apple Silicon package contains the simulator runner, five actor exports, training checkpoints, rule scorer and aggregated results. It does not install a live advisor.

~~~sh
chmod +x scratch34
uv run --no-project python play.py Silent 124303000
uv run --no-project python play.py Ironclad 124901000 --model horizon --trace example.json
uv run --no-project python play.py Silent 124303000 --model confirm --no-graph
~~~

## Reproduction

Run from spirejoy with fresh run directories. The simulator source tree, content tables, encoder and graph mapping are required. The following commands reconstruct the shared starting weights, build private runners and execute the evaluation. The victory control and starting point are identical in this run.

~~~sh
uv run --locked python g26_build.py
uv run --locked python g27_build.py
uv run --locked python g28_build.py
uv run --locked python g30_build.py
uv run --locked --with torch python g26_train.py two --arm two
uv run --locked --with torch python g27_graph.py strong
uv run --locked --with torch python g28_train.py practice
uv run --locked --with torch python g29_train.py delayed
uv run --locked --with torch python g30_train.py settled
uv run --locked python g31_build.py
uv run --locked --with torch python g31_train.py joint 2
uv run --locked python g32_build.py
uv run --locked --with torch python g32_train.py bridge 2
uv run --locked python g32_counter.py build
uv run --locked python g33_probe.py build
uv run --locked python g34_build.py
mkdir -p runs/g34
uv run --locked python g34_retry.py 4
for arm in win bridge horizon single confirm; do
  uv run --locked --with torch python g34_train.py "$arm" 2
done
uv run --locked python g34_menus.py 4
uv run --locked python g34_eval.py 6 pre bridge horizon single confirm
uv run --locked --with torch python g34_fixed.py 16
uv run --locked --with torch python g34_fixed.py
uv run --locked --with torch python g34_report.py
uv run --locked python g34_cases.py 4
uv run --locked --with torch python g34_specificity.py
uv run --locked python g34_sources.py
uv run --locked python g34_release.py
~~~
