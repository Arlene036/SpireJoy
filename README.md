# SpireJoy · Scratch 28

SpireJoy is a self-play experiment for Ironclad and Silent in *Slay the Spire 2*. It tests whether a policy can learn to build and use a deck that players would enjoy. The policy starts from random weights. A directed graph informs the draft tower. An independent rule model scores witnessed combat events. No pretrained author checkpoints, human actions or card-specific bonuses enter training.

**Research checkpoint only.** Every full A10 evaluation produced zero wins. The share of enjoyable wins among wins is undefined. The combat practice policy reaches higher floors than the matched mixed-reward control, but scores lower on the enjoyment proxy. No human preference validation or in-game deployment is claimed.

[Full report with card distributions](spirejoy/GRAPH28.md) · [Study plan](spirejoy/GRAPH28_PLAN.md) · [Paired results](spirejoy/results/graph28.json) · [Fixed-state comparisons](spirejoy/results/graph28-panel.json)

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
             softmax over legal actions on the active tower
                                 │
             clipped PPO updates both towers during training
      end of run    [fixed combat log scorer J]     [full victory W]
      practice only [all legal actions at sampled combat states]
                    [fight clear] [realized hit + block] [fight J]
~~~

Both heroes share 209,820 parameters. The public state and all legal candidates enter the shared Transformer. The active second block scores each option using its contextual representation, the global token and the action kind. The draft head adds a ten-feature graph projection. The simulator uses 0.111.0 and the graph targets 0.115.0. Unmapped candidates receive no graph adjustment.

## Training objectives

The [rule scorer](spirejoy/joyrm/scratch27.py) computes a run mean from the first eight turns of every recorded fight, including the final loss. A fight with no attributed damage scores zero. Each component is capped at one.

~~~text
B = peak attributed damage in one turn / 60
C = peak number of productive transfer edges across adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = productive instances reused with a direct resource link / 4
J27 = mean over fights of (.35 B + .30 C + .20 F + .15 E)
~~~

The cold-start score J26 counts productive repeats even without a direct transfer. W indicates full victory. Health, deck size, skips, community pick rates and following graph guidance provide no reward. The rule scores are proxies. The separate highlight evaluator applies to completed wins only.

**Cold-start comparison.** Each training batch contains eight openings with two independent policy samples per hero. The two-stage actor receives J26 for the first 512 episodes, then (W + J26) / 2 for 512 more with optimizer state preserved. The joy-only actor reproduces the exact midpoint. All full-budget controls train on the same schedule of openings. The warmup row is the half-budget checkpoint. Each evaluation uses the same 1,000 held-out openings per hero and sampling stream 41.

| Hero | Policy | Runs | Wins | Act-1-clears | Mean-floor | J26 | J27 | Skip-rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only from scratch | 1000 | 0 | 0 | 2.037 | 0.1475 | 0.0857 | 26.56% |
| Ironclad | Joy warmup | 1000 | 0 | 0 | 5.248 | 0.2118 | 0.1220 | 13.70% |
| Ironclad | Two stages | 1000 | 0 | 0 | 5.044 | 0.2361 | 0.1282 | 4.67% |
| Ironclad | Mixed throughout | 1000 | 0 | 0 | 4.334 | 0.2115 | 0.1062 | 36.25% |
| Ironclad | Joy throughout | 1000 | 0 | 0 | 5.307 | 0.2415 | 0.1398 | 1.66% |
| Silent | Victory only from scratch | 1000 | 0 | 0 | 1.657 | 0.1577 | 0.0787 | 27.51% |
| Silent | Joy warmup | 1000 | 0 | 0 | 5.343 | 0.2387 | 0.1429 | 15.54% |
| Silent | Two stages | 1000 | 0 | 0 | 5.569 | 0.2615 | 0.1540 | 4.53% |
| Silent | Mixed throughout | 1000 | 0 | 0 | 4.362 | 0.2337 | 0.1160 | 39.59% |
| Silent | Joy throughout | 1000 | 0 | 0 | 5.621 | 0.2766 | 0.1737 | 1.32% |

No actor experienced full victory during this training. Switching to the mixed objective halved the joy contribution without providing a positive victory example. Two stages improved mean floor relative to uniform mixing, but did not beat the joy-only control on either mean floor or J27. These comparisons use one training initialization.

[Matched cold-start results](spirejoy/results/graph28-stages.json) · [Joy-only control](spirejoy/results/graph28-joy.json)

**Combat practice.** All three continuation arms begin with the same self-trained policy. It has 512 joy-only episodes followed by 1,536 episodes of combat, act and victory milestones mixed with joy. The graph projection is fixed at 1.2 times the strongest missing support signal plus 0.8 times reverse supply. Each arm then trains on 2,048 natural runs. The victory-only arm never updates. The mixed arm optimizes (W + J27) / 2. The practice arm uses the same terminal objective with an additional local action comparison during its first 48 batches.

Each sampled draft branches to the end of the run for all legal candidates including skip. For the last two eligible fights of a run, one multichoice state per fight is sampled uniformly. Each action continues to the end of the fight under paired randomness. Replaying the sampled action must reproduce the complete event suffix and outcome. Only the practice arm learns from this combat panel. The first 48 batches include 3,071 panel states and 14,157 combat continuations. All evaluations use ordinary sampling without search.

~~~text
A_run = own return minus paired return
A_branch = action return minus mean return under the sampling policy
Q_combat = .45 fight clear + .35 min(1, (effective hit + actual block) / 40)
           + .20 fight joy
L_base = .30 draft + .15 other build + .55 combat
L_practice = .30 draft + .15 other build + .20 combat + .35 combat panel
~~~

Hit and block count the rest of the sampled turn. Each loss term uses clipped PPO with ratio limits 0.8 and 1.2. The final 16 batches use the base loss.

| Hero | Policy | Runs | Wins | Act-1-clears | Mean-floor | J26 | J27 | Skip-rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory continuation | 1000 | 0 | 0 | 6.289 | 0.2135 | 0.1455 | 4.01% |
| Ironclad | Mixed continuation | 1000 | 0 | 1 | 6.322 | 0.2652 | 0.1874 | 0.21% |
| Ironclad | Practice at batch 48 | 1000 | 0 | 2 | 7.262 | 0.2313 | 0.1749 | 0.02% |
| Ironclad | Practice at batch 64 | 1000 | 0 | 2 | 7.413 | 0.2335 | 0.1759 | 0.02% |
| Silent | Victory continuation | 1000 | 0 | 0 | 5.959 | 0.2564 | 0.1691 | 4.14% |
| Silent | Mixed continuation | 1000 | 0 | 0 | 6.000 | 0.3166 | 0.2233 | 0.30% |
| Silent | Practice at batch 48 | 1000 | 0 | 2 | 6.573 | 0.2787 | 0.2031 | 0.46% |
| Silent | Practice at batch 64 | 1000 | 0 | 0 | 6.308 | 0.2784 | 0.2018 | 1.98% |

The final practice policy gained 1.091 floors on Ironclad and 0.308 on Silent over mixed continuation. J27 fell by 0.0115 and 0.0215. The matched combat panel shows higher immediate damage and less actual block. Its fight-clear differences remain uncertain. In a [separate sensitivity test](spirejoy/results/graph28-scale.json), doubling the graph weight changed more first choices without consistent gains in mean floor. Neither result establishes that the policy understands a finished build.

## Local replay

The Apple Silicon archive contains the simulator, ten checkpoint labels, weights and an independent scorer. Use chmod +x scratch28 after extraction if necessary. The first example runs the literal two-stage policy. The second uses the combat practice checkpoint. Every replay reports the common J27 evaluation score.

~~~sh
uv run --no-project python play.py Silent 118303000 --model two
uv run --no-project python play.py Ironclad 118901334 --model practice
uv run --no-project python play.py Ironclad 118901334 --model practice --no-graph
~~~

## Reproduction

Run in the spirejoy directory with fresh output paths and the local simulator build tree, encoder, static content table and graph mapping available. The repository tracks code and aggregates. Reconstructing the experiment requires the corresponding local simulator and generated content. The [random initialization recipe](spirejoy/GRAPH26_PLAN.md) defines the shared starting point. Local checkpoint identity checks guard against using different models.

~~~sh
uv run --locked python g26_build.py
for arm in win joint two; do
  uv run --locked --with torch python g26_train.py "$arm" --arm "$arm"
done
uv run --locked --with torch python g26_train.py joy28 --arm two --switch 32
uv run --locked python g27_build.py
uv run --locked --with torch python g27_graph.py strong
uv run --locked python g28_build.py
for arm in win strict practice; do
  uv run --locked --with torch python g28_train.py "$arm"
done
uv run --locked python g28_eval.py 4 win win-off strict strict-off practice practice-off mid mid-off
uv run --locked --with torch python g28_summary.py
uv run --locked python g28_stages.py
uv run --locked python g28_joy.py
uv run --locked --with torch python g28_panel.py
uv run --locked python g28_graph.py
uv run --locked python g28_release.py
~~~

If the victory-only continuation updates, evaluate pre as well before generating summaries. The shared checkpoints in this study are verified against the recorded weight digests.
