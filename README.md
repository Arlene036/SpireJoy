# SpireJoy · Scratch 32

A two-tower Transformer trains on self-play as Ironclad and Silent in *Slay the Spire 2*. A separate rule model scores combat events after each run. A directed graph adjusts the drafting policy. No author-trained weights, human actions or ratings enter training.

**Research checkpoint.** The default Milestones actor cleared Act 1 on 64/1,000 Ironclad starts and 18/1,000 Silent starts. No actor cleared Act 2 or won A10. The share of enjoyable wins among wins is undefined. The scorer is a proxy for play patterns. Human enjoyment remains unverified. The live advisor is unchanged.

[Full report and card distributions](spirejoy/GRAPH32.md) · [Experiment plan](spirejoy/GRAPH32_PLAN.md) · [Results](spirejoy/results/graph32.json) · [Weight provenance](spirejoy/results/graph32-origin.json) · [Common menus](spirejoy/results/graph32-fixed.json) · [Branch signals](spirejoy/results/graph32-support.json)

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
    Run outcomes → W, elite clear, Act 1 clear
    Paired run PPO + legal-action panels + hard-fight replay PPO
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

The [provenance check](spirejoy/g32_origin.py) regenerates both initial networks from random seed 261206, compares each tensor and verifies the recorded checkpoint handoffs. The current five arms start from a single self-trained parent with 10,752 natural runs, including a joy-only phase and battle practice. They use a new Adam optimizer at 0.00065, 64 batches of 8 openings per hero with two action streams each, temperature 1, PPO ratio clipping to [0.8, 1.2] and up to two epochs. Each arm adds 2,048 natural runs. Branch simulation cost differs by arm.

The [trainer](spirejoy/g32_train.py) compares two returns on the same opening. At selected draft menus it tries every legal action and centers the results under the sampling policy. The same graph coefficients enter sampling and PPO. Local battle panels score legal moves by 0.45 times the battle clear indicator plus 0.20 times battle J. Full-fight training uses four attempts from the same first decision in each elite and boss battle. It verifies the original replay, then gives each attempt its clear indicator minus the other three attempts' mean. This term has weight 0.12. Only natural paths advance the run.

| Actor | Terminal reward | Battle training | Graph |
| --- | --- | --- | --- |
| win | W | Run outcome only | 1× |
| joint | (W + J) / 2 | Local actions | 1× |
| replay | (W + J) / 2 | Local actions and full fights | 1× |
| bridge | (W + J) / 2 + M | Local actions and full fights | 1× |
| strong | (W + J) / 2 + M | Local actions and full fights | 2× |

W records a complete A10 victory. M gives 0.15 once for clearing an elite and 0.35 once for completing Act 1. Neither changes the reported J. The victory-only arm saw no wins and made zero updates. Its checkpoint matches the parent.

## Results

Each actor was sampled without search on the same two blocks of 500 unseen openings per hero. Linked-clears averages the within-run fraction of battles with a productive resource transfer in the first three turns and a battle win.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 36 | 0 | 9.803 | 0.2246 | 22.4% | 0.0% (2/5576) |
| Ironclad | Joint | 0/1000 | 36 | 0 | 10.503 | 0.2429 | 24.2% | 0.1% (6/5848) |
| Ironclad | Replay | 0/1000 | 50 | 0 | 10.608 | 0.2384 | 24.2% | 0.0% (0/5834) |
| Ironclad | Milestones | 0/1000 | 64 | 0 | 11.057 | 0.2365 | 22.5% | 0.0% (2/5848) |
| Ironclad | Milestones + 2× graph | 0/1000 | 46 | 0 | 10.677 | 0.2323 | 22.0% | 0.1% (4/5682) |
| Silent | Victory only | 0/1000 | 1 | 0 | 8.130 | 0.2857 | 43.2% | 0.1% (3/4611) |
| Silent | Joint | 0/1000 | 7 | 0 | 8.696 | 0.2901 | 43.1% | 0.2% (10/4972) |
| Silent | Replay | 0/1000 | 4 | 0 | 8.674 | 0.3010 | 44.8% | 0.0% (2/4774) |
| Silent | Milestones | 0/1000 | 18 | 0 | 9.631 | 0.2948 | 45.8% | 0.0% (1/5063) |
| Silent | Milestones + 2× graph | 0/1000 | 8 | 0 | 8.748 | 0.2781 | 41.5% | 0.0% (2/4685) |

Milestones gained 2.8 percentage points in Act 1 clears for Ironclad and 1.7 for Silent against the victory-only continuation. Paired 95% bootstrap intervals were [1.1, 4.6] and [0.9, 2.6] points. These intervals cover opening variation for one training initialization. Replay produced repeated discard-to-draw sequences with verified combat outcomes on 43 Silent starts, compared with 32 for Milestones. Doubling the graph reduced Silent Act 1 clears by 1.0 point against Milestones. On 32 fixed Silent menus where the parent changed its top choice under the doubled graph, the graph-free readout retained that choice on 8 menus for Strong and 15 for Milestones.

A separate diagnostic sampled one eligible reward menu per run. For Milestones, skipping had the highest single sampled return on 133/512 menus. In 129 of those cases its policy probability was below 1%. The initial gradient of the enumerated PPO objective scales with action probability. Trying every action can still give low-probability actions little influence. One continuation per action cannot establish optimal play.

## Offline replay

The local Apple Silicon archive contains the simulator, scorer, PyTorch checkpoints and exported policies for all five arms. Default inference uses bridge. The examples use held-out starts. The trace argument writes a new local file.

~~~sh
chmod +x scratch32
uv run --no-project python play.py Silent 122303348
uv run --no-project python play.py Ironclad 122901013 --model bridge --trace example.json
uv run --no-project python play.py Silent 122303348 --model strong --no-graph
~~~

## Reproduction

Run from spirejoy with fresh output directories. Local simulator sources, generated content tables, the encoder and graph mapping are required. The first steps reconstruct the parent. The independent random-start run supplies two frozen reference points for the draft audit only.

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
uv run --locked --with torch python g31_fresh.py 2
uv run --locked python g32_build.py
uv run --locked python g32_probe.py
uv run --locked python g32_counter.py build
uv run --locked python g32_counter.py 2
uv run --locked python g32_all.py 2
for arm in win joint replay bridge strong; do
  uv run --locked --with torch python g32_train.py "$arm" 2
done
uv run --locked python g32_eval.py 4 pre win joint replay bridge strong
uv run --locked python g32_eval.py 4 bridge-off strong-off bridge-high strong-base
uv run --locked --with torch python g32_fixed.py
uv run --locked --with torch python g32_origin.py
uv run --locked python g32_support.py 7
uv run --locked --with torch python g32_report.py
uv run --locked python g32_release.py
~~~
