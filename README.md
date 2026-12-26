# SpireJoy · Scratch 37

A shared Transformer trains deck building and combat together for Ironclad and Silent at A10. Both towers start from random weights. A fixed directed graph adjusts draft logits. A separate deterministic reward model measures what happens in fights. Training uses simulator outcomes. It never reads an author-trained checkpoint, teacher policy, human decisions or player ratings.

**Research checkpoint.** The strict two-stage policy cleared Act 1 in 5 of 4,000 held-out games. Temporary milestone rewards and combat practice raised that count to 20, concentrated in Ironclad. No actor cleared Act 2 or achieved a full victory. The strict second stage saw zero wins across 5,632 natural trajectories and 21,421 priced continuations. Its victory term contributed no gradient. The share of enjoyable wins among victories is undefined. The in-game advisor is unchanged.

[Evaluation and card distributions](spirejoy/GRAPH37.md) · [Protocol](spirejoy/GRAPH37_PLAN.md) · [Primary and confirmation sets](spirejoy/results/graph37.json) · [Matched combat tests](spirejoy/results/graph37-challenge.json) · [Draft interventions](spirejoy/results/graph37-fixed160.json)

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
    Stage 1   0.5 J     →   Stage 2   0.5 (J + W)   paired PPO
    Practice  + battle PPO + replay PPO   |   Course  + fading milestones
                 gradients → both towers and shared block
~~~

The [policy](spirejoy/g26_model.py) embeds public state and legal action tokens. The build and combat towers have distinct second Transformer blocks and action heads. Each decision uses the shared block and one tower. Of 209,820 parameters, 209,810 are trainable. The [graph](spirejoy/knowledge/README.md) has ten fixed coefficients. The default adds 1.2 times the strongest missing support signal and 0.8 times the reverse supply signal to each draft logit. PPO recomputes the same adjustment. Unmapped cards get zero adjustment. The graph targets 0.115.0 and the simulator uses 0.111.0.

## Independent rule model

The [scorer](spirejoy/joyrm/settled30.py) averages over all recorded battles, including losses. The full window covers all recorded turns. The model caps each component at one and requires attributed positive damage. It tracks delayed damage at settlement and verifies links from generated or newly marked instances to realized outcomes. Missing evidence can hide real effects.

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

1. [Initialize both towers](spirejoy/g35_fresh.py) using seed 261206. Pretrain on 2,048 natural runs. Zero the victory bit for sampled and forked trajectories, giving a terminal reward of $0.5J$. The export is called joy.
2. [Fine-tune](spirejoy/g36_train.py) on 3,072 natural runs with $0.5(J+W)$, where $W$ is full victory. This produces the common parent called pre.
3. [Continue fine-tuning](spirejoy/g37_train.py) on 2,560 runs per arm. Reset Adam for each arm. Pair two trajectories on each of four openings per hero per batch. Pick the last export. Compare the following schedules at temperature one.

| Export | Terminal reward | Local combat objectives |
| --- | --- | --- |
| win | $W$ | None |
| joint | $0.5(J+W)$ | None |
| drill | $0.5(J+W)$ | Action sweeps and repeated fights |
| course | $0.5(J+W)+\alpha M$ | Same as drill |

The [temporary bonus](spirejoy/g37_credit.py) is $M=0.5\min(1,\text{combat wins}/10)+0.25\min(2,\text{completed acts})$. Its coefficient stays at one for 96 batches, falls linearly to zero at batch 144 and stays there for 16 more batches. Only joint has the strict two-stage objective throughout the full trajectory from random initialization.

Each [PPO update](spirejoy/g27_train.py) uses signed within-opening differences. At one sampled eligible draft per opening, try every legal option including skip. Price each option by the mean of three continuations and center under the old distribution. The factual branch must match the natural path. A censored alternative excludes the entire price vector. The loss weights are 0.30 for drafts, 0.15 for other build decisions and 0.55 for combat. Practice adds 0.35 for tactical action sweeps with fight wins and 0.30 for four attempts at an elite or boss encounter with leave-one-out win advantages. Only the original attempt affects the natural run.

## Results

Each primary row uses the same 1,000 starts per hero and one rollout per start. Another 1,000 starts per hero confirm the four final arms. Victory from random is an extra reference that trained for 4,096 runs with no weight changes. The victory continuation has the same parent and budget as the other three continuations. Linked clears measure the fraction of fights won with an observed productive transfer in the first three turns, averaged over runs. J includes losses.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J-full | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory from random | 0/1000 | 0 | 0 | 1.939 | 0.0850 | 0.4% | 21.8% (191/878) |
| Ironclad | Joy pretraining | 0/1000 | 0 | 0 | 5.451 | 0.1250 | 3.4% | 5.7% (183/3221) |
| Ironclad | Phase two parent | 0/1000 | 0 | 0 | 7.052 | 0.1598 | 10.1% | 0.2% (9/3921) |
| Ironclad | Victory continuation | 0/1000 | 0 | 0 | 7.052 | 0.1598 | 10.1% | 0.2% (9/3921) |
| Ironclad | Joint | 0/1000 | 2 | 0 | 6.994 | 0.1933 | 18.3% | 0.2% (9/3868) |
| Ironclad | Practice | 0/1000 | 6 | 0 | 8.069 | 0.1965 | 18.4% | 0.0% (2/4499) |
| Ironclad | Curriculum | 0/1000 | 11 | 0 | 8.285 | 0.1982 | 17.1% | 0.1% (5/4728) |
| Silent | Victory from random | 0/1000 | 0 | 0 | 1.631 | 0.0801 | 0.7% | 27.9% (190/680) |
| Silent | Joy pretraining | 0/1000 | 0 | 0 | 5.108 | 0.1383 | 9.7% | 7.0% (216/3074) |
| Silent | Phase two parent | 0/1000 | 0 | 0 | 6.653 | 0.1914 | 24.2% | 0.4% (15/3753) |
| Silent | Victory continuation | 0/1000 | 0 | 0 | 6.653 | 0.1914 | 24.2% | 0.4% (15/3753) |
| Silent | Joint | 0/1000 | 2 | 0 | 6.716 | 0.2390 | 32.3% | 0.2% (8/3673) |
| Silent | Practice | 0/1000 | 0 | 0 | 7.414 | 0.2381 | 34.6% | 0.0% (1/4135) |
| Silent | Curriculum | 0/1000 | 2 | 0 | 7.250 | 0.2154 | 30.2% | 0.1% (6/4157) |

The [same-state study](spirejoy/g37_challenge.py) holds the encounter, deck and opening fixed. Only the combat policy changes. Six continuations share one starting state. Confidence intervals resample starts. The [exchange test](spirejoy/g37_exchange.py) replaces one tower at a time and checks graph strength. All runs use a single training initialization.

## Offline replay

The local Apple Silicon archive includes six policy exports, PyTorch state dictionaries, a CPU simulator, the independent scorer and aggregate results. The CLI defaults to joint. The separate comparison winner is course. Selection on the primary set uses full wins, Act 2 clears, Act 1 clears and mean J, in that order. Use joint to inspect strict two-stage training. The complete_j field covers all turns. The extended field covers the first eight. Terminal rewards exclude local combat losses.

~~~sh
chmod +x scratch37
uv run --no-project python play.py Silent 127303000 --model joy
uv run --no-project python play.py Silent 127303000 --model joint
uv run --no-project python play.py Silent 127303000 --model joint --no-graph
uv run --no-project python play.py Ironclad 127901000 --model drill --trace example.json
~~~

## Reproduction

Run in spirejoy with fresh experiment directories, the pinned encoder and simulator build tree under runs/g14/fast/build including examples/guide15.rs, local content tables and graph mapping. Keep the tracked reference manifests for provenance checks. Only the step 64 checkpoint of the fresh driver feeds the phase-two parent. For interrupted continuations, append --resume to the g37_train.py command to restore network, optimizer and batch index.

~~~sh
uv run --locked python g26_build.py
uv run --locked python g27_build.py
uv run --locked python g28_build.py
uv run --locked python g30_build.py
uv run --locked python g32_build.py
uv run --locked python g32_counter.py build
uv run --locked python g33_probe.py build
uv run --locked python g34_build.py
uv run --locked python g35_probe.py build
mkdir -p runs/g35 runs/g36 runs/g37
for arm in fresh victory; do
  uv run --locked --with torch python g35_fresh.py "$arm" 2
done
uv run --locked --with torch python g36_train.py joint 3
for arm in win joint drill course; do
  uv run --locked --with torch python g37_train.py "$arm" 3
done
uv run --locked python g37_menus.py 3
uv run --locked --with torch python g37_fixed.py 80
uv run --locked --with torch python g37_fixed.py 160
uv run --locked python g37_eval.py 4 pre win joint drill course
uv run --locked python g37_root.py 3
uv run --locked python g37_stage.py 3
uv run --locked --with torch python g37_probe.py
uv run --locked python g37_exchange.py 3
for arm in pre win joint drill course; do
  uv run --locked python g37_challenge.py "$arm" 3
done
uv run --locked python g37_challenge.py report
uv run --locked --with torch python g37_report.py 4
uv run --locked python g37_release.py
~~~
