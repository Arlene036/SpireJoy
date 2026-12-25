# SpireJoy · Scratch 30

A small Transformer learns to build decks and fight as Ironclad and Silent in *Slay the Spire 2*. A directed graph adds a soft preference to card rewards. A separate rule model scores observed combat outcomes. The policy learns from simulator self-play starting at random initialization. It uses no author-trained weights, teacher actions, human picks or player ratings.

**Research checkpoint.** The delayed-credit policy cleared Act 1 on 37 of 1,000 Ironclad openings and 6 of 1,000 Silent openings in the confirmation set. Neither hero cleared Act 2 or A10. The enjoyable-win share among victories is undefined. Enjoyment scores have no human calibration. This experiment leaves the in-game advisor unchanged.

[Full report and pick distributions](spirejoy/GRAPH30.md) · [Experiment design](spirejoy/GRAPH30_PLAN.md) · [Primary results](spirejoy/results/graph30.json) · [Confirmation](spirejoy/results/graph30-pair.json) · [Graph ablation](spirejoy/results/graph30-transfer.json)

## Policy architecture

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
     Clipped PPO for draft, other decisions and ordinary combat
     Combat comparisons on sampled states only
            all legal actions → frozen continuations → Q per action
            PPO with policy baseline  OR  Q-weighted pair ranking
     Separate rule model on battle logs → run score J, fight score J_b
~~~

The [policy](spirejoy/g26_model.py) has 209,820 parameters. The two heroes share the first Transformer layer and the same pair of specialized towers. A decision passes through the shared layer and one specialized layer. Each head reads the action token, state token and action kind. Gradients from both towers update the shared layer. The ten coefficients for the graph are fixed in this experiment, leaving 209,810 trainable parameters.

A draft candidate gets 1.2 times its strongest missing support signal and 0.8 times its reverse supply signal, added to its logit before sampling and during PPO replay. The graph targets 0.115.0. The simulator uses 0.111.0. An unmapped option receives zero adjustment. On identical held-out menus, the graph changed the delayed policy's top choice on 21/652 Ironclad and 12/544 Silent menus. The result measures inference sensitivity. It cannot establish that training internalized the graph.

## Independent rule model

The [scorer](spirejoy/joyrm/settled30.py) evaluates the first eight turns of each logged battle, including the final loss. The policy receives the mean battle score at run end. Each term is capped at one. Battles with no attributed positive damage score zero.

~~~text
B = peak attributed damage in one turn / 60
C = peak productive resource transfers across adjacent turns / 3
F = productive extra draws, deduplicated by instance per turn / 4
E = productive instances reused with an incoming resource link / 4
J_b = .35 B + .30 C + .20 F + .15 E
J   = mean(J_b)
~~~

The delayed scorer extends B and C. It checks target, status instance, observed grants and actual damage at settlement. It recognizes productive generated cards and observed chains from a new mark through discard and automatic play to a hit or absorbed damage. Other delayed effects can still escape attribution. The scorer gives no bonus for choosing a particular card, following the graph, skipping, keeping a small deck or preserving HP.

## Training

The common policy starts at random seed 261206 and receives 512 enjoyment-only runs. Its subsequent 6,144 self-play runs include milestone training and combat practice. Each [continuation](spirejoy/g30_train.py) begins from the same checkpoint and uses 64 batches of 32 natural runs, with two sampling streams for each of eight new openings per hero. A subsample of drafts covers every legal action through the rest of the run, including skip. Sampled combat decisions cover every legal action through the rest of the battle. The factual action must reproduce its complete event suffix.

~~~text
W = full victory                              V = battle cleared
D = min(1, fights cleared / 8)                A = first two acts cleared / 2
P = (D + A) / 2 for batches 1–48, W for batches 49–64
R = (J + P) / 2                              Q = .45 V + .20 J_b
L = .30 draft PPO + .15 other build PPO + .20 combat PPO + .35 comparison
~~~

Natural episodes use paired returns. Branch advantages subtract the old policy's expected score. The default comparison is clipped PPO with a ratio range of [0.8, 1.2]. The batch KL stop is 0.012. The [ranking test](spirejoy/GRAPH30_PAIR_PLAN.md) replaces only the combat comparison with a pairwise logistic loss weighted by positive Q differences. Ties provide no update. Victory uses W alone and assigns 55% to ordinary combat. It made no updates because every natural and draft continuation returned zero victories.

Uniform compares one action menu per eligible fight in the last two fights. Hard compares up to five in each elite or boss encounter. Both use the common battle score. Delayed uses the Hard schedule and adds delayed settlement. Ranking uses the Delayed schedule and scores. Extra simulation time varies across arms.

## Matched A10 evaluation

Each cell uses 1,000 held-out starts per hero in two equal blocks with sampling stream 41. Act columns are counts. Common J uses the same [reference scorer](spirejoy/joyrm/scratch27.py) throughout. Linked clears measure the mean within-run fraction of fights with a productive transfer in the first three turns and a subsequent clear.

### Primary evaluation

| Hero | Policy | A10-wins | Act-1 | Act-2 | Mean-floor | Common-J | Linked-clears | Draft-skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory | 0/1000 | 23 | 0 | 8.673 | 0.2177 | 21.7% | 0.7% (35/5163) |
| Ironclad | Uniform | 0/1000 | 20 | 0 | 8.854 | 0.2324 | 24.6% | 0.1% (6/5386) |
| Ironclad | Hard | 0/1000 | 15 | 0 | 8.717 | 0.2285 | 24.2% | 0.1% (4/5116) |
| Ironclad | Delayed | 0/1000 | 33 | 0 | 9.828 | 0.2269 | 21.9% | 0.1% (5/5645) |
| Silent | Victory | 0/1000 | 0 | 0 | 7.025 | 0.2424 | 35.8% | 2.1% (88/4247) |
| Silent | Uniform | 0/1000 | 3 | 0 | 7.588 | 0.2697 | 41.6% | 1.3% (61/4707) |
| Silent | Hard | 0/1000 | 5 | 0 | 7.171 | 0.2697 | 40.8% | 0.2% (8/4337) |
| Silent | Delayed | 0/1000 | 3 | 0 | 7.867 | 0.2677 | 40.9% | 0.1% (4/4525) |

### Independent confirmation

| Hero | Policy | A10-wins | Act-1 | Act-2 | Mean-floor | Common-J | Linked-clears | Draft-skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory | 0/1000 | 12 | 0 | 8.460 | 0.2146 | 21.9% | 0.5% (24/4939) |
| Ironclad | Delayed | 0/1000 | 37 | 0 | 9.729 | 0.2227 | 21.0% | 0.1% (3/5542) |
| Ironclad | Ranking | 0/1000 | 2 | 0 | 6.398 | 0.1663 | 13.2% | 0.1% (5/3986) |
| Silent | Victory | 0/1000 | 1 | 0 | 7.236 | 0.2419 | 35.7% | 2.0% (85/4326) |
| Silent | Delayed | 0/1000 | 6 | 0 | 8.003 | 0.2690 | 41.1% | 0.1% (5/4550) |
| Silent | Ranking | 0/1000 | 0 | 0 | 6.090 | 0.1905 | 26.0% | 0.5% (18/3801) |

Delayed gained 1.269 floors on Ironclad and 0.767 on Silent against the common starting policy. Paired 95% bootstrap intervals were [0.959, 1.582] and [0.511, 1.015]. These intervals capture variation in openings under one training initialization. They exclude training-seed uncertainty.

Ranking reduced the number of top probabilities at or above 99.5% from 582 to zero on [2,284 matched combat decisions](spirejoy/results/graph30-fixed.json). The top action fell short of the best observed branch on 750 menus, compared with 746 for Delayed. [Greedy decoding](spirejoy/results/graph30-greedy.json) narrowed the performance gap on both heroes. Delayed remains the research checkpoint. One continuation per action gives noisy comparisons, and the fixed-state test covers only observations reached by Delayed.

## Offline replay

The local Apple Silicon package includes the simulator, independent scorer, six actor labels and model weights. The pre and win actors are identical. After extraction grant execute permission to scratch30 if needed.

~~~sh
uv run --no-project python play.py Silent 120901296 --model settled --trace battle.json
uv run --no-project python play.py Silent 120901296 --model settled --no-graph
uv run --no-project python play.py Ironclad 120503000 --model rank --greedy
~~~

## Reproduction

Run from the spirejoy directory with fresh output paths. Local simulator sources, generated game content, encoder and graph mapping are required. The repository includes code and aggregate results. Model identity checks reject a changed initial policy. Reconstruct the common self-play checkpoint before running the matched study.

~~~sh
uv run --locked python g26_build.py
uv run --locked --with torch python g26_train.py two --arm two
uv run --locked python g27_build.py
uv run --locked --with torch python g27_graph.py strong
uv run --locked python g28_build.py
uv run --locked --with torch python g28_train.py practice
uv run --locked --with torch python g29_train.py delayed
uv run --locked python g30_build.py
uv run --locked python g30_probe.py
for arm in win uniform hard settled; do
  uv run --locked --with torch python g30_train.py "$arm"
  uv run --locked python g30_eval.py 4 "$arm" "$arm-off"
done
uv run --locked --with torch python g30_summary.py
uv run --locked --with torch python g30_transfer.py
uv run --locked python g30_follow.py build
uv run --locked python g30_follow.py
uv run --locked python g30_signal.py
uv run --locked --with torch python g30_pair.py
uv run --locked --with torch python g30_pair_eval.py win settled rank report
uv run --locked python g30_greedy.py
uv run --locked --with torch python g30_fixed.py
uv run --locked python g30_release.py
~~~
