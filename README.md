# SpireJoy · Scratch 29

SpireJoy trains a shared Ironclad and Silent policy for *Slay the Spire 2*. A directed card graph influences drafting. A separate rule model scores what the deck actually does in combat. Both towers descend from one random initialization. No author-trained policy, teacher decisions, human picks or player scores enter training.

**Research checkpoint.** No policy cleared A10 on either hero in 1,000 held-out runs per hero. The staged policy cleared Act 1 in 13 Ironclad and 3 Silent runs. No policy cleared Act 2. The share of enjoyable wins among wins is undefined. The rules have no human calibration. The experiment does not change the in-game advisor.

[Report and card distributions](spirejoy/GRAPH29.md) · [Study plan](spirejoy/GRAPH29_PLAN.md) · [Paired results](spirejoy/results/graph29.json) · [Post-pick usage](spirejoy/results/graph29-usage.json) · [Graph tests](spirejoy/results/graph29-transfer.json)

## Policy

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
             PPO for draft, other build and combat decisions
      Run targets     [event-based joy J] [milestone P or full win W]
      Combat branches [clear] [fight joy] [optional turn conversion]
~~~

The [policy](spirejoy/g26_model.py) represents visible entities and legal actions as tokens. The second layer and action head depend on the active tower. Gradients from both towers update the shared layer. Of 209,820 parameters, 209,810 are trainable. The other ten form a fixed graph projection that adds 1.2 times the strongest missing support signal plus 0.8 times reverse supply to draft logits. The simulator uses 0.111.0 and the graph targets 0.115.0. Unmapped candidates receive zero adjustment.

## Independent reward model

The [rule scorer](spirejoy/joyrm/scratch27.py) evaluates the first eight turns of each logged battle, including the last loss. Each component is capped at one. A fight without attributed damage receives zero. The run score is the mean over fights. Following the graph, picking a particular card, skipping, reducing deck size and preserving HP confer no reward.

~~~text
B = peak attributed damage in a turn / 60
C = peak productive transfer edges over adjacent turns / 3
F = productive extra draws deduplicated by instance per turn / 4
E = productive instances reused with an incoming resource link / 4
J_b = .35 B + .30 C + .20 F + .15 E
J   = mean(J_b)
~~~

## Training

All arms begin with the same self-trained checkpoint. The shared lineage starts at seed 261206 with 512 joy-only runs, 1,536 runs mixing joy and progress targets and 2,048 runs with combat practice during the first 48 of 64 batches. The warmup counts productive repeats without requiring an incoming link. All four continuation arms use the same battle scorer for evaluation.

Each arm gets 80 batches of 32 natural runs with two sampling streams for each of eight new openings per hero. The [trainer](spirejoy/g29_train.py) compares two returns for each opening. At sampled draft states it continues every legal action, including skip, to the end of the run. At sampled combat states it continues every action through the current fight. The sampled action must reproduce the original combat suffix. Branch advantages use the old policy expectation as a baseline. Training and inference apply the same graph adjustment.

~~~text
W = full victory            D = min(1, fights cleared / 8)
A = first two acts cleared / 2
P = D for batches 1–32, (D+A)/2 for 33–64, W for 65–80
Q = .45 fight clear + .20 J_b
T = min(1, (effective damage + absorbed damage) remaining this turn / 40)

Policy               Run return    Combat comparison
Victory only         W             None
Mixed                (J+W)/2       Q
Staged               (J+P)/2       Q
Staged + immediate   (J+P)/2       Q + .35 T
~~~

Clipped PPO uses a ratio interval of [0.8, 1.2] and a batch KL stop of 0.012. The loss weights are 30% draft, 15% other build, 20% combat and 35% combat comparisons. Victory only assigns 55% to ordinary combat and receives no combat comparison. It made zero updates because no trajectory or draft alternative won. The immediate term also changes the scale of combat advantages.

## Matched evaluation

Each policy uses the same two held-out blocks of 500 openings per hero with sampling stream 41. Evaluation uses no search. The 64-batch checkpoint precedes the switch to full victory in staged training.

| Hero | Policy | Runs | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | Joy | Pick-skips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 1000 | 0 | 5 | 0 | 7.297 | 0.1752 | 0.1% (6/4285) |
| Ironclad | Mixed | 1000 | 0 | 8 | 0 | 8.392 | 0.2094 | 0.1% (3/4761) |
| Ironclad | Staged at 64 | 1000 | 0 | 18 | 0 | 8.543 | 0.2021 | 0.4% (22/4990) |
| Ironclad | Staged at 80 | 1000 | 0 | 13 | 0 | 8.528 | 0.2084 | 0.5% (24/4973) |
| Ironclad | Staged + immediate | 1000 | 0 | 17 | 0 | 8.903 | 0.2104 | 0.3% (15/4907) |
| Silent | Victory only | 1000 | 0 | 0 | 0 | 6.384 | 0.1980 | 2.5% (93/3739) |
| Silent | Mixed | 1000 | 0 | 2 | 0 | 7.279 | 0.2389 | 0.2% (7/4190) |
| Silent | Staged at 64 | 1000 | 0 | 1 | 0 | 7.261 | 0.2190 | 1.7% (73/4338) |
| Silent | Staged at 80 | 1000 | 0 | 3 | 0 | 7.251 | 0.2365 | 1.6% (67/4302) |
| Silent | Staged + immediate | 1000 | 0 | 0 | 0 | 7.283 | 0.2282 | 0.6% (23/4067) |

For each hero, the paired 95% intervals for the differences in floor and joy between staged and mixed training include zero. Removing the immediate term raised the Silent share of battles with a productive resource link in the first three turns and a subsequent clear by 4.16 percentage points (paired 95% interval +2.36 to +5.98). Ironclad lost 0.375 floors on average (−0.701 to −0.043). Intervals reflect variation across openings under one training initialization.

The graph changed the staged policy's top choice on 17 of 567 Ironclad menus and 28 of 486 Silent menus. On [matched conflict rollouts](spirejoy/results/graph29-conflict-delayed.json), the graph's first choice did not reliably improve floor or joy. Delayed effects can escape attribution, and the [observation window](spirejoy/results/graph29-horizon.json) excludes late combat. Acquisition, play and attributed payoff are reported separately.

## Local replay

The Apple Silicon archive includes six labels, weights, an offline simulator and a scorer. The pre and win actors are identical. Run chmod +x scratch29 after extraction if needed.

~~~sh
uv run --no-project python play.py Silent 119303359 --model delayed
uv run --no-project python play.py Silent 119303359 --model delayed --no-graph
uv run --no-project python play.py Ironclad 119303150 --model immediate
~~~

## Reproduction

Run in the spirejoy directory using fresh output paths. Local simulator sources, the generated game content table, encoder and graph mapping are required. The repository stores code and aggregate results. The first commands reconstruct the common training checkpoint. Identity checks protect the comparison against an unintended change of parent. If the victory-only arm updates, evaluate pre separately before summarizing.

~~~sh
uv run --locked python g26_build.py
uv run --locked --with torch python g26_train.py two --arm two
uv run --locked python g27_build.py
uv run --locked --with torch python g27_graph.py strong
uv run --locked python g28_build.py
uv run --locked --with torch python g28_train.py practice
for arm in win delayed immediate flat; do
  uv run --locked --with torch python g29_train.py "$arm"
done
uv run --locked python g29_eval.py 4 win win-off flat flat-off immediate immediate-off delayed delayed-off mid mid-off
uv run --locked --with torch python g29_summary.py
uv run --locked --with torch python g29_transfer.py
uv run --locked python g29_horizon.py
uv run --locked python g29_conflict.py build
uv run --locked python g29_conflict.py win
uv run --locked python g29_conflict.py delayed
uv run --locked python g29_usage.py build
uv run --locked python g29_usage.py
uv run --locked python g29_release.py
~~~
