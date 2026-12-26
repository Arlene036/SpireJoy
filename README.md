# SpireJoy · Scratch 38

Two Transformers share their first block to train deck building and combat for Ironclad and Silent. All trainable parameters start at random initialization. An independent rule model scores observed combat outcomes. A fixed directed graph adjusts draft scores.

**Research checkpoint.** The strict two-stage policy cleared Act 1 in 3 of 4,000 held-out games. Combat practice with temporary milestones reached 31 clears. Combining it with draft exploration and ranking reached 27 and had the highest mean rule score. No policy cleared Act 2 on either test panel. The share of wins judged enjoyable is undefined. The in-game advisor is unchanged.

[Results and card distributions](spirejoy/GRAPH38.md) · [Training protocol](spirejoy/GRAPH38_PLAN.md) · [Paired results](spirejoy/results/graph38.json) · [Graph intervention](spirejoy/results/graph38-graph.json)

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
    Optional   draft temperature + ranking   |   combat practice + milestones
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

1. [Initialize both towers](spirejoy/g35_fresh.py) with random seed 261206. Zero the full-game victory bit in natural runs and all alternative continuations for 2,048 games. The terminal reward is $0.5J$.
2. [Fine-tune](spirejoy/g38_train.py) on $0.5(J+W)$ for 8,192 games, with $W=1$ for a full clear and zero otherwise. Each pair shares an opening and uses two action streams. The advantage of a sampled trajectory is its return minus its partner's return. At a sampled draft, evaluate each legal option and center its mean return under the old policy. The last 2,560 games use three continuations per option. A capped alternative removes that entire comparison.
3. Run six matched treatments for the final 2,560 games. Reset Adam at the common parent. **joint** follows the strict recipe. **win** uses only full victory for this segment. **warm** divides draft logits including the graph adjustment by three through batch 80, then decays the temperature linearly to one by batch 144. **rank** adds a [paired draft loss](spirejoy/g38_pairs.py) to warm. **course** adds local fight objectives and temporary milestones to joint. **blend** combines course with the temperature schedule and ranking.
4. [Check the full victory control](spirejoy/g38_control.py) on the same random initialization and training openings. This is **root**. **joy** is the pretraining output and **pre** is the common parent used for the final segment.

$$
L=0.30L_{draft}+0.15L_{other}+0.55L_{combat}
+b(0.35L_{fight}+0.30L_{replay})+0.02rL_{pair}.
$$

The first five terms are PPO losses with ratios clipped to [0.8, 1.2]. The combat flag $b$ enables tactical alternatives and four attempts per hard fight. Only the first attempt affects the natural run. These treatments add a [temporary training bonus](spirejoy/g37_credit.py) for fights won and acts cleared. It disappears by batch 144. The ranking flag $r$ enables a weighted softplus of half the losing logit minus half the winning logit, using scores before temperature scaling. The winner must beat its alternative on at least two of three streams and lose on none. The pair weight is the mean unassisted return gap divided by 0.04 and capped at one. Human decisions, author checkpoints and gameplay demonstrations are excluded.

## Results

Each actor gets 1,000 held-out A10 openings per hero. The six final actors also get 1,000 disjoint confirmation openings per hero. Each game uses one attempt, sample temperature one and no search. J includes failures. Linked clears are the mean fraction of battles per run with a productive early resource link and a battle win. All comparisons share one initialization. Resampling openings measures test uncertainty only.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J-full | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | root | 0/1000 | 0 | 0 | 1.984 | 0.0839 | 0.2% | 23.4% (209/894) |
| Ironclad | joy | 0/1000 | 0 | 0 | 5.500 | 0.1266 | 4.5% | 5.3% (173/3245) |
| Ironclad | pre | 0/1000 | 1 | 0 | 7.292 | 0.1946 | 18.3% | 0.4% (15/3936) |
| Ironclad | win | 0/1000 | 1 | 0 | 7.292 | 0.1946 | 18.3% | 0.4% (15/3936) |
| Ironclad | joint | 0/1000 | 2 | 0 | 7.724 | 0.1797 | 14.9% | 0.0% (1/4128) |
| Ironclad | warm | 0/1000 | 0 | 0 | 6.711 | 0.1964 | 17.1% | 0.2% (7/3582) |
| Ironclad | rank | 0/1000 | 5 | 0 | 8.186 | 0.1986 | 18.0% | 14.6% (620/4254) |
| Ironclad | course | 0/1000 | 15 | 0 | 9.278 | 0.2033 | 18.3% | 0.1% (4/4970) |
| Ironclad | blend | 0/1000 | 12 | 0 | 8.470 | 0.2258 | 23.5% | 6.6% (320/4839) |
| Silent | root | 0/1000 | 0 | 0 | 1.603 | 0.0823 | 1.1% | 23.8% (154/646) |
| Silent | joy | 0/1000 | 0 | 0 | 5.331 | 0.1426 | 11.2% | 7.4% (227/3086) |
| Silent | pre | 0/1000 | 1 | 0 | 6.671 | 0.2500 | 33.0% | 0.2% (7/3690) |
| Silent | win | 0/1000 | 1 | 0 | 6.671 | 0.2500 | 33.0% | 0.2% (7/3690) |
| Silent | joint | 0/1000 | 1 | 0 | 7.292 | 0.2238 | 30.2% | 0.0% (1/3953) |
| Silent | warm | 0/1000 | 2 | 0 | 6.096 | 0.2566 | 30.0% | 0.2% (6/3258) |
| Silent | rank | 0/1000 | 2 | 0 | 7.551 | 0.2433 | 34.1% | 8.8% (348/3971) |
| Silent | course | 0/1000 | 5 | 0 | 7.882 | 0.2411 | 34.5% | 0.0% (1/4330) |
| Silent | blend | 0/1000 | 1 | 0 | 7.498 | 0.2745 | 41.1% | 3.9% (170/4373) |

The primary selection rule chose course. The strict recipe saw no full victory in 8,192 fine-tuning games or 36,466 priced continuations, so the victory component supplied no learning signal. On identical elite encounters the course combat policy improved clear rates over joint by 9.1 percentage points for Ironclad and 6.6 for Silent. Boss differences remained uncertain. Increasing graph strength during training did not yield a clear held-out benefit with the graph disabled at inference. See the [fixed menus](spirejoy/results/graph38-fixed160.json) and [combat transfers](spirejoy/results/graph38-challenge.json).

The warm Ironclad actor reached the 100-turn limit twice per panel. The [timeout audit](spirejoy/results/graph38-timeouts.json) retains the observed prefixes and reports no confirmed win on these starts. One fight accumulated additional draw and reuse credit after the last hit. No other evaluation actor timed out. The displayed J is a proxy, with no human ratings.

## Offline replay

The local Apple Silicon evaluation kit includes the simulator, rules, nine actor exports and PyTorch checkpoints. Run inside its extracted directory.

~~~sh
chmod +x scratch38
uv run --no-project python play.py Ironclad 128303000 --model joint
uv run --no-project python play.py Silent 128303000 --model rank --no-graph
uv run --no-project python play.py Silent 128901000 --model blend --trace example.json
~~~

## Reproduction

Run under spirejoy with fresh experiment directories and the established local encoder, simulator tree under runs/g14/fast/build including examples/guide15.rs, content tables and mapped graph. This checkout excludes large local dependencies, game files and weights. Keep the tracked reference manifests for provenance checks. Only the joy-only step 64 checkpoint from the fresh driver is used to start phase two. The final continuation and graph drivers accept --resume for interrupted runs.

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
uv run --locked python g38_build.py
mkdir -p runs/g35 runs/g36 runs/g37 runs/g38
for arm in fresh victory; do
  uv run --locked --with torch python g35_fresh.py "$arm" 2
done
uv run --locked --with torch python g36_train.py joint 3
uv run --locked --with torch python g37_train.py joint 3
for arm in win joint warm rank course blend; do
  uv run --locked --with torch python g38_train.py "$arm" 2
done
uv run --locked --with torch python g38_control.py 2
for scale in 0 4; do
  uv run --locked --with torch python g38_intervention.py "$scale" 1
done
uv run --locked python g38_menus.py 2
for step in 80 160; do
  uv run --locked --with torch python g38_fixed.py "$step"
done
uv run --locked --with torch python g38_graph.py
uv run --locked python g38_eval.py 2 pre root joy win joint rank course blend
uv run --locked python g38_censor.py 3 warm
uv run --locked python g38_exchange.py 3
for arm in pre win joint warm rank course blend; do
  uv run --locked python g38_challenge.py "$arm" 2
done
uv run --locked python g38_challenge.py report
uv run --locked --with torch python g38_report.py
uv run --locked python g38_receipts.py 2
uv run --locked python g38_reliability.py
uv run --locked python g38_timeouts.py
uv run --locked python g38_release.py
~~~
