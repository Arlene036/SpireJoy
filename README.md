# SpireJoy · Scratch 36

A shared Transformer learns deck construction and combat for Ironclad and Silent from random initialization. Only simulator outcomes provide training targets. A fixed directed graph adjusts card reward logits. A separate rule model scores realized play at the end of a run. No author-trained weights, policy distillation, human decisions or ratings enter the loss.

**Research checkpoint.** Strict two-stage training improves mean floor and the rule score for both heroes. The full-win component stays zero. Adding local fight outcomes and averaging three draft continuations gives nine Act 1 clears in 2,000 primary games and three in 2,000 new games. No model clears A10 in either test set. The live advisor is unchanged.

[Results and distributions](spirejoy/GRAPH36.md) · [Protocol](spirejoy/GRAPH36_PLAN.md) · [Paired comparisons](spirejoy/results/graph36.json) · [Graph effects](spirejoy/results/graph36-fixed96.json) · [Tower exchange](spirejoy/results/graph36-exchange.json) · [Skip selectivity](spirejoy/results/graph36-skip.json)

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
    Ablations   + local battle PPO   + draft distribution loss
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

1. [Pretrain](spirejoy/g35_fresh.py) both towers for 64 batches of 32 natural trajectories. The actor starts at random initialization. Suppress the victory bit on both natural and alternative paths. Use 0.5 J.
2. [Fine-tune](spirejoy/g36_train.py) from that exact export for 96 batches of 32 trajectories per arm. Reset Adam. Joint uses 0.5 (J + W), where W means a complete win. The matched control uses W alone. Each batch samples eight openings per hero with two trajectories per opening.
3. Use paired PPO with weights 0.30 for card rewards, 0.15 for other build decisions and 0.55 for combat. Pair returns within an opening. At one sampled eligible card reward per opening, sweep all legal actions and center their values under the behavior distribution. Collect three continuations per action. The first stream must reproduce the original path on the factual action. Use the second stream in Joint and Battle.
4. Battle adds 0.35 times the PPO loss on combat menus using the local fight outcome. Repeat also averages all three draft trials. List additionally fits the draft distribution to softmax of the mean action returns divided by 0.025, with cross entropy weight 0.006. This term uses only menus with distinct prices. The deployment temperature stays at one.

[Recovery](spirejoy/g36_recover.py) preserves the direct trajectory and withholds the whole comparison when an alternative hits the turn limit. This happened once, in Repeat. Replaying the interrupted job reproduced the first 93 batches and the next actor exactly. No incomplete branch was scored. No floor or act reward enters training.

## Held-out A10 results

Each policy gets 1,000 openings per hero with a second independent set for the five fine-tuning arms. The all-victory control from random initialization trained for 4,096 trajectories. It stayed at the random root. Victory from pretraining stayed at the pretraining export. No full victory was observed in training. The victory term therefore contributed no signal. High wins per start were zero and the share among wins has no denominator. Linked clears measure the mean within-run fraction of fights with an effective resource transfer in the first three turns and a combat win.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J-full | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory from random | 0/1000 | 0 | 0 | 1.996 | 0.0840 | 0.4% | 25.3% (232/916) |
| Ironclad | Joy pretraining | 0/1000 | 0 | 0 | 5.539 | 0.1261 | 4.3% | 6.2% (200/3233) |
| Ironclad | Victory from pretraining | 0/1000 | 0 | 0 | 5.539 | 0.1261 | 4.3% | 6.2% (200/3233) |
| Ironclad | Joint | 0/1000 | 0 | 0 | 6.994 | 0.1632 | 11.9% | 0.2% (8/3859) |
| Ironclad | Battle | 0/1000 | 2 | 0 | 6.994 | 0.1679 | 11.7% | 0.2% (8/4032) |
| Ironclad | Repeat | 0/1000 | 9 | 0 | 7.230 | 0.1682 | 11.2% | 0.2% (7/4084) |
| Ironclad | List | 0/1000 | 1 | 0 | 6.382 | 0.1408 | 6.4% | 19.2% (716/3728) |
| Silent | Victory from random | 0/1000 | 0 | 0 | 1.616 | 0.0794 | 0.5% | 22.6% (152/672) |
| Silent | Joy pretraining | 0/1000 | 0 | 0 | 5.336 | 0.1392 | 10.6% | 6.1% (191/3134) |
| Silent | Victory from pretraining | 0/1000 | 0 | 0 | 5.336 | 0.1392 | 10.6% | 6.1% (191/3134) |
| Silent | Joint | 0/1000 | 1 | 0 | 6.756 | 0.1897 | 24.6% | 0.4% (13/3705) |
| Silent | Battle | 0/1000 | 2 | 0 | 6.618 | 0.1905 | 24.0% | 0.4% (14/3826) |
| Silent | Repeat | 0/1000 | 0 | 0 | 6.744 | 0.1844 | 21.3% | 0.1% (5/3781) |
| Silent | List | 0/1000 | 0 | 0 | 6.042 | 0.1534 | 13.8% | 19.2% (683/3555) |

The [second set](spirejoy/results/graph36.json) and [same-state forks](spirejoy/results/graph36-probe.json) use separate openings. Only one training seed was used. The [new release](spirejoy/g36_release.py) selects repeat for offline inspection by total full wins, then Act 1 clears, then mean J on the first set. Joint is the strict two-stage model. No model meets the deployment goal.

## Offline replay

The local Apple Silicon kit contains six actor exports, trainable checkpoints, an offline simulator, the rule scorer and aggregate results. After extraction, use the CLI below. The JSON field complete_j holds the full score. The extended field is the eight-turn diagnostic. The terminal_reward field excludes auxiliary losses.

~~~sh
chmod +x scratch36
uv run --no-project python play.py Silent 126303000 --model pre
uv run --no-project python play.py Silent 126303000 --model joint
uv run --no-project python play.py Silent 126303000 --model joint --no-graph
uv run --no-project python play.py Ironclad 126901000 --model repeat --trace example.json
~~~

## Reproduction

Run inside spirejoy with fresh output directories, the pinned public encoder and simulator build tree under runs/g14/fast/build including examples/guide15.rs, the local content tables and graph mapping. Keep the checked-in aggregate manifests for provenance checks. The pretraining driver continues past step 64 for an independent reference. Only step 64 enters the current fine-tuning jobs. Local replays of the censored example use a private interrupted-run log if available.

~~~sh
uv run --locked python g26_build.py
uv run --locked python g27_build.py
uv run --locked python g28_build.py
uv run --locked python g30_build.py
uv run --locked python g32_build.py
uv run --locked python g32_counter.py build
uv run --locked python g33_probe.py build
uv run --locked python g34_build.py
mkdir -p runs/g35 runs/g36
for arm in fresh victory; do
  uv run --locked --with torch python g35_fresh.py "$arm" 2
done
for arm in win joint battle repeat list; do
  uv run --locked --with torch python g36_recover.py "$arm" 4
done
uv run --locked python g36_menus.py 3
uv run --locked --with torch python g36_fixed.py 32
uv run --locked --with torch python g36_fixed.py 96
uv run --locked python g36_eval.py 4 pre win joint battle repeat list
uv run --locked python g36_root.py 3
uv run --locked python g36_exchange.py 4
uv run --locked --with torch python g36_probe.py
uv run --locked --with torch python g36_skip.py 3
uv run --locked python g36_stall.py
uv run --locked --with torch python g36_report.py 4
uv run --locked python g36_release.py
~~~
