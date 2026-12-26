# SpireJoy · Scratch 35

A shared Transformer learns both deck construction and combat from self-play for Ironclad and Silent. A fixed directed graph adjusts draft scores. An independent rule model measures what the deck actually does in battle. All trainable parameters start randomly. No author-trained policy, value weights, human actions or preference labels enter training.

**Research model.** Strict two-stage training improves early survival, but neither hero clears Act 1 in 1,000 tests each. The entire victory signal is zero. A separate self-play study tests local combat credit and longer scoring windows. No actor clears A10. This release leaves the live advisor unchanged.

[Report and card distributions](spirejoy/GRAPH35.md) · [Strict protocol](spirejoy/GRAPH35_FRESH.md) · [Stage results](spirejoy/results/graph35-fresh.json) · [Tensor and menu audit](spirejoy/results/graph35-stages.json) · [Tower exchange](spirejoy/results/graph35-exchange.json) · [Combat study](spirejoy/results/graph35.json)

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
    Strict test     .5 J → .5 (J + W)     paired PPO
    Separate study  + milestones + local combat + replay PPO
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

## Strict two-stage training

The [trainer](spirejoy/g35_fresh.py) initializes both towers with the same random root used by the victory control. Each arm uses 128 batches, eight openings per hero and two paths per opening. The first 64 batches optimize 0.5 J. The next 64 optimize 0.5 (J + W) without resetting Adam. W is one only for full victory. The control optimizes W throughout. No progress or local rewards enter these runs.

Matched runs use the difference in terminal rewards as advantage. One sampled draft on eligible paths branches over every legal action including skip. Each action advantage is its continuation return minus the expectation under the sampling policy. PPO weights are 0.30 for draft, 0.15 for other build decisions and 0.55 for combat. Clip ratios to [0.8, 1.2] with at most two passes, a 0.012 KL stop and learning rate 0.00065.

The strict learner saw 4,096 natural paths and 3,513 draft branches. Suppressing W changed zero advantages. The victory control saw 4,096 paths and 2,048 branches and made zero updates. [Independent verification](spirejoy/g35_stage_audit.py) checks all initial tensors and counts changes to each tower. The graph remains fixed.

### Held-out A10 results

Each cell uses the same two blocks of 500 openings per hero. Linked clears measure the share of battles won with a productive transfer in the first three turns, averaged per run. A separate high-win proxy requires full victory. High wins per start are zero and the fraction among wins is undefined. J is a rule-based proxy without human calibration.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J-full | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 0 | 0 | 1.949 | 0.0847 | 0.6% | 24.0% (214/893) |
| Ironclad | Pretraining | 0/1000 | 0 | 0 | 5.562 | 0.1246 | 3.2% | 6.4% (209/3289) |
| Ironclad | Fine-tuning | 0/1000 | 0 | 0 | 6.215 | 0.1393 | 5.7% | 0.6% (21/3689) |
| Silent | Victory only | 0/1000 | 0 | 0 | 1.590 | 0.0835 | 0.8% | 27.6% (180/653) |
| Silent | Pretraining | 0/1000 | 0 | 0 | 5.347 | 0.1419 | 11.2% | 6.7% (212/3142) |
| Silent | Fine-tuning | 0/1000 | 0 | 0 | 5.736 | 0.1626 | 15.2% | 1.0% (33/3434) |

[Crossing tower exports](spirejoy/results/graph35-exchange.json) on 256 starts per hero locates most of the extra floors in combat. The final policy rarely skips even with the graph disabled. In a separate [paired draft probe](spirejoy/results/graph35-skip.json), skipping beat the conditional pick distribution on mean J for 39 of 95 Ironclad menus and 27 of 80 Silent menus. Four additional continuation streams per action limit the precision of each comparison.

## Separate combat study

All five arms resume one [self-play checkpoint](spirejoy/results/graph32-origin.json) with 12,800 natural runs. Each arm resets Adam and runs 64 batches, 2,048 natural paths. Three paired continuations price every legal action on sampled draft menus. Only the victory control trains exclusively on W. The other arms use

~~~text
Terminal = .5 (W + J) + .10 act1 + .20 act2 + .20 clip((floor - 1) / 48, 0, 1)
Loss = .30 draft + .15 other + .20 combat + .35 local + replay_weight × replay
~~~

The eight-turn arm truncates combat evidence at turn eight. The other scoring arms use every recorded turn. Local combat compares all actions at selected decisions using .45 battle victory + .20 battle J. Four replays per elite or boss compare each battle outcome to the mean of its three peers. In the failure-credit arms only, four losses receive .35 D / (100 + D) before centering, using confirmed damage D. Replay weight is .12 or .36 in the triple arm. The victory control retains the run-level weights of the strict control.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J-full | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 64 | 0 | 11.534 | 0.2427 | 23.7% | 0.0% (1/5996) |
| Ironclad | Eight turns | 0/1000 | 86 | 0 | 12.178 | 0.2495 | 25.0% | 0.0% (1/6323) |
| Ironclad | All turns | 0/1000 | 60 | 0 | 11.926 | 0.2535 | 26.0% | 0.0% (1/6192) |
| Ironclad | Failure credit | 0/1000 | 79 | 1 | 12.112 | 0.2473 | 23.8% | 0.0% (1/6378) |
| Ironclad | Triple replay | 0/1000 | 85 | 1 | 12.529 | 0.2309 | 19.9% | 0.0% (1/6502) |
| Silent | Victory only | 0/1000 | 12 | 0 | 9.976 | 0.2978 | 46.5% | 0.0% (1/5172) |
| Silent | Eight turns | 0/1000 | 17 | 0 | 10.066 | 0.3093 | 47.8% | 0.0% (0/5259) |
| Silent | All turns | 0/1000 | 14 | 0 | 10.369 | 0.3097 | 46.9% | 0.0% (0/5378) |
| Silent | Failure credit | 0/1000 | 13 | 0 | 9.633 | 0.3016 | 47.5% | 0.0% (0/5114) |
| Silent | Triple replay | 0/1000 | 22 | 0 | 10.528 | 0.2860 | 45.7% | 0.0% (1/5427) |

The selection rule favors full wins, then more Act 2 clears without fewer Act 1 clears. The triple replay arm passed the same rule on independent openings. It cleared Act 1 in 121 of 2,000 confirmation runs versus 73 for the control, but only one Ironclad run cleared Act 2. Silent discard sequences with a witnessed payoff fell from 281 to 214 runs out of 1,000. This is a progression checkpoint with a measurable tradeoff. One training seed limits generalization.

[Protocol](spirejoy/GRAPH35_PLAN.md) · [Fixed menus](spirejoy/results/graph35-fixed64.json) · [Graph sensitivity](spirejoy/results/graph35-graph.json) · [Matched encounters](spirejoy/results/graph35-challenge.json) · [Boss replays](spirejoy/results/graph35-cases.json)

## Offline replay

The local Apple Silicon experiment kit contains nine actor exports, PyTorch checkpoints, an offline simulator, the rule scorer and aggregate results. Specify finetune to use the strict two-stage checkpoint. The default is the selected checkpoint from the separate combat study. The JSON field complete_j measures full-window J. The field extended is the eight-turn variant. The field joy preserves the original scoring reference.

~~~sh
chmod +x scratch35
uv run --no-project python play.py Silent 125303000 --model pretrain
uv run --no-project python play.py Silent 125303000 --model finetune
uv run --no-project python play.py Silent 125303000 --model finetune --no-graph
uv run --no-project python play.py Ironclad 125901000 --model focus --trace example.json
~~~

## Reproduction

Run from spirejoy with fresh run directories, a compatible simulator source tree, content tables, encoder and graph mapping. The strict model requires no parent checkpoint. The commands below also reconstruct the independent combat study and the held-out diagnostic panels.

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
mkdir -p runs/g35
uv run --locked python g35_probe.py build
for arm in fresh victory; do
  uv run --locked --with torch python g35_fresh.py "$arm" 2
done
uv run --locked --with torch python g35_strict.py 4
uv run --locked python g35_exchange.py 4
uv run --locked python g35_receipts.py
uv run --locked --with torch python g35_skip.py 3
uv run --locked python g35_menus.py 4
uv run --locked --with torch python g35_stage_audit.py
for arm in win early full dense focus; do
  uv run --locked --with torch python g35_train.py "$arm" 2
done
uv run --locked --with torch python g35_fixed.py 32
uv run --locked --with torch python g35_fixed.py 64
uv run --locked python g35_eval.py 5 pre early full dense focus
uv run --locked python g35_graph.py 4
for arm in pre early full dense focus; do
  uv run --locked python g35_challenge.py "$arm" 4
done
uv run --locked python g35_challenge.py report
uv run --locked --with torch python g35_report.py main 7
uv run --locked python g35_report.py extra 6
uv run --locked python g35_release.py
~~~
