# SpireJoy · Scratch 31

A two-tower Transformer builds decks and fights as Ironclad and Silent in *Slay the Spire 2*. Both heroes train together through simulator self-play. An independent rule model scores combat evidence at the end of a run. A directed knowledge graph adjusts card reward logits.

**Research checkpoint.** Both towers in the primary experiment start at random weights. Training uses no author-trained checkpoint, human actions or preference labels. The first 1,024 runs reward only the enjoyment proxy. The second 1,024 add a bonus for winning A10. No trajectory wins during training, so the added term changes zero action advantages. The policy learns to beat most weak encounters but fails to clear Act 1 in either character's 1,000 held-out runs. The enjoyable-win share among wins is undefined. No live advisor has been changed.

[Detailed report and pick rates](spirejoy/GRAPH31.md) · [Random-start protocol](spirejoy/GRAPH31_FRESH.md) · [Continuation protocol](spirejoy/GRAPH31_PLAN.md) · [Results](spirejoy/results/graph31.json) · [Common observations](spirejoy/results/graph31-fixed.json) · [Cycle audit](spirejoy/results/graph31-cycles.json)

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
              terminal only     R = 0.5 J      →  0.5 (J + W)
                    paired PPO updates both towers and shared block
~~~

The [policy](spirejoy/g26_model.py) embeds public state and legal action tokens. The build and combat towers have distinct second Transformer blocks and action heads. Each decision uses the shared block and one tower. Of 209,820 parameters, 209,810 are trainable. The [graph](spirejoy/knowledge/README.md) has ten fixed coefficients. It adds 1.2 times the strongest missing support signal and 0.8 times the reverse supply signal to each draft logit. PPO recomputes the same adjustment. Unmapped cards get zero adjustment. The graph targets 0.115.0 and the simulator uses 0.111.0.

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

## Terminal-only training from random weights

[Training](spirejoy/g31_fresh.py) uses seed 261206, two action streams on each of eight starts per hero per batch, Adam at 0.00065, a PPO ratio clip of 0.8 to 1.2 and at most two epochs. Each natural action gets the paired return difference. At a sampled card reward, every legal option gets an independent continuation and an advantage relative to the old policy expectation. Loss weights are 0.30 for drafting, 0.15 for other build decisions and 0.55 for combat. No local battle reward is used.

The [victory-only control](spirejoy/results/graph31-null.json) records no parameter updates over the same 2,048 natural runs. The two-stage arm covers 1,497 draft continuations in addition to its 2,048 natural runs. The coefficient on J stays constant. Adding victory changes none of the advantages in any of the 64 batches.

Each row below uses the same two blocks of 500 held-out openings per hero at A10, sampled at temperature one without search. Linked clears measure the mean within-run fraction of battles won with a productive resource transfer in the first three turns. They measure a local outcome.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 0 | 0 | 1.972 | 0.0819 | 0.7% | 27.2% (236/868) |
| Ironclad | Joy pretraining | 0/1000 | 0 | 0 | 2.435 | 0.0889 | 0.7% | 24.0% (286/1193) |
| Ironclad | Joy and victory | 0/1000 | 0 | 0 | 5.930 | 0.1319 | 4.6% | 9.3% (320/3457) |
| Silent | Victory only | 0/1000 | 0 | 0 | 1.583 | 0.0781 | 0.9% | 23.2% (139/599) |
| Silent | Joy pretraining | 0/1000 | 0 | 0 | 1.959 | 0.0848 | 1.0% | 22.5% (194/862) |
| Silent | Joy and victory | 0/1000 | 0 | 0 | 5.536 | 0.1434 | 11.2% | 10.8% (353/3256) |

## Matched self-play continuations

A separate [experiment](spirejoy/g31_train.py) continues a common actor with 8,704 prior self-play runs, also descended from random initialization. Each arm adds 2,048 runs. These results cannot establish the effect of two-stage pretraining. Victory uses only the A10 outcome. Joint uses equal weights on victory and J plus local combat PPO. Milestones replaces victory with the mean of clipped cleared fights divided by eight and acts cleared divided by two. Rechecks adds two shared follow-up policy streams on disputed combat menus. A small hinge term favors an alternative clearing three of three when the original leader clears at most one. The graph-off arm disables the graph for this continuation and its evaluation. The common ancestor previously used the graph.

| Hero | Policy | A10-wins | Act-1-clears | Act-2-clears | Mean-floor | J | Linked-clears | Skip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Victory only | 0/1000 | 31 | 0 | 9.648 | 0.2238 | 21.5% | 0.0% (1/5458) |
| Ironclad | Joint | 0/1000 | 35 | 0 | 10.542 | 0.2302 | 23.3% | 0.0% (1/5892) |
| Ironclad | Milestones | 0/1000 | 31 | 0 | 10.236 | 0.2322 | 23.1% | 0.3% (14/5487) |
| Ironclad | Rechecks | 0/1000 | 35 | 0 | 10.123 | 0.2144 | 18.8% | 0.1% (4/5420) |
| Ironclad | Rechecks without graph | 0/1000 | 26 | 0 | 9.855 | 0.2112 | 18.8% | 0.0% (0/5447) |
| Silent | Victory only | 0/1000 | 6 | 0 | 7.938 | 0.2667 | 41.0% | 0.0% (2/4570) |
| Silent | Joint | 0/1000 | 5 | 0 | 8.406 | 0.2878 | 44.5% | 0.0% (1/4716) |
| Silent | Milestones | 0/1000 | 6 | 0 | 8.525 | 0.2631 | 40.8% | 0.4% (17/4609) |
| Silent | Rechecks | 0/1000 | 4 | 0 | 8.332 | 0.2700 | 40.7% | 0.0% (1/4532) |
| Silent | Rechecks without graph | 0/1000 | 3 | 0 | 8.072 | 0.2534 | 38.6% | 0.0% (1/4586) |

Rechecks reduced very sharp combat predictions on 1,211 fixed decisions. It selected a three-clear alternative on 4/37 qualifying menus, matching Milestones. Ironclad lost 0.018 in J against Milestones, with a paired 95% interval of −0.024 to −0.012. One Ironclad recheck run reached the 100-turn limit and counts as a non-win. Switching the graph off at inference changed the top draft action on 15/714 Ironclad and 17/597 Silent menus for Rechecks. These measurements cover a single training initialization. They do not establish human enjoyment or durable learning of graph relationships.

## Offline replay

The local Apple Silicon kit contains the simulator, scorer and eight labeled checkpoints. The default fresh actor is the random-start two-stage endpoint. The joint actor is the separate continuation used for research. The second example replays the stalled fight.

~~~sh
chmod +x scratch31
uv run --no-project python play.py Silent 121303000 --model fresh
uv run --no-project python play.py Ironclad 121901033 --model repeat --trace stall.json
uv run --no-project python play.py Silent 121303000 --model joint --no-graph
~~~

## Reproduction

Run in spirejoy with fresh output directories. Local simulator sources, generated content tables, the encoder and the graph mapping are required. The repository contains scripts and aggregate results. The first block reproduces the terminal-only experiment. The second reconstructs the independent self-play parent, evaluates continuations and validates the archive.

~~~sh
uv run --locked python g26_build.py
uv run --locked python g27_build.py
uv run --locked python g28_build.py
uv run --locked python g30_build.py
uv run --locked --with torch python g31_fresh.py 2
uv run --locked --with torch python g31_null.py 2
uv run --locked python g31_stages.py 4 random half fresh
~~~

~~~sh
uv run --locked --with torch python g26_train.py two --arm two
uv run --locked --with torch python g27_graph.py strong
uv run --locked --with torch python g28_train.py practice
uv run --locked --with torch python g29_train.py delayed
uv run --locked --with torch python g30_train.py settled
uv run --locked python g31_build.py
uv run --locked python g31_probe.py
for arm in win joint steady repeat blind; do
  uv run --locked --with torch python g31_train.py "$arm" 2
done
uv run --locked python g31_eval.py 4 pre win joint steady repeat blind repeat-off blind-on
uv run --locked --with torch python g31_fixed.py
uv run --locked --with torch python g31_report.py
uv run --locked python g31_cycles.py
uv run --locked python g31_release.py
~~~
