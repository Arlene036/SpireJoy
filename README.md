# SpireJoy · Cascade

A solo A10 policy for Ironclad and Silent. The two characters share one Transformer with separate build and combat towers. A terminal score measures whether replenishing the hand led to damage in the same turn. Human play informs the design. All action labels, terminal measurements and gradients come from simulator trajectories. This is rule-guided RL with no learned preference model.

[Chinese report](spirejoy/CASCADE.md) · [Aggregate results](spirejoy/results/cascade.json) · [Human gameplay audit](spirejoy/CASCADE_VIDEO.md) · [Reward](spirejoy/cascade_reward.py) · [Training](spirejoy/cascade_fit.py) · [Evaluation](spirejoy/cascade_report.py)

## Results

**Cascade won 146/192 (76.0%). Its high-score rate was 32/146 (21.9%) among wins and 32/192 (16.7%) among starts.** The target is above 70% of wins. The difference in high-scoring wins per start against the matched win-only control was -2.6 [-8.3, +3.6] percentage points with a paired 95% interval.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 149/192 (77.6%) | 39/149 (26.2%) | 39/192 (20.3%) | 80 · 24 | 69 · 15 |
| Win only | 142/192 (74.0%) | 37/142 (26.1%) | 37/192 (19.3%) | 76 · 21 | 66 · 16 |
| Compass | 142/192 (74.0%) | 36/142 (25.4%) | 36/192 (18.8%) | 78 · 24 | 64 · 12 |
| Cascade | 146/192 (76.0%) | 32/146 (21.9%) | 32/192 (16.7%) | 78 · 19 | 68 · 13 |

All four policies played the same 96 new opening indices per character on v0.111.0. Instinct is the upstream policy. The three trained arms share a win-only warm start, training sample, optimization settings and draft score scale. Compass uses a temporal refresh score. Each evaluation policy chooses the legal argmax throughout play. The interval resamples opening indices 5,000 times, keeping both characters and all policies together. It excludes retraining variance. The final 1,000 openings per character remain unused.

The high-score threshold is the 75th percentile of independent Pulse calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This fixed proxy overlaps with training. The new chain score cannot move the threshold. A high score does not establish that a player would enjoy the run or learn the strategy.

**Decision.** Keep Cascade as an experimental checkpoint. It gained four wins but lost five high-scoring wins relative to win only. Its own mean chain score among wins also fell, from 0.554 to 0.506 for Ironclad and 0.522 to 0.516 for Silent. The data do not justify replacing the reference policy. Neither of the two statistical goals was met.

## Architecture

One bracket is an example token. Matching deck copies may share a token with a count. Inputs include public numbers, card identity, upgrade and enchantment, relics, potions, boss and legal options. The 48 prior slots encode partial static properties. There is no lookahead into hidden draws. All attention is self-attention. Both characters use the same tower for a given decision type. Value projections are training-only.

```text
              Public observations · one bracket per example token

BUILD    [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
         [Offer A] [Offer B+] [Offer C] [Skip]
COMBAT   [Run] [Player] [Enemy 1] [Power] [Hand A] [Hand B] [Pile C] ...
         [Play A → Enemy 1] [Play B] [End turn]

                       For each visible token
         ID / category / section         210 numeric + 48 prior slots
               embeddings                 symlog → 512 → SiLU → 256
                   └──────────────── add ──────────────────┘
                                      │
                         [x₀] [x₁] ... [xₙ]   d = 256
                                      │
                ┌────── Shared Transformer block × 3 ──────┐
                │ U = RMSNorm(X)                           │
                │ Q = U Wq       K = U Wk       V = U Wv   │
                │ Y = X + SelfAttention(Q,K,V)  4 × 64     │
                │ Z = Y + SwiGLU(RMSNorm(Y))   256→704→256 │
                └─────────────────────┬────────────────────┘
                                      │
                         Route by public decision type
                 ┌────────────────────┴─────────────────────┐
           BUILD TOWER                                 COMBAT TOWER
         Block 4B → RMSNorm                         Block 4C → RMSNorm
            │            │                           │             │
 [option] [state] [kind] │                [option] [state] [kind]  │
            │         [state]                        │          [state]
       Select head     V_W,V_J                  Combat head      V_W,V_J
     ┌──────┴─────┐   MSE loss                 256 → 1          MSE loss
 Reward menu   Other build                           │
 Draft head    Build head                      Legal softmax
  256 → 1       256 → 1                              │
     │             │                             Combat PPO
 Legal softmax  Legal softmax
     │             │
 Stage 1 · Build PPO using both projections and one shared build MLP
 Stage 2 · Freeze both towers and all PPO heads
           For every legal reward choice, reuse its hidden vector hₐ

                     hₐ = SiLU(Wo optionₐ + Ws state + Wk kindₐ + b)
                                      │
                    ┌─────────────────┴──────────────────┐
              PPO projection                     New 256 weights
             zₐ = wᵀ hₐ + b₀                     δₐ = Δwᵀ hₐ
              frozen scalar                     learned on forks
                    │                                    │
                    └──────────────── + ─────────────────┘
                                      │
                            zₐ + δₐ → legal argmax
                  (folded into a single linear layer at export)
```

## Terminal score

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, L is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 L + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
```

[Pulse](spirejoy/pulse_reward.py) maps independent calibration percentiles 10, 50 and 90 to 0.15, 0.50 and 0.85 separately for each style. Cascade adds a fourth measure C. An extra draw that gets played or an active discard that triggers automatic play qualifies once per replenishment. Follow logged links to same-turn effective hits, including linked draw, discard, generation and energy transfers. A multi-hit play counts once toward k. A hit with multiple suppliers contributes its damage once.

```text
k   = number of qualifying play events linked to damage on the turn
d   = actual enemy HP loss linked to those events
b   = spent block linked to any qualifying event on the turn
D   = all enemy HP loss in the fight
u   = sqrt(min(1, (d + min(b, d)) / D) × k / (k + 2))
F   = 0.75 × best turn u + 0.25 × second-best turn u  (missing values = 0)
C   = calibrate(0.65 max(F₁, F₂) + 0.35 min(F₁, F₂))
R   = W × (0.20 + 0.80 max(S, C))
```

[Calibration](spirejoy/results/cascade-knots.json) maps the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. All arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

## Training

1. Try every legal option at 187 selected reward menus. The 753 options yielded 1,326 continuations. Sample 7,680 positions, 6,461 distinct, across character, tower and five sources including 64 natural training runs. Forced actions and duplicated prefixes are excluded from PPO.
2. Update 5,908,231 parameters in three joint PPO steps. Use the clipped surrogate with ratios clipped to [0.8, 1.2], plus 0.5 times weighted squared terminal value error and minus 0.002 times normalized entropy. Weight the win and quality terms by 0.20 and 0.80. Win only uses weights 1 and 0.
3. Freeze both towers. Train a zero-initialized 256-weight correction on simulated alternatives. Compare outcomes for 35% of pair weight and quality when both win for 65%. The control uses outcomes alone. Minimize weighted softplus of the worse minus better correction plus 0.06 times the mean within-menu variance of corrections on 492 guard menus. Fold the result into the draft projection after 120 steps.

The [audit](spirejoy/cascade_audit.py) recomputes labels and checks ranking stability across four continuations at 87 archived evaluation menus. In pairs where both options always won and three draws agreed, the fourth agreed 68/146 times for Ironclad and 124/175 times for Silent, excluding ties. Comparisons share openings. This limits what can be inferred from single continuations. [Crossed continuation tests](spirejoy/cascade_transfer.py) also isolate changes after the same initial pick. Across 12 archived states, the two models had the same first choice in all 12. Switching the continuation policy changed the win outcome for 7 of 48 forced options. Among pairs that always won, 12 of 29 quality orderings flipped. Each cell has just one continuation. The [status audit](spirejoy/cascade_report.py) records enemy effects that lack a direct damage path. Linking delayed damage remains unresolved.

## Reward choices

Picks per reward menu containing the card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. These are descriptive comparisons. The policies encounter different offers.

| Card | Community | Instinct | Win only | Compass | Cascade |
| --- | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 1/67 (1.5%) | 4/67 (6.0%) | 3/66 (4.5%) | 3/70 (4.3%) |
| THRASH | 2213/5572 (39.7%) | 4/39 (10.3%) | 3/34 (8.8%) | 4/39 (10.3%) | 4/40 (10.0%) |
| STOKE | 2782/5602 (49.7%) | 24/32 (75.0%) | 26/29 (89.7%) | 24/31 (77.4%) | 26/32 (81.2%) |
| BLOODLETTING | 7557/13184 (57.3%) | 17/63 (27.0%) | 13/55 (23.6%) | 11/53 (20.8%) | 10/58 (17.2%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/39 (0.0%) | 0/36 (0.0%) | 0/34 (0.0%) | 0/35 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/31 (0.0%) | 0/38 (0.0%) | 0/39 (0.0%) | 0/36 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/32 (0.0%) | 0/31 (0.0%) | 0/28 (0.0%) | 0/27 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 22/26 (84.6%) | 20/28 (71.4%) | 24/26 (92.3%) | 25/26 (96.2%) |
| ACROBATICS | 4977/11060 (45.0%) | 21/55 (38.2%) | 23/57 (40.4%) | 22/56 (39.3%) | 22/57 (38.6%) |
| PREPARED | 12205/32390 (37.7%) | 66/166 (39.8%) | 53/173 (30.6%) | 49/164 (29.9%) | 55/164 (33.5%) |
| ENVENOM | 1372/4886 (28.1%) | 12/26 (46.2%) | 6/17 (35.3%) | 9/21 (42.9%) | 9/22 (40.9%) |

## Reproduction

Use the [local setup and V8-B checkpoint](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run in `spirejoy` with empty output directories. The supplied calibration files are fixed. The transfer study also requires [the historical public menus](spirejoy/README.md#run-the-four-update-diagnostic) generated with `v8_fork.py fork`. Simulated trajectories, training checkpoints, media and the populated review page stay local.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python v9_collect.py
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked python match_trial.py confirm --jobs 4
uv run --locked --with torch python soft_fit.py collect --jobs 4
uv run --locked --with torch python soft_fit.py soft
uv run --locked python switch_collect.py train --jobs 4
uv run --locked --with torch python switch_fit.py relay
uv run --locked python switch_expand.py --jobs 4
uv run --locked python tempo_trial.py collect --jobs 4
uv run --locked --with torch python tempo_fit.py all
uv run --locked python tempo_depth.py --jobs 4
uv run --locked python tempo_depth.py --revisit --jobs 4
uv run --locked python tempo_depth.py --audit
uv run --locked python replica_probe.py collect --jobs 4
uv run --locked --with torch python compass_fit.py --threads 2
uv run --locked python cascade_reward.py > runs/tempo/check-calibration.json
diff -u results/cascade-knots.json runs/tempo/check-calibration.json
uv run --locked --with torch python cascade_fit.py
uv run --locked --with torch python cascade_trial.py instinct win compass cascade --jobs 6
uv run --locked --with torch python cascade_probe.py
uv run --locked --with torch python cascade_audit.py
uv run --locked --with torch python cascade_transfer.py --jobs 3
uv run --locked --with torch python cascade_cases.py
uv run --locked --with torch python cascade_report.py > runs/cascade/report.json
uv run --locked --with torch python cascade_review.py --report runs/cascade/report.json
uv run --locked --with torch python -m pytest -q test_cascade.py
```

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/cascade/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python cascade_play.py Silent 96880000 --folder runs/cascade/cascade
uv run --locked python cascade_play.py Ironclad 96880000 --folder runs/cascade/cascade --full
```
