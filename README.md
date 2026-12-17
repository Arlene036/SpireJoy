# SpireJoy · Reprise

A solo A10 policy for Ironclad and Silent. Reprise learns to rank card rewards from alternative continuations of the same game. The two characters share one Transformer with separate build and combat towers. The terminal score measures both productive hand replenishment within a turn and repeated contributions from the same physical card across turns. Human play informs the design. All action labels, terminal measurements and gradients come from simulator trajectories. This is rule-guided RL with no learned preference model.

[Chinese report](spirejoy/REPRISE.md) · [Aggregate results](spirejoy/results/reprise.json) · [Human gameplay audit](spirejoy/REPRISE_VIDEO.md) · [Reward](spirejoy/reprise_reward.py) · [Training](spirejoy/reprise_fit.py) · [Evaluation](spirejoy/reprise_report.py)

## Results

**Reprise won 93/128 (72.7%). Its high-score rate was 28/93 (30.1%) among wins and 28/128 (21.9%) among starts.** The target is above 70% of wins. The difference in high-scoring wins per start against the matched win-only control was +6.25 [+0.00, +12.50] percentage points with a paired 95% interval.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 96/128 (75.0%) | 21/96 (21.9%) | 21/128 (16.4%) | 50 · 12 | 46 · 9 |
| Paired win | 95/128 (74.2%) | 20/95 (21.1%) | 20/128 (15.6%) | 55 · 13 | 40 · 7 |
| Accord | 95/128 (74.2%) | 18/95 (18.9%) | 18/128 (14.1%) | 54 · 14 | 41 · 4 |
| Reprise | 93/128 (72.7%) | 28/93 (30.1%) | 28/128 (21.9%) | 54 · 18 | 39 · 10 |

All four policies played the same 64 opening indices per character on v0.111.0. Instinct is the upstream reference. Paired win is the primary outcome-only control. Accord isolates the objective without the recurrence term. The three trained policies share the starting checkpoint, samples, schedule and continuation policies. Each evaluation takes the legal argmax. The paired bootstrap resamples opening indices 5,000 times with both characters and all policies kept together. It excludes retraining variance. The final 1,000 openings per character remain unused.

The fixed endpoint is the 75th percentile of independent Pulse calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This proxy overlaps with training. The new term cannot change the cutoff. Human enjoyment and learnability remain unmeasured.

**Interpretation.** The high-score difference per start is compatible with zero at the lower confidence bound. Wins with any repeated contribution actually fell from 88 to 79. In the [output audit](spirejoy/results/reprise-drivers.json), a single output type, Shiv, led the cross-boss linked damage measure in all ten high-scoring Silent wins. About 35% of enemy HP loss in the model's Silent wins could not be tied to an active play. This experiment does not establish more varied builds or better handling of delayed payoffs. Reprise remains a research checkpoint.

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
M   = sum over instances of 2 sqrt(largest turn credit × runner-up credit)
T   = sqrt((M_supply + M_output) / (2D))
I   = calibrate(0.65 max(T₁, T₂) + 0.35 min(T₁, T₂))
J   = W × (max(S, C) + I) / 2
R   = 0.20 W + 0.80 J
```

For I, take damage before the first enemy action each turn. Require a same-turn traced input or replenishment. Give the output instance full damage credit and divide supply credit evenly among distinct upstream instances other than the output. Sum by physical instance and turn within a fight. Missing turns contribute zero. The same hit can be seen from two roles, each capped by the damage budget. Hits within one turn cannot establish recurrence. This measure can miss delayed or passive effects.

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. All arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

## Training

1. Try every legal option at 187 selected reward menus. The 753 options yielded 1,326 continuations. Sample 7,680 positions, 6,461 distinct, across character, tower and five sources including 64 natural training runs. Forced actions and duplicated prefixes are excluded from PPO.
2. Update 5,908,231 parameters in three joint PPO steps. Use the clipped surrogate with ratios clipped to [0.8, 1.2], plus 0.5 times weighted squared terminal value error and minus 0.002 times normalized entropy. Weight the win and quality terms by 0.20 and 0.80. Paired win uses weights 1 and 0. Accord uses J = W × max(S, C).
3. Add 860 simulations for ranking only, including 764 archived continuations and 96 fresh ones. Both continuation policies start with identical legal choices and matched random streams, then control the entire remainder. Average signed evidence equally across policies at the 71 crossed menus. This yields 2,186 continuations across all 187 menus.
4. Freeze both towers. Train a zero-initialized 256-weight correction on simulated alternatives. Compare outcomes for 35% of pair weight and quality when both win for 65%. The control uses outcomes alone. Minimize weighted softplus of the worse minus better correction plus 0.06 times the mean within-menu variance of corrections on 492 guard menus. Fold the result into the draft projection after 120 steps.

[Held continuation checks](spirejoy/reprise_audit.py) select an option on three random streams and evaluate it on the fourth at 87 diagnostic menus. These checks use a separate continuation policy. The [projection audit](spirejoy/accord_margin.py) measures how often the learned correction changes the initial preference. A [separate event check](spirejoy/accord_flow.py) traces replenished cards and newly generated energy to a common hit. It does not affect training.

## Reward choices

Picks per reward menu containing the card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. These are descriptive comparisons. The policies encounter different offers.

| Card | Community | Instinct | Paired win | Accord | Reprise |
| --- | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 3/46 (6.5%) | 1/37 (2.7%) | 0/42 (0.0%) | 0/45 (0.0%) |
| THRASH | 2213/5572 (39.7%) | 3/24 (12.5%) | 3/28 (10.7%) | 1/24 (4.2%) | 1/23 (4.3%) |
| STOKE | 2782/5602 (49.7%) | 16/18 (88.9%) | 14/16 (87.5%) | 13/16 (81.2%) | 12/16 (75.0%) |
| BLOODLETTING | 7557/13184 (57.3%) | 12/43 (27.9%) | 12/43 (27.9%) | 7/45 (15.6%) | 4/41 (9.8%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/14 (0.0%) | 0/12 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/19 (0.0%) | 0/23 (0.0%) | 0/17 (0.0%) | 0/18 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/23 (0.0%) | 0/15 (0.0%) | 0/20 (0.0%) | 0/19 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 19/23 (82.6%) | 11/15 (73.3%) | 14/15 (93.3%) | 15/17 (88.2%) |
| ACROBATICS | 4977/11060 (45.0%) | 13/35 (37.1%) | 12/34 (35.3%) | 12/31 (38.7%) | 12/27 (44.4%) |
| PREPARED | 12205/32390 (37.7%) | 37/94 (39.4%) | 28/87 (32.2%) | 37/94 (39.4%) | 39/101 (38.6%) |
| ENVENOM | 1372/4886 (28.1%) | 9/21 (42.9%) | 8/15 (53.3%) | 7/14 (50.0%) | 6/12 (50.0%) |

## Reproduction

Use the [local setup and V8-B checkpoint](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run in `spirejoy` with empty output directories. The supplied calibration files are fixed. The fixed-menu study also requires [the historical public menus](spirejoy/README.md#run-the-four-update-diagnostic) generated with `v8_fork.py fork`. Simulated trajectories, training checkpoints, media and the populated review page stay local.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python v9_collect.py
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked python match_trial.py confirm --jobs 4
uv run --locked --with torch python soft_fit.py collect --jobs 4
uv run --locked --with torch python soft_fit.py soft
uv run --locked python switch_collect.py train --jobs 4
uv run --locked python switch_collect.py confirm --jobs 4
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
uv run --locked python accord_collect.py --jobs 4
uv run --locked --with torch python accord_fit.py
uv run --locked python reprise_reward.py > runs/tempo/check-reprise.json
diff -u results/reprise-knots.json runs/tempo/check-reprise.json
uv run --locked --with torch python reprise_fit.py
uv run --locked --with torch python reprise_trial.py paired_win accord instinct reprise --jobs 6
uv run --locked --with torch python reprise_probe.py
uv run --locked --with torch python reprise_report.py > runs/reprise/report.json
uv run --locked python reprise_drivers.py > runs/reprise/drivers.json
uv run --locked --with torch python reprise_review.py --report runs/reprise/report.json
uv run --locked --with torch python -m pytest -q test_reprise.py
```

The output audit uses the published report in `results/reprise.json` and checks the model hashes. The optional `uv run --locked --with torch python reprise_expand.py --jobs 6` pilot collects fresh training starts and schedules extra menus by anonymous option coverage. These games are excluded from this checkpoint and all reported results.

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/reprise/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python reprise_play.py Silent 96891000 --folder runs/reprise/reprise
uv run --locked python reprise_play.py Ironclad 96891000 --folder runs/reprise/reprise --full
```
