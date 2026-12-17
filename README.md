# SpireJoy · Orbit

A solo A10 policy for Ironclad and Silent. Orbit learns to rank card rewards from alternative continuations of the same game. The two characters share one Transformer with separate build and combat towers. The terminal score measures both productive hand replenishment within a turn and repeated contributions from the same physical card across turns. Human play informs the design. All action labels, terminal measurements and gradients come from simulator trajectories. This is rule-guided RL with no learned preference model.

[Chinese report](spirejoy/ORBIT.md) · [Aggregate results](spirejoy/results/orbit.json) · [Human gameplay audit](spirejoy/ORBIT_VIDEO.md) · [Reward](spirejoy/reprise_reward.py) · [Training](spirejoy/orbit_fit.py) · [Evaluation](spirejoy/orbit_report.py)

## Results

**Orbit won 94/128 (73.4%). Its high-score rate was 27/94 (28.7%) among wins and 27/128 (21.1%) among starts.** The target is above 70% of wins. The difference in high-scoring wins per start against the matched win-only control was -0.78 [-8.59, +7.03] percentage points with a paired 95% interval.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 100/128 (78.1%) | 21/100 (21.0%) | 21/128 (16.4%) | 54 · 14 | 46 · 7 |
| Matched win | 101/128 (78.9%) | 28/101 (27.7%) | 28/128 (21.9%) | 56 · 21 | 45 · 7 |
| Orbit | 94/128 (73.4%) | 27/94 (28.7%) | 27/128 (21.1%) | 49 · 14 | 45 · 13 |

All policies played the same 64 opening indices per character on v0.111.0. Instinct is the upstream reference. The matched win-only control uses the same starting checkpoint, samples, schedule and continuation policies as Orbit. Each evaluation takes the legal argmax. The paired bootstrap resamples opening indices 5,000 times, keeping both characters and all policies together. It excludes retraining variance. The final 1,000 openings per character remain unused.

The fixed endpoint is the 75th percentile of independent Pulse calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This proxy overlaps with training. The new term cannot change the cutoff. Human enjoyment and learnability remain unmeasured.

Silent gained six high-scoring wins at 45 wins in each arm. Ironclad lost seven wins and seven high-scoring wins. Neither the pooled result nor the independent menu test establishes an advantage over the matched control. In 2,054 identical reward menus, the models disagreed 225 times. None of those switches selected an action to which the matched control assigned less than 1% probability. Exploring every option supplied counterexamples, but the fitted correction still favored familiar choices. This checkpoint is experimental.

The [score mixing test](spirejoy/orbit_envelope.py) checks whether a choice can rank first under any nonnegative combination of the fixed post-PPO score and the learned correction. Even allowing ties and a different ratio on every menu, neither Master Planner (0/14) nor Corrosive Wave (0/12) can win on this panel. Grand Finale can rank first on 4/20. [Audit counts](spirejoy/results/orbit-envelope.json) describe the two fixed projections only.

Switching to Orbit combat increased wins with both inputs linked to a hit from 39 to 48 under the win-only build policy. Under Orbit's own build policy, they fell from 40 to 27. The interaction was −17.19 percentage points per start (paired 95% interval −24.22 to −10.16). This exploratory comparison includes changes to the game path and needs replication on new openings.

### Swapping policies at inference

Each cell reports wins · high-scoring wins · wins with at least one linked hit supported by both hand replenishment and newly gained, spent energy. The two mixed arms add 256 simulations on the same opening indices. Both full policies were trained jointly. A swap includes the exported shared layers for the selected decision type, and changes future states. The [paired analysis](spirejoy/results/orbit-cross.json) measures policy combinations.

| Build and draft | Combat | Ironclad | Silent | Pooled |
| --- | --- | ---: | ---: | ---: |
| Win | Win | 56 · 21 · 31 | 45 · 7 · 8 | 101 · 28 · 39 |
| Orbit | Win | 54 · 17 · 31 | 44 · 11 · 9 | 98 · 28 · 40 |
| Win | Orbit | 57 · 19 · 35 | 45 · 7 · 13 | 102 · 26 · 48 |
| Orbit | Orbit | 49 · 14 · 23 | 45 · 13 · 4 | 94 · 27 · 27 |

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

1. Try every legal option at 283 selected reward menus. The 1,136 options yielded 1,709 continuations. Sample 7,680 positions, 6,716 distinct, across character, tower and five sources including 128 natural training runs. Forced actions and duplicated prefixes are excluded from PPO.
2. Update 5,908,231 parameters in three joint PPO steps. Use the clipped surrogate with ratios clipped to [0.8, 1.2], plus 0.5 times weighted squared terminal value error and minus 0.002 times normalized entropy. Weight the win and quality terms by 0.20 and 0.80. The matched control uses weights 1 and 0.
3. Add 860 simulations for ranking only, including 764 archived continuations and 96 additional ones. Both continuation policies start with identical legal choices and matched random streams, then control the entire remainder. Average signed evidence equally across policies at the 71 crossed menus. This yields 2,569 continuations across all 283 menus.
4. Freeze both towers. Train a zero-initialized 256-weight correction on simulated alternatives. Compare outcomes for 35% of pair weight and quality when both win for 65%. The control uses outcomes alone. Minimize weighted softplus of the worse minus better correction plus 0.06 times the mean within-menu variance of corrections on 999 guard menus. Fold the result into the draft projection after 120 steps.

[Menu selection](spirejoy/reprise_expand.py) counts the distinct training openings at which each anonymous option type was previously offered. This extends coverage without using names, community preferences or outcomes to choose menus. [Delayed output checks](spirejoy/orbit_trace.py) run separately from the reward. The [projection audit](spirejoy/accord_margin.py) measures how often the learned correction changes the initial preference. A [separate event check](spirejoy/accord_flow.py) traces replenished cards and newly generated energy to a common hit. It does not affect training.

## Reward choices

Picks per reward menu containing the card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. These are descriptive comparisons. The policies encounter different offers.

| Card | Community | Instinct | Matched win | Orbit |
| --- | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 1/41 (2.4%) | 1/46 (2.2%) | 1/49 (2.0%) |
| THRASH | 2213/5572 (39.7%) | 6/25 (24.0%) | 3/19 (15.8%) | 1/15 (6.7%) |
| STOKE | 2782/5602 (49.7%) | 14/16 (87.5%) | 19/22 (86.4%) | 14/17 (82.4%) |
| BLOODLETTING | 7557/13184 (57.3%) | 12/41 (29.3%) | 9/45 (20.0%) | 8/42 (19.0%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/25 (0.0%) | 0/17 (0.0%) | 0/18 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/18 (0.0%) | 0/21 (0.0%) | 0/17 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/20 (0.0%) | 0/24 (0.0%) | 0/25 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 10/11 (90.9%) | 11/12 (91.7%) | 14/14 (100.0%) |
| ACROBATICS | 4977/11060 (45.0%) | 15/34 (44.1%) | 20/37 (54.1%) | 16/33 (48.5%) |
| PREPARED | 12205/32390 (37.7%) | 40/115 (34.8%) | 42/121 (34.7%) | 58/130 (44.6%) |
| ENVENOM | 1372/4886 (28.1%) | 11/28 (39.3%) | 9/27 (33.3%) | 7/24 (29.2%) |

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
uv run --locked --with torch python reprise_expand.py --jobs 6
uv run --locked --with torch python orbit_fit.py
uv run --locked --with torch python orbit_trial.py paired_win reprise instinct orbit_win orbit --jobs 6
uv run --locked --with torch python orbit_probe.py
uv run --locked --with torch python orbit_envelope.py
uv run --locked --with torch python orbit_transfer.py
uv run --locked --with torch python orbit_report.py
uv run --locked --with torch python orbit_cross.py --jobs 6
uv run --locked --with torch python orbit_trace.py orbit_win
uv run --locked --with torch python orbit_trace.py orbit
uv run --locked --with torch python orbit_trace.py audit
uv run --locked --with torch python orbit_review.py
uv run --locked --with torch python orbit_balance.py --jobs 3
uv run --locked --with torch python -m pytest -q test_orbit.py test_reprise.py
```

The local outputs are `runs/orbit/report.json`, `drivers.json`, `trace.json` and `review.html`. Replication checks use the published earlier control hashes and require exact matches. A fresh run with different hashes must re-evaluate those controls on the earlier panel as well.

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/orbit/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python reprise_play.py Silent 96893000 --folder runs/orbit/orbit
uv run --locked python reprise_play.py Ironclad 96893000 --folder runs/orbit/orbit --full
```
