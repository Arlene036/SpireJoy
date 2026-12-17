# SpireJoy · Accord

A solo A10 policy for Ironclad and Silent. Accord learns to rank card rewards from alternative continuations of the same game. The two characters share one Transformer with separate build and combat towers. A terminal score measures whether replenishing the hand led to damage in the same turn. Human play informs the design. All action labels, terminal measurements and gradients come from simulator trajectories. This is rule-guided RL with no learned preference model.

[Chinese report](spirejoy/ACCORD.md) · [Aggregate results](spirejoy/results/accord.json) · [Human gameplay audit](spirejoy/ACCORD_VIDEO.md) · [Reward](spirejoy/cascade_reward.py) · [Training](spirejoy/accord_fit.py) · [Evaluation](spirejoy/accord_report.py)

## Results

**Accord won 84/128 (65.6%). Its high-score rate was 26/84 (31.0%) among wins and 26/128 (20.3%) among starts.** The target is above 70% of wins. The difference in high-scoring wins per start against the matched win-only control was -0.8 [-7.8, +6.2] percentage points with a paired 95% interval.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 88/128 (68.8%) | 36/88 (40.9%) | 36/128 (28.1%) | 49 · 18 | 39 · 18 |
| Win only | 81/128 (63.3%) | 26/81 (32.1%) | 26/128 (20.3%) | 45 · 15 | 36 · 11 |
| Cascade | 88/128 (68.8%) | 31/88 (35.2%) | 31/128 (24.2%) | 52 · 22 | 36 · 9 |
| Paired win | 88/128 (68.8%) | 27/88 (30.7%) | 27/128 (21.1%) | 49 · 17 | 39 · 10 |
| Accord | 84/128 (65.6%) | 26/84 (31.0%) | 26/128 (20.3%) | 49 · 15 | 35 · 11 |

All five policies played the same 64 opening indices per character on v0.111.0. Instinct is the upstream reference. The other four arms cross the terminal objective (binary or rules) with one or two continuation policies for the ranking targets. Win only and Cascade use one policy throughout. Paired win and Accord add a second policy at 71 menus. The primary control for Accord is Paired win. Each evaluation policy chooses the legal argmax throughout play. The interval resamples opening indices 5,000 times, keeping both characters and all policies together. It excludes retraining variance. The final 1,000 openings per character remain unused.

The high-score threshold is the 75th percentile of independent Pulse calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This fixed proxy overlaps with training. The new chain score cannot move the threshold. A high score does not establish that a player would enjoy the run or learn the strategy.

Accord is an experimental checkpoint. It produced one fewer high-scoring win than the matched control. In fixed situations, the learned correction by itself ranked Juggling first on 6 of 33 offers. It never ranked Master Planner or Corrosive Wave first in 14 and 12 offers respectively. The original projection alone cannot explain this pattern.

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
3. Reuse these joint checkpoints unchanged. Add 860 simulations for ranking only, including 764 archived continuations and 96 fresh ones. Both continuation policies start with identical legal choices and matched random streams, then control the entire remainder. Average signed evidence equally across policies at the 71 crossed menus. This yields 2,186 continuations across all 187 menus.
4. Freeze both towers. Train a zero-initialized 256-weight correction on simulated alternatives. Compare outcomes for 35% of pair weight and quality when both win for 65%. The control uses outcomes alone. Minimize weighted softplus of the worse minus better correction plus 0.06 times the mean within-menu variance of corrections on 492 guard menus. Fold the result into the draft projection after 120 steps.

[Held continuation checks](spirejoy/accord_audit.py) use two reserved draws on 47 training menus. The [projection audit](spirejoy/accord_margin.py) measures how often the learned correction changes the initial preference. A [separate event check](spirejoy/accord_flow.py) traces replenished cards and newly generated energy to a common hit. It does not affect training.

## Reward choices

Picks per reward menu containing the card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. These are descriptive comparisons. The policies encounter different offers.

| Card | Community | Instinct | Win only | Cascade | Paired win | Accord |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 0/42 (0.0%) | 0/34 (0.0%) | 0/36 (0.0%) | 0/36 (0.0%) | 0/37 (0.0%) |
| THRASH | 2213/5572 (39.7%) | 1/23 (4.3%) | 2/17 (11.8%) | 1/14 (7.1%) | 1/17 (5.9%) | 1/16 (6.2%) |
| STOKE | 2782/5602 (49.7%) | 26/27 (96.3%) | 27/27 (100.0%) | 25/26 (96.2%) | 27/27 (100.0%) | 26/26 (100.0%) |
| BLOODLETTING | 7557/13184 (57.3%) | 14/48 (29.2%) | 8/47 (17.0%) | 8/47 (17.0%) | 9/44 (20.5%) | 8/46 (17.4%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/28 (0.0%) | 0/21 (0.0%) | 0/24 (0.0%) | 0/22 (0.0%) | 0/23 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/17 (0.0%) | 0/16 (0.0%) | 0/21 (0.0%) | 0/17 (0.0%) | 0/19 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/26 (0.0%) | 0/23 (0.0%) | 0/26 (0.0%) | 0/23 (0.0%) | 0/28 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 9/15 (60.0%) | 9/14 (64.3%) | 12/15 (80.0%) | 13/19 (68.4%) | 13/15 (86.7%) |
| ACROBATICS | 4977/11060 (45.0%) | 23/44 (52.3%) | 25/40 (62.5%) | 23/39 (59.0%) | 21/39 (53.8%) | 28/43 (65.1%) |
| PREPARED | 12205/32390 (37.7%) | 40/104 (38.5%) | 25/92 (27.2%) | 24/92 (26.1%) | 32/87 (36.8%) | 26/90 (28.9%) |
| ENVENOM | 1372/4886 (28.1%) | 9/17 (52.9%) | 6/16 (37.5%) | 6/17 (35.3%) | 5/16 (31.2%) | 6/18 (33.3%) |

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
uv run --locked --with torch python accord_trial.py win cascade instinct paired_win accord --jobs 6
uv run --locked --with torch python accord_probe.py
uv run --locked --with torch python accord_report.py > runs/accord/report.json
uv run --locked --with torch python accord_review.py --report runs/accord/report.json
uv run --locked --with torch python -m pytest -q test_accord.py
```

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/accord/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python accord_play.py Silent 96890000 --folder runs/accord/accord
uv run --locked python accord_play.py Ironclad 96890000 --folder runs/accord/accord --full
```
