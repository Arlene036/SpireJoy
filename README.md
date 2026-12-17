# SpireJoy · Compass

Compass trains a shared Transformer for Ironclad and Silent on solo A10. A terminal rule rewards victories with burst damage, cycling, linked card effects or productive hand refreshes. A separate experiment tests how strongly inherited draft scores limit new choices. Human play motivates the measurements. All policy gradients and action comparisons come from simulator runs.

[Chinese study](spirejoy/COMPASS.md) · [Results](spirejoy/results/compass.json) · [Human play audit](spirejoy/COMPASS_VIDEO.md) · [Terminal rules](spirejoy/tempo_reward.py) · [Trainer](spirejoy/compass_fit.py) · [Evaluation](spirejoy/compass_report.py)

## Results

**Rules 1 won 93 of 128 starts, including 27 high-scoring wins.** That is 29.0% of wins, below the 70% target. The matched win-only policy had 29 high-scoring wins. The difference per start was −1.6 percentage points (paired 95% interval −9.4 to +6.2). The difference from Instinct was +3.1 points (−4.7 to +10.9). Neither comparison establishes a gain.

Reducing the inherited draft score changed 868 of 2,054 fixed menu choices for the rules policy. It also reduced high-scoring wins from 27 to 11. The reduced policy beat its similarly reduced win-only control by 3 high-scoring wins. We retain the full-weight rules policy for research and keep the baseline in place.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 97/128 (75.8%) | 23/97 (23.7%) | 23/128 (18.0%) | 57 · 12 | 40 · 11 |
| Tempo | 97/128 (75.8%) | 26/97 (26.8%) | 26/128 (20.3%) | 56 · 17 | 41 · 9 |
| Win 1 | 93/128 (72.7%) | 29/93 (31.2%) | 29/128 (22.7%) | 54 · 16 | 39 · 13 |
| Rules 1 | 93/128 (72.7%) | 27/93 (29.0%) | 27/128 (21.1%) | 57 · 16 | 36 · 11 |
| Win 1/8 | 44/128 (34.4%) | 8/44 (18.2%) | 8/128 (6.2%) | 25 · 6 | 19 · 2 |
| Rules 1/8 | 56/128 (43.8%) | 11/56 (19.6%) | 11/128 (8.6%) | 31 · 6 | 25 · 5 |

The six policies played the same 64 opening indices for both characters on simulator v0.111.0. Each policy selected the highest-scoring legal action throughout the run. Instinct is the upstream model. Tempo is a reference policy. Each of the two training objectives has two settings for the draft projection.

A high score requires a win with S at or above the 75th percentile of independent calibration wins. The cutoffs are 0.7694 for Ironclad and 0.7559 for Silent. The engine axis E cannot move the cutoffs. This proxy overlaps with the training objective. Human enjoyment and ease of learning remain unmeasured. Intervals resample opening indices 5,000 times, keeping all policies and both characters together. They omit retraining variance. The final 1,000 openings per character remain unused.

## Network

One bracket denotes an example token. The observation includes visible numeric values, individual cards, duplicates, upgrades, enchantments, relics, potions and legal actions. The 48 prior slots encode partial static properties. Self-attention takes Q, K and V from the current tokens. Each decision uses a single tower, and both characters share all weights. Critics are training-only.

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
               multiply by β                             │
                    └──────────────── + ─────────────────┘
                                      │
                          β zₐ + δₐ → legal argmax
                  (folded into a single linear layer at export)
```

## Training

1. Sample 7,680 positions, including 6,461 distinct positions, from 64 autonomous main runs and 1,326 continuations. The sampler balances character, tower and five sources. The collector tried all 753 legal options across 187 selected menus. Forced picks and repeated main prefixes stay out of PPO.
2. Update 5,908,231 parameters in three joint PPO steps from the same win-only warm start. Use the clipped surrogate with ratios clipped to [0.8, 1.2], add 0.5 times weighted terminal value error and subtract 0.002 times normalized entropy. Win and quality weights match the return. Only terminal rewards are paid.
3. Freeze the PPO model and learn one 256-dimensional draft correction vector from zero. At each legal option compute δ by taking its dot product with the hidden vector of that option. Minimize weighted softplus of δ(loser) − δ(winner) plus 0.06 times the mean within-menu variance of δ on 492 other training menus. The win-only objective uses matched differences in wins. The rules objective puts 35% on win comparisons and 65% on differences in quality where both actions win. Both fits use 120 Adam updates.
4. Export each fit twice. Keep the learned correction identical and multiply only the post-PPO draft logits by 1 or 1/8 before adding δ. Combat and other build weights are identical within each pair. The warm start had already softened the upstream draft readout. This experiment isolates the last projection's influence, leaving the pretrained representation in place.

## Terminal reward

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, C is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 C + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
```

The [Pulse calibration](spirejoy/results/pulse-knots.json) scales each style separately. The engine score additionally counts an extra draw that leads to playing the same card instance or an active discard followed by automatic play of that instance. Each event can count once before the enemy acts. With k qualifying plays so far this turn, weight each subsequent unit of actual enemy HP loss and spent block by k/(k+2). For each turn divide weighted damage plus weighted spent block capped at that damage by all opponent HP lost in the fight. Cap at one. Let x and y be the two largest shares on different turns, with zeros for missing turns.

```text
fight   = 0.35 sqrt(x) + 0.65 sqrt(min(1, 2y))
E       = calibrate(0.65 max(fight₁, fight₂) + 0.35 min(fight₁, fight₂))
R_win   = W
R_rules = W × (0.20 + 0.80 max(S, E))
```

The [engine calibration](spirejoy/results/tempo-knots.json) maps the median and 90th percentile to 0.50 and 0.85 using independent wins from 160 starts per character, with endpoints fixed. The rule captures timing and can include unrelated delayed damage. Pay once at termination with no action discount. W is one on victory and zero on defeat. Neither scoring nor sampling favors named cards, small decks, skips or player HP. No human moves, ratings, community frequencies or video metadata enter the loss.

## Draft distribution

Picks per reward menu containing that card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. Different routes lead to different offers. The comparison is descriptive.

| Card | Community | Instinct | Tempo | Win 1 | Rules 1 | Win 1/8 | Rules 1/8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 0/43 (0.0%) | 0/43 (0.0%) | 0/38 (0.0%) | 1/40 (2.5%) | 1/33 (3.0%) | 1/36 (2.8%) |
| THRASH | 2213/5572 (39.7%) | 0/21 (0.0%) | 0/19 (0.0%) | 0/21 (0.0%) | 1/19 (5.3%) | 3/19 (15.8%) | 5/20 (25.0%) |
| STOKE | 2782/5602 (49.7%) | 20/26 (76.9%) | 25/29 (86.2%) | 23/24 (95.8%) | 18/21 (85.7%) | 7/12 (58.3%) | 8/12 (66.7%) |
| BLOODLETTING | 7557/13184 (57.3%) | 10/42 (23.8%) | 10/51 (19.6%) | 8/49 (16.3%) | 9/52 (17.3%) | 3/33 (9.1%) | 7/41 (17.1%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/31 (0.0%) | 0/21 (0.0%) | 0/27 (0.0%) | 0/24 (0.0%) | 0/23 (0.0%) | 0/23 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/18 (0.0%) | 0/16 (0.0%) | 0/20 (0.0%) | 0/16 (0.0%) | 0/12 (0.0%) | 0/16 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/15 (0.0%) | 0/22 (0.0%) | 0/24 (0.0%) | 0/19 (0.0%) | 3/16 (18.8%) | 2/14 (14.3%) |
| ADRENALINE | 3707/4877 (76.0%) | 12/14 (85.7%) | 14/16 (87.5%) | 8/10 (80.0%) | 8/11 (72.7%) | 0/9 (0.0%) | 8/10 (80.0%) |
| ACROBATICS | 4977/11060 (45.0%) | 20/36 (55.6%) | 23/43 (53.5%) | 20/42 (47.6%) | 16/39 (41.0%) | 14/34 (41.2%) | 12/38 (31.6%) |
| PREPARED | 12205/32390 (37.7%) | 44/120 (36.7%) | 47/116 (40.5%) | 30/113 (26.5%) | 34/111 (30.6%) | 25/98 (25.5%) | 10/98 (10.2%) |
| ENVENOM | 1372/4886 (28.1%) | 9/14 (64.3%) | 10/18 (55.6%) | 12/20 (60.0%) | 12/19 (63.2%) | 7/15 (46.7%) | 6/16 (37.5%) |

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
uv run --locked python compass_trial.py instinct tempo win rules weak_win weak_rules --jobs 6
uv run --locked --with torch python compass_probe.py
uv run --locked --with torch python compass_audit.py
uv run --locked python compass_report.py > runs/compass/report.json
uv run --locked --with torch python compass_review.py --report runs/compass/report.json
uv run --locked python compass_depth.py --jobs 3
uv run --locked --with torch python -m pytest -q test_compass.py
```

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/compass/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python compass_play.py Silent 96870000 --folder runs/compass/weak_rules
uv run --locked python compass_play.py Ironclad 96870000 --folder runs/compass/rules --full
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
