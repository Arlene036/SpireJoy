# SpireJoy · Tempo

Tempo trains a shared Transformer to build decks and play fights for Ironclad and Silent. It asks whether renewing the hand, using the new cards and producing damage in more than one turn can help the policy find satisfying wins. Human play motivates a rule-based terminal score. Only simulator trajectories enter training.

[Study in Chinese](spirejoy/TEMPO.md) · [Metrics](spirejoy/results/tempo.json) · [Human play](spirejoy/TEMPO_VIDEO.md) · [Terminal scoring](spirejoy/tempo_reward.py) · [Training](spirejoy/tempo_fit.py) · [Matched control](spirejoy/tempo_steps.py)

## Results

**Tempo recorded 20 high-scoring wins in 96 starts.** This is 28.2% of 71 wins, below the 70% target. The win-only control with the same number of draft updates also recorded 20. We keep Tempo as an experimental policy.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 72/96 (75.0%) | 18/72 (25.0%) | 18/96 (18.8%) | 40 · 12 | 32 · 6 |
| Start | 76/96 (79.2%) | 17/76 (22.4%) | 17/96 (17.7%) | 40 · 10 | 36 · 7 |
| Relay | 69/96 (71.9%) | 21/69 (30.4%) | 21/96 (21.9%) | 36 · 13 | 33 · 8 |
| Win only | 63/96 (65.6%) | 13/63 (20.6%) | 13/96 (13.5%) | 36 · 10 | 27 · 3 |
| Win 7 | 69/96 (71.9%) | 20/69 (29.0%) | 20/96 (20.8%) | 35 · 11 | 34 · 9 |
| Pulse | 76/96 (79.2%) | 20/76 (26.3%) | 20/96 (20.8%) | 43 · 13 | 33 · 7 |
| Tempo | 71/96 (74.0%) | 20/71 (28.2%) | 20/96 (20.8%) | 39 · 13 | 32 · 7 |

Solo A10 v0.111.0. Seven policies each played the same 48 opening indices on both characters, taking greedy legal actions. Instinct is the upstream model. Start is the common initialization. Relay is a reference policy. Win only uses the same change limit as Tempo. Win 7 is the additional control with the same number of draft updates.

A high score requires a win and a fixed Pulse score at or above the 75th percentile of separate calibration wins. The cutoffs are 0.7694 for Ironclad and 0.7559 for Silent. The new axis cannot change the endpoint. The paired difference in high scores per start was 0.0 percentage points against Win 7 (95% interval −7.3 to +7.3), +7.3 against Win only (−2.1 to +17.7) and +2.1 against Instinct (−8.3 to +12.5). Intervals resample the 48 opening indices 5,000 times with both characters held together. They omit retraining variance. The endpoint overlaps with part of the training objective. Human enjoyment and ease of learning are unmeasured. The final 1,000 starts per character remain unused.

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
 Stage 2 · Clone the draft MLP + projection, fit this copy to paired outcomes

 Head(a) = Linear₁(SiLU(Wo optionₐ + Ws state + Wk kindₐ + bias))
```

Joint PPO updates 5,908,231 parameters. The second stage copies the complete reward-menu head and fits its 197,121 parameters with the encoder frozen. At inference each reward choice uses this copy. All other choices keep their respective PPO heads.

## Terminal reward

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, C is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 C + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
```

The [Pulse calibration](spirejoy/results/pulse-knots.json) scales each style separately. Tempo additionally counts an extra draw that leads to playing the same card instance or an active discard followed by automatic play of that instance. Each event can count once before the enemy acts. With k qualifying plays so far this turn, weight each subsequent unit of actual enemy HP loss and spent block by k/(k+2). For each turn divide weighted damage plus weighted spent block capped at that damage by all opponent HP lost in the fight. Cap at one. Let x and y be the two largest shares on different turns, with zeros for missing turns.

```text
fight   = 0.35 sqrt(x) + 0.65 sqrt(min(1, 2y))
E       = calibrate(0.65 max(fight₁, fight₂) + 0.35 min(fight₁, fight₂))
R_win   = W
R_pulse = W × (0.20 + 0.80 S)
R_tempo = W × (0.20 + 0.80 max(S, E))
```

The [engine calibration](spirejoy/results/tempo-knots.json) maps the median and 90th percentile to 0.50 and 0.85 using independent wins from 160 starts per character, with endpoints fixed. The rule captures timing and can include unrelated delayed damage. Pay once at termination with no action discount. W is one on victory and zero on defeat. Neither scoring nor sampling favors named cards, small decks, skips or player HP. No human moves, ratings, community frequencies or video metadata enter the loss.

## Training and checks

- The collector tried all 625 legal options across 155 training menus, including skip where legal. It generated 1,198 continuations. PPO consumed sampled autonomous actions from these suffixes and 64 fresh main runs. Forced choices and older prefixes stay out. The 6,144 sampled positions include 5,571 distinct ones. The sampler balances characters, towers and four sources.
- The towers share three PPO updates from identical weights and optimizer state. The clipped ratio lies in [0.8, 1.2]. The objective adds 0.5 times weighted terminal value error and subtracts 0.002 times normalized entropy. Win and quality weights match the return. The model uses no step reward.
- The copied menu head ranks action pairs with weighted logistic loss. Win comparisons use matched outcome differences. Style comparisons require both alternatives to win on the same stream. The rules arms allocate 35% of pair weight to outcomes and 65% to quality. Train-only guards add 0.15 times mean KL from the PPO policy on 494 additional menus.
- The minimum loss within mean guard TV of 0.18 selected step 120 for Win only and step 7 for both rule arms. The extra Win 7 control keeps the PPO actors byte-identical to Win only. On 2,054 historical menus Tempo disagreed with Win only 588 times, with Win 7 just 20 times and with Pulse 13 times. The difference in the selected step materially affects the comparison.
- A Silent win on opening 96860031 included seven draws of Grand Finale across the two final bosses and no recorded plays of it. We track final ownership, draws and plays separately. The [additional coverage check](spirejoy/tempo_depth.py) is excluded from policy training. [Replaying 128 more branches](spirejoy/results/tempo-coverage.json) across 32 menus increased the number of anonymous card types tried on at least two opening indices from 57 to 75 for Ironclad and from 58 to 76 for Silent.

## Draft distribution

Picks per reward menu containing that card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. Different routes lead to different offers. The comparison is descriptive.

| Card | Community | Instinct | Start | Relay | Win only | Win 7 | Pulse | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 1/31 (3.2%) | 1/39 (2.6%) | 0/35 (0.0%) | 1/36 (2.8%) | 1/41 (2.4%) | 1/38 (2.6%) | 1/37 (2.7%) |
| THRASH | 2213/5572 (39.7%) | 0/18 (0.0%) | 0/19 (0.0%) | 0/22 (0.0%) | 1/21 (4.8%) | 0/20 (0.0%) | 0/22 (0.0%) | 0/21 (0.0%) |
| STOKE | 2782/5602 (49.7%) | 20/25 (80.0%) | 22/26 (84.6%) | 18/22 (81.8%) | 15/21 (71.4%) | 20/24 (83.3%) | 20/23 (87.0%) | 20/23 (87.0%) |
| BLOODLETTING | 7557/13184 (57.3%) | 8/31 (25.8%) | 10/35 (28.6%) | 8/31 (25.8%) | 9/32 (28.1%) | 7/37 (18.9%) | 6/36 (16.7%) | 6/35 (17.1%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/13 (0.0%) | 0/14 (0.0%) | 0/16 (0.0%) | 0/14 (0.0%) | 0/13 (0.0%) | 0/13 (0.0%) | 0/13 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/15 (0.0%) | 0/17 (0.0%) | 0/22 (0.0%) | 0/19 (0.0%) | 0/19 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/9 (0.0%) | 0/13 (0.0%) | 0/11 (0.0%) | 0/11 (0.0%) | 1/10 (10.0%) | 0/10 (0.0%) | 1/11 (9.1%) |
| ADRENALINE | 3707/4877 (76.0%) | 8/13 (61.5%) | 9/11 (81.8%) | 11/12 (91.7%) | 12/14 (85.7%) | 8/12 (66.7%) | 9/13 (69.2%) | 9/12 (75.0%) |
| ACROBATICS | 4977/11060 (45.0%) | 13/30 (43.3%) | 14/31 (45.2%) | 14/31 (45.2%) | 11/26 (42.3%) | 17/31 (54.8%) | 15/30 (50.0%) | 15/30 (50.0%) |
| PREPARED | 12205/32390 (37.7%) | 30/74 (40.5%) | 38/80 (47.5%) | 32/79 (40.5%) | 26/80 (32.5%) | 35/78 (44.9%) | 36/81 (44.4%) | 36/80 (45.0%) |
| ENVENOM | 1372/4886 (28.1%) | 1/17 (5.9%) | 1/15 (6.7%) | 2/17 (11.8%) | 3/16 (18.8%) | 1/15 (6.7%) | 0/15 (0.0%) | 0/14 (0.0%) |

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
for label in instinct start relay win pulse tempo
do
  uv run --locked python tempo_trial.py "$label" --jobs 4
done
uv run --locked --with torch python tempo_steps.py --jobs 4
uv run --locked python replica_probe.py collect --jobs 4
uv run --locked --with torch python tempo_probe.py
uv run --locked --with torch python tempo_audit.py
uv run --locked python tempo_report.py > runs/tempo/report.json
uv run --locked --with torch python tempo_review.py
uv run --locked python tempo_depth.py --jobs 4
uv run --locked python tempo_depth.py --revisit --jobs 4
uv run --locked python tempo_depth.py --audit
uv run --locked --with torch python -m pytest -q test_tempo.py
```

The review command checks local counts against the published results before generating `runs/tempo/review.html` in Chinese. The final two collection commands measure additional coverage. Their outputs are separate from fitting and evaluation.

### Run one game

Each model folder contains three Rust-compatible views and a SHA-256 manifest. Keep the three views together. The launcher checks their hashes and prints the actual objective and frozen Pulse outcome by default. The full log includes both terminal fights when the run wins. These are simulator weights.

```sh
uv run --locked python tempo_play.py Silent 96860031 --folder runs/tempo/tempo
uv run --locked python tempo_play.py Ironclad 96860031 --folder runs/tempo/win --full
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
