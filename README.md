# SpireJoy · Duet

A solo A10 policy for Ironclad and Silent. Duet learns to rank card rewards from alternative continuations of the same game. The two characters share one Transformer with separate build and combat towers. The terminal score measures both productive hand replenishment within a turn and repeated contributions from the same physical card across turns, plus complementary resources on one damage path. Human play informs the design. Training uses only simulator trajectories. This is rule-guided RL with no learned preference model.

[Chinese report](spirejoy/DUET.md) · [Aggregate results](spirejoy/results/duet.json) · [Human gameplay audit](spirejoy/DUET_VIDEO.md) · [Reward](spirejoy/duet_reward.py) · [Training](spirejoy/duet_fit.py) · [Evaluation](spirejoy/duet_report.py)

## Results

**Duet won 100/128 (78.1%). Its high-score rate was 27/100 (27.0%) among wins and 27/128 (21.1%) among starts.** The target is above 70% of wins. The difference in high-scoring wins per start against the matched win-only control was +9.38 [+0.78, +17.19] percentage points with a paired 95% interval.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 104/128 (81.2%) | 26/104 (25.0%) | 26/128 (20.3%) | 58 · 17 | 46 · 9 |
| Matched win | 77/128 (60.2%) | 15/77 (19.5%) | 15/128 (11.7%) | 42 · 9 | 35 · 6 |
| Duet | 100/128 (78.1%) | 27/100 (27.0%) | 27/128 (21.1%) | 57 · 15 | 43 · 12 |

All policies played the same 64 opening indices per character on v0.111.0. Instinct is the upstream reference. The matched win-only control uses the same starting checkpoint, samples, schedule and continuation policies as Duet. Each evaluation takes the legal argmax. The paired bootstrap resamples opening indices 5,000 times, keeping both characters and all policies together. It excludes retraining variance. The final 1,000 openings per character remain unused.

The fixed endpoint is the 75th percentile of independent Pulse calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This proxy overlaps with training. The new term cannot change the cutoff. Human enjoyment and learnability remain unmeasured.

The matched win-only arm fell to 77 wins while Instinct won 104. Compared with Instinct, Duet gained just one high-scoring win in 128 starts, a change of +0.78 percentage points with a paired 95% interval of [−7.81, +10.16]. The large difference against the matched arm is sensitive to the choice of control.

Duet won 57/64 Ironclad and 43/64 Silent runs. The mean deck sizes among wins were 33.2 and 34.9. The model took Master Planner in 0/18 reward menus and Corrosive Wave in 0/29. It used neither in the final fights of the two victories where one of these cards was in its deck. One of those runs cleared the fixed score threshold. The proxy can reward a strong alternative even when a distinctive component sits unused.

On 2,054 fixed menus the two training arms disagreed 13 times before draft ranking and 680 times afterward. Ranking changed 170 choices for Duet and 713 for the control. Most of the difference came from the control. A single positive rescaling of the initial within-menu logits explained 90.4% of centered output variance for Ironclad and 89.4% for Silent. On 87 archived menus, ranking changed four Duet decisions. Across four matched continuations for each change there were 5 gains and 11 losses in terminal utility. These diagnostics offer little evidence of better build planning. Each of Master Planner, Corrosive Wave and Juggling appeared on just three training menus. Juggling won all 12 continuations across those menus and never had the highest mean terminal return. Several continuations from one opening provide limited evidence about other builds.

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

 Stage 2 · Reward menu only, towers frozen

  [contextual offer a]          [contextual run]        [action kind a]
           │                            │                      │
    Wₒ + Bₒ Aₒ                   Wₛ + Bₛ Aₛ                  Wₖ
    rank 4 update                 rank 4 update           frozen map
           └────────────────────────── add ────────────────────┘
                                        │
                          SiLU → [256 features]
                                        │
                       wᵀ hₐ + b → one logit zₐ
                         │                     │
              matched ranking + KL       legal argmax
                   training               deployment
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
Eᵢ  = sqrt(effective damage on multi-resource paths / total enemy HP loss)
E   = 0.65 max(E₁, E₂) + 0.35 min(E₁, E₂)
J   = W × (2 max(S, C) + I + E) / 4
R   = 0.20 W + 0.80 J
```

E requires evidence of at least two distinct events on the same damage path before the first enemy action of the turn. These are playing an extra draw, automatic play after a discard, spending regenerated energy attributed to a supplier, and exhausting a different card during a play. Count each effective hit once, without retroactive credit. The linkage is an observational proxy. It undercounts delayed and defensive payoffs.

For I, take damage before the first enemy action each turn. Require a same-turn traced input or replenishment. Give the output instance full damage credit and divide supply credit evenly among distinct upstream instances other than the output. Sum by physical instance and turn within a fight. Missing turns contribute zero. The same hit can be seen from two roles, each capped by the damage budget. Hits within one turn cannot establish recurrence. This measure can miss delayed or passive effects.

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. All arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

## Training

1. Explore all 1,234 legal choices at 307 menus. A rollout policy produces 1,807 continuations. Draw 7,680 decision positions (6,961 distinct) from these continuations and 128 natural runs, balanced by hero, tower and source. Omit the forced choice and repeated prefixes. [Additional coverage](spirejoy/orbit_balance.py) counts anonymous option types within each act.
2. Update 5,908,231 parameters in three joint PPO steps. Clip probability ratios to [0.8, 1.2]. Add 0.5 times the weighted mean squared value loss and subtract 0.002 times normalized entropy. Both towers use win and quality weights of 0.20 and 0.80. The control uses 1 and 0.
3. Add 1,056 simulated continuations for ranking only. At 71 menus there are two continuation policies and at 24 there are three. Compare every pair within matched random streams. Average the signed differences before deciding a winner. Give 35% of pair weight to win differences and 65% to quality differences among joint wins. The control uses win differences alone.
4. Freeze the towers. Update only the reward-menu head. Each rank-four matrix starts at zero through a zero output factor. Initialize the final linear projection at half the PPO weights. The initial argmax is unchanged. Train 4,352 parameters by minimizing

$$
\mathcal L_{\mathrm{draft}} = \sum_i q_i\log(1+e^{z_{i,-}-z_{i,+}})
+0.35\,\mathbb E_{m\in G}D_{\mathrm{KL}}(\pi_{0,m}\Vert\pi_m).
$$

Here $z$ is the deployed score, $q$ is normalized pair weight, and $G$ contains 999 regularization menus. The reference policy uses half-scale logits. Of steps 0–64, retain the lowest training loss at mean total variation at most 0.20 on $G$. Fold each low-rank update into its linear map before exporting. Deployment requires one forward pass per decision.

## Reward choices

Picks per reward menu containing the card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. These are descriptive comparisons. The policies encounter different offers.

| Card | Community | Instinct | Matched win | Duet |
| --- | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 1/34 (2.9%) | 1/41 (2.4%) | 1/28 (3.6%) |
| THRASH | 2213/5572 (39.7%) | 1/20 (5.0%) | 2/19 (10.5%) | 1/18 (5.6%) |
| STOKE | 2782/5602 (49.7%) | 16/20 (80.0%) | 23/26 (88.5%) | 15/20 (75.0%) |
| BLOODLETTING | 7557/13184 (57.3%) | 12/48 (25.0%) | 9/42 (21.4%) | 11/42 (26.2%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/22 (0.0%) | 0/16 (0.0%) | 0/18 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/34 (0.0%) | 0/23 (0.0%) | 0/29 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/20 (0.0%) | 3/19 (15.8%) | 0/19 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 15/23 (65.2%) | 12/17 (70.6%) | 17/23 (73.9%) |
| ACROBATICS | 4977/11060 (45.0%) | 11/30 (36.7%) | 9/28 (32.1%) | 13/32 (40.6%) |
| PREPARED | 12205/32390 (37.7%) | 34/100 (34.0%) | 15/92 (16.3%) | 29/93 (31.2%) |
| ENVENOM | 1372/4886 (28.1%) | 11/25 (44.0%) | 9/24 (37.5%) | 13/28 (46.4%) |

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
uv run --locked --with torch python orbit_balance.py --jobs 3
uv run --locked --with torch python duet_data.py --jobs 4
uv run --locked --with torch python duet_joint.py
uv run --locked --with torch python duet_fit.py
uv run --locked --with torch python duet_trial.py instinct orbit_win orbit rules_build rules_combat duet_win duet --jobs 7
uv run --locked --with torch python duet_probe.py
uv run --locked --with torch python duet_holdout.py
uv run --locked --with torch python duet_margin.py
uv run --locked --with torch python duet_report.py
uv run --locked --with torch python duet_review.py
uv run --locked --with torch python -m pytest -q test_duet.py
```

Local outputs include `runs/duet/report.json`, `drivers.json`, `review.html` and both model folders. The previous four-arm control audit requires the exact archived exports and [reference panel](spirejoy/results/orbit-cross.json). Do not pool policies whose hashes differ.

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/duet/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python duet_play.py Silent 96894000 --folder runs/duet/duet
uv run --locked python duet_play.py Ironclad 96894000 --folder runs/duet/duet --full
```
