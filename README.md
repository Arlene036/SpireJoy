# SpireJoy · Pivot

A solo A10 policy for Ironclad and Silent. Pivot learns to rank card rewards from alternative continuations of the same game. The two characters share one Transformer with separate build and combat towers. The terminal score measures both productive hand replenishment within a turn and repeated contributions from the same physical card across turns, plus complementary resources on one damage path. Human play informs the design. All action labels, terminal measurements and gradients come from simulator trajectories. This is rule-guided RL with no learned preference model.

[Chinese report](spirejoy/PIVOT.md) · [Aggregate results](spirejoy/results/pivot.json) · [Human gameplay audit](spirejoy/PIVOT_VIDEO.md) · [Reward](spirejoy/duet_reward.py) · [Training](spirejoy/pivot_fit.py) · [Evaluation](spirejoy/pivot_report.py)

## Results

**Pivot won 79/128 (61.7%). Its high-score rate was 11/79 (13.9%) among wins and 11/128 (8.6%) among starts.** The goal is to clear the threshold in over 70% of victories and to improve high-score wins per start. The difference in high-scoring wins per start against the matched win-only control was -0.78 [-6.25, +4.69] percentage points with a paired 95% interval.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 95/128 (74.2%) | 25/95 (26.3%) | 25/128 (19.5%) | 52 · 21 | 43 · 4 |
| Matched win | 81/128 (63.3%) | 12/81 (14.8%) | 12/128 (9.4%) | 40 · 8 | 41 · 4 |
| Pivot | 79/128 (61.7%) | 11/79 (13.9%) | 11/128 (8.6%) | 48 · 8 | 31 · 3 |

All policies played the same 64 opening indices per character on v0.111.0. Instinct is the upstream reference. The matched win-only control uses the same starting checkpoint, samples, schedule and continuation policies as Pivot. Each evaluation takes the legal argmax. The paired bootstrap resamples opening indices 5,000 times, keeping both characters and all policies together. It excludes retraining variance. The final 1,000 openings per character remain unused.

The fixed endpoint is the 75th percentile of independent Pulse calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This proxy overlaps with training. The cutoff stays fixed across policies. There is no card-specific bonus, health score, deck-size target or skip incentive. Human enjoyment and learnability remain unmeasured.

The rule policy reaches the fixed high-score threshold in 11 of 79 victories. A higher skip rate alone cannot establish that the policy recognizes a complete build. On 2,054 fixed menus it changed 551 first choices relative to Instinct, with 235 switches to skipping and 98 in the opposite direction. In a separate diagnostic, 279 of 390 pairs that had quality comparisons on multiple paired streams reversed direction at least once. Repeated comparisons share openings. Each extra opening menu has only one continuation per option. This experiment does not support a deployment claim.

## Architecture

Each bracket shows one example token. Matching deck copies may share a token with a count. Inputs include public numbers, card identity, upgrade and enchantment, relics, potions, boss and legal options. The 48 prior slots encode partial static properties. There is no lookahead into hidden draws. All attention is self-attention. Both characters use the same tower for a given decision type. Value projections are training-only.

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
                  raw logit uₐ = wᵀ hₐ + b
                         │
           g × uₐ, one positive scale from all guard menus
                         │
             ┌───────────┴──────────────────────┐
        ranking + KL loss                fold g into (w,b)
         during training                legal argmax at inference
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
3. Use a total of 355 decision states and 1,426 distinct legal choices for ranking. Add 1,056 simulated continuations at existing states, plus 192 for the 48 early menus. The sampler covers infrequently offered types on floors 1–10 with one menu per opening and no card-specific targets. At 71 menus there are two continuation policies and at 24 there are three. Compare every pair within matched random streams. Average the signed differences before deciding a winner. Give 35% of pair weight to win differences and 65% to quality differences among joint wins. The control uses win differences alone.
4. Freeze the towers. Update only the reward-menu head. Each rank-four matrix starts at zero through a zero output factor. Initialize the final linear projection at half the PPO weights. The initial argmax is unchanged. Train 4,352 parameters by minimizing

$$
\mathcal L_{\mathrm{draft}} = \sum_i q_i\log(1+e^{z_{i,-}-z_{i,+}})
+0.35\,\mathbb E_{m\in G}D_{\mathrm{KL}}(\pi_{0,m}\Vert\pi_m).
$$

Compute one positive multiplier per training step. For each menu subtract the legal-action mean before computing the norm. With $U$ the raw logits and $U_0$ the half-scale initialization, $g=\|\operatorname{center}(U_{0,G})\|_F / \|\operatorname{center}(U_G)\|_F$. Use $z=gU$ for both terms and differentiate through $g$. This fixes the global spread on the reference menus. Individual menus can still flatten.

Here $z$ is the deployed score, $q$ is normalized pair weight, and $G$ contains 999 regularization menus. The reference policy uses half-scale logits. Of steps 0–64, retain the lowest training loss at mean total variation at most 0.20 on $G$. Fold both updates and the last multiplier into the weights. 16 of the extra menus are also in the training regularizer. No evaluation labels enter it. Deployment requires one forward pass per decision.

## Reward choices

Picks per reward menu containing the card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. These are descriptive comparisons. The policies encounter different offers.

| Card | Community | Instinct | Matched win | Pivot |
| --- | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 0/36 (0.0%) | 1/42 (2.4%) | 0/43 (0.0%) |
| THRASH | 2213/5572 (39.7%) | 2/17 (11.8%) | 1/15 (6.7%) | 1/16 (6.2%) |
| STOKE | 2782/5602 (49.7%) | 18/18 (100.0%) | 9/13 (69.2%) | 12/16 (75.0%) |
| BLOODLETTING | 7557/13184 (57.3%) | 9/39 (23.1%) | 11/40 (27.5%) | 6/38 (15.8%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/19 (0.0%) | 0/21 (0.0%) | 0/16 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/18 (0.0%) | 0/26 (0.0%) | 0/18 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/16 (0.0%) | 0/20 (0.0%) | 0/16 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 13/15 (86.7%) | 9/18 (50.0%) | 2/13 (15.4%) |
| ACROBATICS | 4977/11060 (45.0%) | 17/35 (48.6%) | 9/37 (24.3%) | 8/30 (26.7%) |
| PREPARED | 12205/32390 (37.7%) | 42/124 (33.9%) | 25/114 (21.9%) | 27/116 (23.3%) |
| ENVENOM | 1372/4886 (28.1%) | 10/18 (55.6%) | 3/15 (20.0%) | 8/16 (50.0%) |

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
uv run --locked --with torch python pivot_extend.py --jobs 5
uv run --locked --with torch python pivot_fit.py
uv run --locked --with torch python pivot_trial.py instinct duet_win duet fixed_win fixed pivot_win pivot --jobs 6
uv run --locked --with torch python pivot_probe.py
uv run --locked --with torch python pivot_choices.py
uv run --locked --with torch python pivot_report.py
uv run --locked --with torch python pivot_review.py
uv run --locked --with torch python -m pytest -q test_duet.py test_pivot.py
```

The local experiment directory contains report.json, drivers.json, choices.html, review.html and four model folders. Use pivot and pivot_win for the matched comparison. The fixed pair isolates the effect of opening coverage.

The data loader checks the collector and branch schedule against [recorded hashes](spirejoy/results/tempo-coverage.json). The reference build is platform dependent. To run a local replication with different binary hashes, set `SPIREJOY_COVERAGE=runs/tempo/coverage.json` in the environment after the coverage audit. Exact sample counts and the starting checkpoint still matter. The review generator checks counts against the specified report before writing `runs/pivot/review.html`.

### Run one game

The launcher checks the simulator, calibration and hashes of all three model views. Keep the views together. The default output includes the training return and the fixed Pulse outcome. Use `--full` for events.

```sh
uv run --locked python pivot_play.py Silent 96895000 --folder runs/pivot/pivot
uv run --locked python pivot_play.py Ironclad 96895000 --folder runs/pivot/pivot --full
```
