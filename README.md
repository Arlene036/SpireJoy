# SpireJoy · Delta

A solo A10 simulator experiment for Ironclad and Silent. A shared Transformer learns combat and deck building together. A deterministic score at the end of the run measures burst, productive cycling and linked output. The last draft layer estimates how much changing an offer helps under a common continuation policy. Human gameplay informs the design only. No human decisions, ratings, card-specific incentives, deck-size target or player HP bonus enter training.

[Report in Chinese](spirejoy/DELTA.md) · [Aggregate results](spirejoy/results/delta.json) · [Gameplay observations](spirejoy/DELTA_VIDEO.md) · [Reward](spirejoy/delta_data.py) · [Joint training](spirejoy/delta_joint.py) · [Draft correction](spirejoy/delta_fit.py) · [Evaluation](spirejoy/delta_report.py)

## Results

**Delta won 94/128 (73.4%). Fixed high scores accounted for 24/94 (25.5%) of wins and 24/128 (18.8%) of starts.** Compared with win-only training, the paired difference per 100 starts was +0.000 [-6.250, +6.250] high-score wins. The goal requires both over 70% high-score wins among victories and more per start than win-only training. This pilot falls short. Enjoyment and teachability are unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 102/128 (79.7%) | 24/102 (23.5%) | 24/128 (18.8%) | 54 · 17 | 48 · 7 |
| Win only | 96/128 (75.0%) | 24/96 (25.0%) | 24/128 (18.8%) | 51 · 18 | 45 · 6 |
| Joint | 95/128 (74.2%) | 25/95 (26.3%) | 25/128 (19.5%) | 49 · 16 | 46 · 9 |
| Delta | 94/128 (73.4%) | 24/94 (25.5%) | 24/128 (18.8%) | 48 · 15 | 46 · 9 |

W and H are wins and high-score wins in 64 fresh development openings per character. All four agents played the same openings using the highest-scoring legal action in v0.111.0. The 95% bootstrap interval resamples 64 opening indices 5,000 times, keeping characters and policies together. It excludes training variance. The 1,000 final openings per character remain held out. Instinct is the upstream reference. Win only uses the win signal in both stages. The comparison of Delta with Win only matches the training stages. Joint is an ablation of the correction within rule-guided training. Joint stops after joint rule-guided PPO. Delta adds the rule-guided draft correction to Joint.

A high score requires a win and Pulse at least the 75th percentile of independent calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This endpoint overlaps with training. The continuous rule return per start was 0.4155 for Win only, 0.4004 for Joint and 0.4062 for Delta.

The correction changed 35 of 2,054 first choices on fixed menus. In a separate panel of 43 unseen menus it changed three. Each of 173 legal options received four complete simulations. We used two new streams on every opening with a disagreement. On one 24-card Silent deck, the probability of skipping exceeded the competing option by 0.009 percentage points after correction. Skipping lost six times. The competing option won four times with high scores. This is one state under a shared continuation policy.

## Architecture

Each bracket denotes a token. Matching deck copies can share a token with a count. Tokens preserve identity, visible numbers, upgrades, enchantments and the existing partial static priors. The actor receives no hidden draw order, trace or future outcome. Each decision uses one tower. The value heads and fork returns are training-only.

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
       Select head     V_W,V_Q                  Combat head      V_W,V_Q
     ┌──────┴─────┐   MSE loss                 256 → 1          MSE loss
 Reward menu   Other build                           │
 Draft head    Build head                      Legal softmax
  256 → 1       256 → 1                              │
     │             │                             Combat PPO
 Legal softmax  Legal softmax
     │             │

 Joint PPO on simulated decisions from both towers
   L = clipped policy loss + 0.5 value MSE − 0.002 entropy

 Draft calibration after PPO only
   [Offer A]  [Offer B]  [Offer C]  [Skip]
       │          │          │          │
     [h₁]       [h₂]       [h₃]       [h₄]    last hidden layer per option
       └──────────┴──────────┴──────────┘
               Center within this menu       paired terminal advantages
                           └──────────────────────────┘
                                 Ridge regression
                               w ← w + gain × b
   At inference the same draft head still produces one logit per option.
```

At each head, combine the option representation, first state token and action-kind embedding with three learned linear maps. Apply SiLU to their sum. The last projection maps the resulting 256 activations to one logit. Reward menus and other build actions use distinct final projections over the same hidden representation. The query, key and value inputs all come from the active token sequence.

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
Q   = 0.5 W (S² + J)
R   = 0.20 W + 0.80 Q
```

E requires evidence of at least two distinct events on the same damage path before the first enemy action of the turn. These are playing an extra draw, automatic play after a discard, spending regenerated energy attributed to a supplier, and exhausting a different card during a play. Count each effective hit once, without retroactive credit. The linkage is an observational proxy. It undercounts delayed and defensive payoffs.

For I, take damage before the first enemy action each turn. Require a same-turn traced input or replenishment. Give the output instance full damage credit and divide supply credit evenly among distinct upstream instances other than the output. Sum by physical instance and turn within a fight. Missing turns contribute zero. The same hit can be seen from two roles, each capped by the damage budget. Hits within one turn cannot establish recurrence. This measure can miss delayed or passive effects.

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. All arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

## Training

1. Collect 1,807 continuations from 307 reward menus across 144 simulated parent runs. Cover all 1,234 legal options. Use one shared policy stream per option on 260 menus and four on 47 menus. Include 128 unforced runs in the PPO pool. Forced actions and repeated prefixes are excluded from PPO.
2. Use 7,680 sampled positions, 6,961 distinct, balanced across heroes and towers. Train both towers for three PPO updates from a shared win-only checkpoint. Mix terminal advantages for victory and quality with weights 0.2 and 0.8, standardize by hero and tower, clip ratios to [0.8, 1.2], add half the weighted value MSE and subtract 0.002 times normalized legal entropy. The control uses only victory.
3. Center each option's return against the menu average in the same stream, then average over streams. Regress this advantage on the centered 256-dimensional activation entering the final draft projection. Weight character and act cells equally, then menus, then options. Use a ridge penalty of trace(XᵀWX)/32. Fold the coefficient into the draft projection with gain at most 1/0.035 and a mean total variation limit of 0.10 on 999 training menus. Observed mean variation was 0.0194 for Delta.
4. Splitting opening indices into four folds for the regression alone gives RMSE 0.15891 versus 0.15861 for zero. The PPO backbone saw this pool. The separate unseen forks test transfer without this overlap. The policy needs no simulations at inference.

## Pick rates

Counts are accepted offers divided by menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The distributions cover different routes. No community counts enter fitting.


| Card | Community | Instinct | Win only | Joint | Delta |
| --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/42 (0.0%) | 0/34 (0.0%) | 0/36 (0.0%) | 0/33 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 1/16 (6.2%) | 2/18 (11.1%) | 2/17 (11.8%) | 2/17 (11.8%) |
| Stoke | 2782/5602 (49.7%) | 15/15 (100.0%) | 21/21 (100.0%) | 20/20 (100.0%) | 19/19 (100.0%) |
| Bloodletting | 7557/13184 (57.3%) | 14/40 (35.0%) | 13/39 (33.3%) | 13/37 (35.1%) | 11/37 (29.7%) |
| Master Planner | 736/4847 (15.2%) | 0/19 (0.0%) | 0/19 (0.0%) | 0/17 (0.0%) | 0/18 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/18 (0.0%) | 0/17 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/14 (0.0%) | 0/16 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 17/21 (81.0%) | 14/18 (77.8%) | 16/20 (80.0%) | 15/19 (78.9%) |
| Acrobatics | 4977/11060 (45.0%) | 18/36 (50.0%) | 15/37 (40.5%) | 17/38 (44.7%) | 15/35 (42.9%) |
| Prepared | 12205/32390 (37.7%) | 41/122 (33.6%) | 48/115 (41.7%) | 50/114 (43.9%) | 49/117 (41.9%) |
| Envenom | 1372/4886 (28.1%) | 18/30 (60.0%) | 12/21 (57.1%) | 11/22 (50.0%) | 9/21 (42.9%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. Generate the [fixed public menus](spirejoy/README.md#run-the-four-update-diagnostic) with `v8_fork.py fork`. The historical reference policies and panels used by the report are built with the [reference commands](https://github.com/Arlene036/SpireJoy/blob/9a54de3f94f3e232167daf4a9c7c47fa58196a36/README.md#reproduction). The training stage requires the matching local simulator, the archived trajectories through `orbit_balance.py` (including the Switch sweeps and Tempo trajectories) and the win-only checkpoint. Preserve the original v9 binary. The observer builds a separate executable. The archive, private weights and local pages are external to this checkout. Hashes depend on the build environment.

```sh
uv run --locked --with torch python delta_joint.py
uv run --locked --with torch python delta_fit.py binary delta joint
uv run --locked python -c 'from horizon_collect import build; build()'
uv run --locked python delta_collect.py --jobs 7
uv run --locked python delta_trial.py instinct binary joint delta --jobs 6
uv run --locked --with torch python delta_views.py choices
uv run --locked --with torch python delta_audit.py
uv run --locked --with torch python delta_forks.py
uv run --locked python delta_confirm.py
uv run --locked python delta_report.py
uv run --locked python delta_views.py review
uv run --locked python -m pytest -q test_delta.py
```

### Run one game

Use all three policy views from the same directory with the matching simulator. Add `--full` for the event log.

```sh
uv run --locked python delta_views.py play Silent 96897000 --folder runs/delta/delta
uv run --locked python delta_views.py play Ironclad 96897000 --folder runs/delta/joint
```
