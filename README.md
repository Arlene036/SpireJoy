# SpireJoy · Axis

Axis is an experimental Transformer policy for Ironclad and Silent, solo A10. Both towers use one terminal return. This checkpoint reuses the independently optimized combat block and refits the build block without auxiliary ranking. A hand-written rule rewards wins with burst damage, productive resource chains and reuse of physical cards. Human gameplay inspired the hypotheses. No player actions, ratings, comments or named-card preferences enter training.

[中文报告](spirejoy/AXIS.md) · [Player video evidence](spirejoy/AXIS_VIDEO.md) · [Results](spirejoy/results/axis.json) · [Terminal return](spirejoy/loom_reward.py) · [Optimizer](spirejoy/axis_fit.py) · [Local usage](spirejoy/AXIS_USAGE.md)

## Results

Axis won **105/128 (82.0%)**. High scores accounted for **18/105 (17.1%)** of wins and **18/128 (14.1%)** of starts. The 70% target was missed. Human enjoyment and learning after instruction remain unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 99/128 (77.3%) | 24/99 (24.2%) | 24/128 (18.8%) | 54 · 15 | 45 · 9 |
| Win only | 95/128 (74.2%) | 16/95 (16.8%) | 16/128 (12.5%) | 49 · 10 | 46 · 6 |
| Axis | 105/128 (82.0%) | 18/105 (17.1%) | 18/128 (14.1%) | 51 · 9 | 54 · 9 |

W and H are wins and high-scoring wins. Both arms use the same data and initialization and select their highest-scoring legal option. The reference is Instinct. Each character has 64 matched A10 development openings in simulator v0.111.0. The panel was reused in development. The final 1,000 openings per character remain held out. The fixed thresholds are 0.7694 for Ironclad and 0.7559 for Silent, the 75th percentiles of independent calibration wins. These proxies overlap the training return.

Relative to Win only, the difference in win rate was +7.812 [+1.562, +14.082] percentage points. The difference in high scores per win was +0.301 [-5.401, +6.142] points and per start +1.562 [-2.344, +5.469] points. Relative to Instinct, high scores per start changed by -4.688 [-11.719, +1.562] points. Intervals use 5,000 paired bootstrap draws over openings, keeping characters together. Training variance is excluded.

## Architecture

Brackets show individual public tokens. The encoder includes card identity, upgrade, enchantment, visible numbers and partial structured priors. Equivalent copies can share a count. It has no access to future draws or branch outcomes. Characters share parameters. Each decision uses one tower.

```text
PUBLIC TOKENS    one bracket = one token

Build    [run] [boss] [deck A ×2] [deck B+] [relic] [potion] [map] ...
         [offer A] [offer B+] [offer C] [skip]
Combat   [run] [player] [enemy] [power] [hand A] [hand B] [pile C] ...
         [play A → enemy] [play B] [end turn]

                  ID, category and section embeddings
                      + numeric features per token
               (210 fields + 48 prior slots → 512 → SiLU → 256)
                                   │
                       [x₀] [x₁] ... [xₙ]      width 256
                                   │
             ┌────── Frozen shared Transformer × 3 ───────┐
             │ U = RMSNorm(X)                             │
             │ Q = U Wq          K = U Wk       V = U Wv  │
             │ Y = X + SelfAttention(Q,K,V)   4 × 64      │
             │ Z = Y + SwiGLU(RMSNorm(Y))  256 → 704 → 256│
             └─────────────────────┬──────────────────────┘
                            Decision type
                    ┌──────────────┴──────────────┐
               BUILD TOWER                    COMBAT TOWER
        Trainable block 4B + norm         Trainable block 4C + norm
            [option] [state]                [option] [state]
                   + [kind]                        + [kind]
                     │                               │
               Trainable fusion                Trainable fusion
                 SiLU → 256                      SiLU → 256
              ┌──────┴────────┐                      │
         Card rewards   Other build                Combat
           w_draft        w_build                 w_combat
           256 → 1        256 → 1                 256 → 1
              │               │                      │
              └───────────────┴──────────────────────┘
              One scalar per legal option in the active head
                Training: sample from softmax(logits / T)
                Evaluation: highest legal logit

            ONE PAYOUT AFTER THE LAST DECISION OF THE RUN
                   W (control)    or    R (Axis)
                                │
        Training only: subtract a state baseline fit on other openings
                                │
                 Clipped PPO · no auxiliary pairwise loss
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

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
Vᵢ  = sqrt(effective damage on productive replay paths / total enemy HP loss)
V   = 0.65 max(V₁, V₂) + 0.35 min(V₁, V₂)
R   = W × (0.04 + 0.96 × (0.80 Q³ + 0.20 V))
```

V follows the same physical card on two damage paths within a turn. After the first path inflicts damage, the card must be drawn again through an extra draw and played again. It may supply resources or directly attack. Only damage downstream of the second play counts, once per hit, before the first enemy action. A fresh duplicate or one multi-hit play cannot qualify alone. This is deliberately narrow. The exponent and weights are design choices, without player calibration.

E requires evidence of at least two distinct events on the same damage path before the first enemy action of the turn. These are playing an extra draw, automatic play after a discard, spending regenerated energy attributed to a supplier, and exhausting a different card during a play. Count each effective hit once, without retroactive credit. The linkage is an observational proxy. It undercounts delayed and defensive payoffs.

For I, take damage before the first enemy action each turn. Require a same-turn traced input or replenishment. Give the output instance full damage credit and divide supply credit evenly among distinct upstream instances other than the output. Sum by physical instance and turn within a fight. Missing turns contribute zero. The same hit can be seen from two roles, each capped by the damage budget. Hits within one turn cannot establish recurrence. This measure can miss delayed or passive effects.

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. Both trained arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

## Training

The [data builder](spirejoy/loom_data.py) uses 192 sampled complete episodes and 232 full continuations from 29 menus. Among the first 21 training opening indices, rotate the target act and use its first menu containing any option below 3% behavior probability. Try every legal option on two matched policy streams, including skip when legal. Recompute all later decisions. The repeated prefix and forced action never enter PPO. The original natural choice still contributes once. Conditional on the selected intervention, subsequent actions come from the same sampled behavior policy as the main trajectory.

Card reward menus use temperature 2.5. An independent draw switches each combat decision to temperature 5 with probability 1/128. Otherwise the temperature is 1. The [training data](spirejoy/span_data.py) include every nontrivial reward menu, a 1/4 sample of other build decisions and every combat decision with multiple legal action classes. There are 6,128 draft, 4,088 other build and 218,173 combat decisions. Every selected state keeps the entire legal set. We reproduced all sampled decisions from the logged random streams. The maximum absolute logit reconstruction error over 228,389 training rows was below 0.00038.

The following equation uses the actual sampling temperature. For each character and route, a four-fold ridge baseline is fit on other openings using the original state embedding. All siblings stay in the same fold. Divide residuals by their root mean square. Each route gives equal weight to both characters, then 70% to natural rows and 30% to continuations within each character.

```text
y    = W for Win only, R for Axis
A    = (y − predicted y) / RMS(y − predicted y)
p    = softmax(logits / temperature)
r    = p(action) / p_old(action)
G    = min(r A, clip(r, 0.8, 1.2) A)
L    = sum over routes m E[−G + b KL(p_old || p)]
m    = (0.55, 0.20, 0.25)  for draft, other build, combat
b    = (0.025, 0.10, 0.20)
```

The objective above contains no auxiliary ranking. Three full-batch Adam steps optimize each independent parameter group. With the shared trunk frozen, the last combat block receives no gradients from reward menus. The implementation restores the matching combat weights and replays the build update against a reference before refitting. The maximum replay discrepancy was zero in each arm. Exported combat files match their source hashes. The KL limits for draft, other build and combat are 0.045, 0.005 and 0.0015.

## Behavioral checks

Axis and Win only disagree on 18 of 2,054 identical public menus. The difference from Instinct is 78. This limited movement gives little evidence for a new drafting strategy. In 10 Axis wins a physical card contributed twice to damage in a turn after a redraw. The [video observations](spirejoy/AXIS_VIDEO.md) motivated a separate test of repeated interactions.

| Policy | Eligible wins with repeat | Excluding generated | Same run | Across runs | Same excl. | Across excl. |
| --- | --- | --- | --- | --- | --- | --- |
| Ironclad · Instinct | 4/29 (13.8%) | 2/29 (6.9%) | 5/58 (8.6%) | 47/1624 (2.9%) | 3/58 (5.2%) | 29/1624 (1.8%) |
| Ironclad · Win only | 3/26 (11.5%) | 2/26 (7.7%) | 3/52 (5.8%) | 13/1300 (1.0%) | 2/52 (3.8%) | 10/1300 (0.8%) |
| Ironclad · Axis | 4/28 (14.3%) | 2/28 (7.1%) | 5/56 (8.9%) | 18/1512 (1.2%) | 3/56 (5.4%) | 13/1512 (0.9%) |
| Silent · Instinct | 20/23 (87.0%) | 7/23 (30.4%) | 32/46 (69.6%) | 583/1012 (57.6%) | 7/46 (15.2%) | 44/1012 (4.3%) |
| Silent · Win only | 18/23 (78.3%) | 2/23 (8.7%) | 29/46 (63.0%) | 543/1012 (53.7%) | 3/46 (6.5%) | 31/1012 (3.1%) |
| Silent · Axis | 24/30 (80.0%) | 2/30 (6.7%) | 42/60 (70.0%) | 938/1740 (53.9%) | 2/60 (3.3%) | 50/1740 (2.9%) |

The first two fractions are conditional on a win in which damage resumes on the same target after a recorded drop to zero. A repeated directed resource link must contribute to actual damage on both sides. The next columns compare adjacent segments within a run with all other-run matches on character, policy, encounter, segment count and position. The final two columns exclude links with either endpoint generated in combat. Cross-run pairs share observations. Generated cards may be central to a strategy, so both versions are diagnostics only. See [implementation](spirejoy/axis_probe.py). In Silent runs the within-run overlap was 70.0% against 53.9% across runs. Excluding generated endpoints reduced the rates to 3.3% and 2.9%. This metric alone cannot identify an intentional build.

## Pick rates

Counts are accepted offers divided by reward menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The populations and routes differ.

| Card | Community | Instinct | Win only | Axis |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/40 (0.0%) | 0/43 (0.0%) | 0/48 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 3/18 (16.7%) | 3/16 (18.8%) | 4/18 (22.2%) |
| Stoke | 2782/5602 (49.7%) | 16/17 (94.1%) | 17/18 (94.4%) | 13/16 (81.2%) |
| Bloodletting | 7557/13184 (57.3%) | 9/38 (23.7%) | 7/37 (18.9%) | 7/38 (18.4%) |
| Master Planner | 736/4847 (15.2%) | 0/21 (0.0%) | 0/24 (0.0%) | 0/24 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/21 (0.0%) | 0/18 (0.0%) | 0/18 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/18 (0.0%) | 0/17 (0.0%) | 0/17 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 16/22 (72.7%) | 17/23 (73.9%) | 15/21 (71.4%) |
| Acrobatics | 4977/11060 (45.0%) | 17/37 (45.9%) | 16/33 (48.5%) | 18/37 (48.6%) |
| Prepared | 12205/32390 (37.7%) | 41/114 (36.0%) | 47/112 (42.0%) | 45/104 (43.3%) |
| Envenom | 1372/4886 (28.1%) | 8/19 (42.1%) | 5/19 (26.3%) | 6/15 (40.0%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. This research checkout requires the [pinned reference environment, cached trajectories, checkpoints and evaluation controls](https://github.com/Arlene036/SpireJoy/blob/f59a639460f5d6ee83a0362094a22cd6f6f31c3d/README.md#reproduction). Use the same local simulator build. Input hashes depend on the environment. The raw archives, local review pages, game files and weights stay outside Git.

```sh
uv run --locked --with torch python axis_fit.py
for arm in axis binary; do
    uv run --locked python axis_trial.py "$arm" --jobs 8
done
uv run --locked --with torch python axis_views.py choices
uv run --locked python axis_views.py report
uv run --locked python axis_views.py review
uv run --locked --with torch python -m pytest -q test_axis.py test_span.py test_loom.py
cp runs/axis/report.json results/axis.json
uv run --locked python axis_views.py package
uv run --locked python axis_views.py play Silent 97030000 --folder runs/axis/axis
```

The local package contains three inference files per arm and two offline review pages. Packaging checks six weight hashes and replays four wins from extracted files.
