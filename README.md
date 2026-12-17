# SpireJoy · Span

Span is an experimental Transformer policy for Ironclad and Silent, solo A10. Both the build tower and the combat tower learn from the same end-of-run return. A hand-written rule rewards wins with burst damage, productive resource chains and reuse of physical cards. Human gameplay inspired the hypotheses. No player actions, ratings, comments or named-card preferences enter training.

[中文报告](spirejoy/SPAN.md) · [Player video evidence](spirejoy/SPAN_VIDEO.md) · [Results](spirejoy/results/span.json) · [Terminal return](spirejoy/loom_reward.py) · [Optimizer](spirejoy/span_fit.py) · [Local usage](spirejoy/SPAN_USAGE.md)

## Results

Span won **99/128 (77.3%)**. High scores accounted for **22/99 (22.2%)** of wins and **22/128 (17.2%)** of starts. The 70% target was missed. Human enjoyment and learning after instruction remain unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 99/128 (77.3%) | 24/99 (24.2%) | 24/128 (18.8%) | 54 · 15 | 45 · 9 |
| Win only | 92/128 (71.9%) | 15/92 (16.3%) | 15/128 (11.7%) | 50 · 10 | 42 · 5 |
| Span | 99/128 (77.3%) | 22/99 (22.2%) | 22/128 (17.2%) | 52 · 12 | 47 · 10 |

W and H are wins and high-scoring wins. All agents used their highest-scoring legal action on the same 64 development openings per character with simulator v0.111.0. These openings have been used for development before. Instinct is the upstream reference. Both training arms start from one win-only checkpoint. A win qualifies at the fixed 75th percentile of independent calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. The score overlaps the training objective.

Relative to Win only, the estimated change in wins was +5.469 [-1.562, +12.500] percentage points, high scores per win +5.918 [-2.101, +14.022] points and high scores per start +5.469 [-0.781, +11.719] points. Relative to Instinct, high scores per start changed by -1.562 [-8.594, +5.469] points. Intervals are the 2.5th and 97.5th percentiles of 5,000 paired bootstrap draws over opening indices with both characters kept together. They exclude training variance. The final 1,000 openings per character remain held out.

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
                   W (control)    or    R (Span)
                                │
        Training only: subtract a state baseline fit on other openings
                                │
              Clipped PPO + same-state ranking update both towers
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
y    = W for Win only, R for Span
A    = (y − predicted y) / RMS(y − predicted y)
p    = softmax(logits / temperature)
r    = p(action) / p_old(action)
G    = min(r A, clip(r, 0.8, 1.2) A)
L    = sum over routes m E[−G + b KL(p_old || p)] + 0.04 L_pair
m    = (0.55, 0.20, 0.25)  for draft, other build, combat
b    = (0.025, 0.10, 0.20)
```

For each pair of legal options, use the sign shared by both continuation differences. Ignore ties and reversals. Weight the logistic loss on the temperature-scaled score gap by the smaller absolute difference, normalized across all pairs. The win-only arm compares wins, the rule arm compares terminal returns. Three full-batch Adam steps update both towers. KL limits of 0.045, 0.005 and 0.0015 bound the changes on training rows.

## Behavioral checks

On 2,054 identical public draft menus Span changed 56 first choices against Win only, 31 against initialization and 64 against Instinct. In 9 wins a physical card contributed twice to same-turn damage after an extra draw. In 14 wins an ordered pair of non-generated cards was linked to damage in both final bosses and at least once in the preceding three fights. This evidence is insufficient to establish planning.

[Late damage](spirejoy/span_latency.py) measures enemy HP loss after the last finished play in a turn. In Silent wins this accounts for 21.6% on average. [Replaying selected fights](spirejoy/span_trace.py) can detect repeated numerical matches between status amounts and subsequent damage. Causation remains unresolved. Neither check changes the score.

### Replication on training openings

Two fresh policy streams reproduced both signs for only 15 of 45 [training preferences](spirejoy/span_replicate.py) across 29 menus. With those same new streams, [switching both towers after each forced choice](spirejoy/span_shift.py) produced 122 wins and 34 high scores for Span versus 115 wins and 37 high scores for the training initialization. Each side had 232 continuations clustered within 20 opening indices. The estimated change in high scores per continuation was −1.29 percentage points with a 95% interval of [−5.56, +2.82]. These measurements remain separate from autonomous development results.

## Pick rates

Counts are accepted offers divided by reward menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The populations and routes differ.

| Card | Community | Instinct | Win only | Span |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/40 (0.0%) | 0/42 (0.0%) | 0/39 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 3/18 (16.7%) | 2/16 (12.5%) | 4/16 (25.0%) |
| Stoke | 2782/5602 (49.7%) | 16/17 (94.1%) | 15/17 (88.2%) | 17/18 (94.4%) |
| Bloodletting | 7557/13184 (57.3%) | 9/38 (23.7%) | 6/39 (15.4%) | 7/38 (18.4%) |
| Master Planner | 736/4847 (15.2%) | 0/21 (0.0%) | 0/25 (0.0%) | 0/22 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/21 (0.0%) | 0/18 (0.0%) | 0/21 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/18 (0.0%) | 0/16 (0.0%) | 0/17 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 16/22 (72.7%) | 18/24 (75.0%) | 19/25 (76.0%) |
| Acrobatics | 4977/11060 (45.0%) | 17/37 (45.9%) | 16/32 (50.0%) | 17/36 (47.2%) |
| Prepared | 12205/32390 (37.7%) | 41/114 (36.0%) | 48/108 (44.4%) | 46/104 (44.2%) |
| Envenom | 1372/4886 (28.1%) | 8/19 (42.1%) | 4/16 (25.0%) | 7/22 (31.8%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. Generate the [fixed public menus](spirejoy/README.md#run-the-four-update-diagnostic) with `v8_fork.py fork`. The historical reference policies and panels used by the report are built with the [reference commands](https://github.com/Arlene036/SpireJoy/blob/9a54de3f94f3e232167daf4a9c7c47fa58196a36/README.md#reproduction). The training stage requires the matching local simulator, the archived trajectories through `orbit_balance.py` (including the Switch sweeps and Tempo trajectories) and the win-only checkpoint. Preserve the original v9 binary. The observer builds a separate executable. The archive, private weights and local pages are external to this checkout. Hashes depend on the build environment.

```sh
uv run --locked python -c 'from horizon_collect import build; build()'
uv run --locked python prism_collect.py --build --jobs 3
uv run --locked --with torch python prism_cache.py
uv run --locked python prism_forks.py --build --start 0 --stop 3
for i in $(seq 3 6 87); do
    uv run --locked python prism_forks.py --start "$i" --stop $((i+6))
done
uv run --locked python prism_forks.py --start 93 --stop 96
uv run --locked --with torch python loom_cache.py
uv run --locked --with torch python loom_fit.py
uv run --locked python loom_trial.py instinct loom binary --jobs 6
uv run --locked --with torch python loom_views.py choices
uv run --locked --with torch python loom_rank.py
uv run --locked --with torch python loom_support.py
uv run --locked python stride_expand.py --build --parallel 2 --jobs 2 $(seq 0 47)
uv run --locked python loom_exposure.py
uv run --locked python loom_views.py report
uv run --locked --with torch python loom_full.py
uv run --locked --with torch python span_fit.py
for arm in span binary; do
    uv run --locked python span_trial.py "$arm" --jobs 6
done
for arm in span binary sampled_rule sampled_win instinct; do
    uv run --locked python span_trace.py "$arm" --jobs 3
done
uv run --locked --with torch python span_audit.py ranks
uv run --locked python span_audit.py exposure
uv run --locked python span_switch.py
uv run --locked --with torch python span_views.py choices
uv run --locked python span_views.py report
uv run --locked python span_views.py review
uv run --locked python span_confirm.py --build --jobs 3
uv run --locked python span_replicate.py fit
uv run --locked python span_refork.py --jobs 3
uv run --locked python span_shift.py
uv run --locked python span_views.py supplement
uv run --locked --with torch python -m pytest -q test_span.py test_loom.py
cp runs/span/report.json results/span.json
uv run --locked python span_views.py package
uv run --locked python span_views.py play Silent 97030000 --folder runs/span/span
```

The supplemental comparison uses only the first 29 menus. The remaining confirmation streams are for further analysis. The reference cache and sampled controls must match the recorded hashes. Regenerating a historical report in place can overwrite the reference. The local package contains three inference files per arm, two offline review pages and the aggregate report. Packaging checks six weight hashes and replays four wins from extracted files. The simulator, game files, local pages and weights stay outside Git.
