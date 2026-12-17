# SpireJoy · Loom

Loom is an experimental Transformer policy for Ironclad and Silent, solo A10. Both the build tower and the combat tower learn from the same end-of-run return. A hand-written rule rewards wins with burst damage, productive resource chains and reuse of physical cards. Human gameplay inspired the hypotheses. No player actions, ratings, comments or named-card preferences enter training.

[中文报告](spirejoy/LOOM.md) · [Player video evidence](spirejoy/LOOM_VIDEO.md) · [Results](spirejoy/results/loom.json) · [Terminal return](spirejoy/loom_reward.py) · [Optimizer](spirejoy/loom_fit.py) · [Local usage](spirejoy/LOOM_USAGE.md)

## Results

Loom won **101/128 (78.9%)**. High scores accounted for **25/101 (24.8%)** of wins and **25/128 (19.5%)** of starts. The goal requires more than 70% high scores among wins and more high scores per start than Win only. This pilot falls short. Human enjoyment and learnability remain unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 99/128 (77.3%) | 24/99 (24.2%) | 24/128 (18.8%) | 54 · 15 | 45 · 9 |
| Win only | 96/128 (75.0%) | 14/96 (14.6%) | 14/128 (10.9%) | 50 · 8 | 46 · 6 |
| Loom | 101/128 (78.9%) | 25/101 (24.8%) | 25/128 (19.5%) | 53 · 16 | 48 · 9 |

W and H count wins and high-score wins. All three policies took the highest scoring legal action on the same 64 fresh development openings per character in v0.111.0. Instinct is the upstream reference. The two training arms start from the same win-only checkpoint. A win qualifies at the frozen 75th percentile of independent calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. The score overlaps the training objective.

Relative to Win only, Loom changed wins by +3.906 [-1.562, +10.156] percentage points, high scores per win by +10.169 [+2.323, +18.148] points and high scores per start by +8.594 [+2.344, +14.844] points. Intervals are the 2.5th and 97.5th percentiles across 5,000 paired bootstrap draws of opening indices, grouping both characters together. They exclude training variance. Relative to Instinct, the high-score rate per start changed by +0.78 points [−5.47, +7.03]. Only nine wins in each trained arm had a productive same-turn replay. Instinct had thirteen. The final 1,000 starts per character remain held out.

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
                   W (control)    or    R (Loom)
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

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. All arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

## Training

The [data builder](spirejoy/loom_data.py) uses 192 sampled complete episodes and 232 full continuations from 29 menus. Among the first 21 training opening indices, rotate the target act and use its first menu containing any option below 3% behavior probability. Try every legal option on two matched policy streams, including skip when legal. Recompute all later decisions. The repeated prefix and forced action never enter PPO. The original natural choice still contributes once. Conditional on the selected intervention, subsequent actions come from the same sampled behavior policy as the main trajectory.

Card reward menus use temperature 2.5. An independent draw switches each combat decision to temperature 5 with probability 1/128. Otherwise the temperature is 1. The cache keeps all nontrivial reward menus and samples 1/4 of other build decisions and 1/16 of combat decisions, independently of content and outcome. Every selected state keeps the entire legal set. We reproduced all sampled decisions from the logged random streams. The maximum absolute logit reconstruction error over 23,788 training rows was below 0.00014.

The following equation uses the actual sampling temperature. For each character and route, a four-fold ridge baseline is fit on other openings using the original state embedding. All siblings stay in the same fold. Divide residuals by their root mean square. Each route gives equal weight to both characters, then 70% to natural rows and 30% to continuations within each character.

```text
y    = W for Win only, R for Loom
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

Loom changed 56 of 2,054 top choices versus Win only and 31 versus initialization on fixed menus. It never selected Master Planner or Corrosive Wave as the highest-scoring action there. Only one sampled play of each entered the combat batch. A separate [coverage audit](spirejoy/loom_support.py) reports legal actions and sampled plays. [Short forced continuations](spirejoy/loom_exposure.py) are diagnostics only.

In all 48 Silent wins, at least one ordered pair on a damage path appeared in both final bosses and in at least one of the three preceding fights. Excluding links where either endpoint was created in combat reduced this count to 10. The narrower test still measures association. It cannot establish that the policy planned a build. See the [event audit](spirejoy/loom_probe.py).

## Pick rates

Counts are accepted offers divided by reward menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The populations and routes differ.

| Card | Community | Instinct | Win only | Loom |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/40 (0.0%) | 0/42 (0.0%) | 0/40 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 3/18 (16.7%) | 2/15 (13.3%) | 4/16 (25.0%) |
| Stoke | 2782/5602 (49.7%) | 16/17 (94.1%) | 15/16 (93.8%) | 17/18 (94.4%) |
| Bloodletting | 7557/13184 (57.3%) | 9/38 (23.7%) | 6/39 (15.4%) | 8/38 (21.1%) |
| Master Planner | 736/4847 (15.2%) | 0/21 (0.0%) | 0/23 (0.0%) | 0/20 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/21 (0.0%) | 0/18 (0.0%) | 0/21 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/18 (0.0%) | 0/15 (0.0%) | 0/17 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 16/22 (72.7%) | 17/23 (73.9%) | 20/26 (76.9%) |
| Acrobatics | 4977/11060 (45.0%) | 17/37 (45.9%) | 16/32 (50.0%) | 17/36 (47.2%) |
| Prepared | 12205/32390 (37.7%) | 41/114 (36.0%) | 46/107 (43.0%) | 44/103 (42.7%) |
| Envenom | 1372/4886 (28.1%) | 8/19 (42.1%) | 4/17 (23.5%) | 7/22 (31.8%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. Generate the [fixed public menus](spirejoy/README.md#run-the-four-update-diagnostic) with `v8_fork.py fork`. The historical reference policies and panels used by the report are built with the [reference commands](https://github.com/Arlene036/SpireJoy/blob/9a54de3f94f3e232167daf4a9c7c47fa58196a36/README.md#reproduction). The training stage requires the matching local simulator, the archived trajectories through `orbit_balance.py` (including the Switch sweeps and Tempo trajectories) and the win-only checkpoint. Preserve the original v9 binary. The observer builds a separate executable. The archive, private weights and local pages are external to this checkout. Hashes depend on the build environment.

```sh
uv run --locked python -c 'from horizon_collect import build; build()'
uv run --locked python prism_collect.py --build --jobs 3
uv run --locked --with torch python prism_cache.py
uv run --locked python prism_forks.py --build --start 0 --stop 3
for i in 3 9 15 21 27 33; do
    uv run --locked python prism_forks.py --start "$i" --stop $((i+6))
done
uv run --locked --with torch python loom_cache.py
uv run --locked --with torch python loom_fit.py
uv run --locked python loom_trial.py instinct loom binary --jobs 6
uv run --locked --with torch python loom_views.py choices
uv run --locked --with torch python loom_rank.py
uv run --locked --with torch python loom_support.py
uv run --locked python stride_expand.py --build --parallel 2 --jobs 2 $(seq 0 23)
uv run --locked python loom_exposure.py
uv run --locked python loom_views.py report
uv run --locked python loom_views.py review
uv run --locked --with torch python -m pytest -q test_loom.py
cp runs/loom/report.json results/loom.json
uv run --locked python loom_views.py package
uv run --locked python loom_views.py play Silent 97030000 --folder runs/loom/loom
```

The local archive includes three inference files per trained arm and offline review pages. The packaging command verifies weight hashes and four full replays against the local simulator. Public results contain aggregates. The simulator, game files and weights remain local.
