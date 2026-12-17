# SpireJoy · Horizon

A rule-guided A10 reinforcement learning experiment for Ironclad and Silent. The two characters share a Transformer with dedicated build and combat blocks. The policy learns from complete simulator continuations. One terminal reward captures explosive finishes and repeated use of an engine across fights. Human runs provide design examples only. The experiment uses no human actions, preference labels, learned reward network, card-specific incentives, deck-size target or player health reward.

[Chinese report](spirejoy/HORIZON.md) · [Results](spirejoy/results/horizon.json) · [Gameplay observations](spirejoy/HORIZON_VIDEO.md) · [Reward](spirejoy/horizon_reward.py) · [Training](spirejoy/horizon_fit.py) · [Evaluation](spirejoy/horizon_report.py)

## Results

**Horizon won 92/128 (71.9%). Its fixed high-score rate was 22/92 (23.9%) among wins and 22/128 (17.2%) among starts.** The paired difference in high-score wins per 100 starts against the win-only control was +1.562 [-4.688, +7.812]. The research goal is over 70% high-score wins among victories and a higher high-score rate per start than win-only training. Enjoyment and human learning remain unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 95/128 (74.2%) | 25/95 (26.3%) | 25/128 (19.5%) | 52 · 21 | 43 · 4 |
| Win only | 93/128 (72.7%) | 20/93 (21.5%) | 20/128 (15.6%) | 46 · 13 | 47 · 7 |
| Finale | 95/128 (74.2%) | 23/95 (24.2%) | 23/128 (18.0%) | 48 · 16 | 47 · 7 |
| Horizon | 92/128 (71.9%) | 22/92 (23.9%) | 22/128 (17.2%) | 47 · 15 | 45 · 7 |

All arms played the same 64 development openings per hero, v0.111.0, legal argmax. This is a reused development panel. The bootstrap resamples opening indices 5,000 times, keeping roles and treatments together. The 95% intervals exclude retraining variance. The 1,000 final openings per hero are held out. Instinct is the upstream reference. The three trained policies start at the same win-only checkpoint. Finale uses the final bosses alone. Horizon adds earlier cross-fight evidence. The fixed high-score endpoint is the Pulse score at or above the 75th percentile of independent calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. Pulse overlaps with the training objective. Cross-fight credit cannot directly change the endpoint.

The cross-fight bonus changed the best simulated option at 2 of 47 training menus. Horizon and Finale made different first choices on just 1 of 2,054 fixed development menus. These two checks separate reward discrimination from policy changes. This pilot does not establish deployment readiness.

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
       Select head     V_W,V_J                  Combat head      V_W,V_J
     ┌──────┴─────┐   MSE loss                 256 → 1          MSE loss
 Reward menu   Other build                           │
 Draft head    Build head                      Legal softmax
  256 → 1       256 → 1                              │
     │             │                             Combat PPO
 Legal softmax  Legal softmax
     │             │
 Joint PPO on simulated suffix decisions in both towers
 Extra build loss at the fork only

 [Offer A] [Offer B] [Offer C] [Skip]   ← public root tokens
    p₁        p₂        p₃       p₄     ← current softmax probabilities
    μ₁        μ₂        μ₃       μ₄     ← 4 full continuations per option
      └─────────┴─────────┴────────┘
       Maximize Σ pₐ (μₐ − mean μ)       ← through the build tower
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
Fᵢ, Tᵢ, Eᵢ are also computed on each earlier fight i, using its own totals.
xᵢ  = 1 − (1 − Fᵢ)(1 − Tᵢ)(1 − Eᵢ)
H   = mean of min(xᵢ, xⱼ) over all distinct pairs i < j, or 0 if fewer than two
Q   = J + 0.50 W (1 − J) H
R   = 0.20 W + 0.80 Q
```

E requires evidence of at least two distinct events on the same damage path before the first enemy action of the turn. These are playing an extra draw, automatic play after a discard, spending regenerated energy attributed to a supplier, and exhausting a different card during a play. Count each effective hit once, without retroactive credit. The linkage is an observational proxy. It undercounts delayed and defensive payoffs.

For I, take damage before the first enemy action each turn. Require a same-turn traced input or replenishment. Give the output instance full damage credit and divide supply credit evenly among distinct upstream instances other than the output. Sum by physical instance and turn within a fight. Missing turns contribute zero. The same hit can be seen from two roles, each capped by the damage budget. Hits within one turn cannot establish recurrence. This measure can miss delayed or passive effects.

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. All arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

H uses the raw fight-level measures. The final two bosses never enter H. Only fights observed after the intervention are eligible in training. In autonomous evaluation the full run is available. One standout battle cannot lift H alone. A late build may have fewer opportunities to earn the bonus. Two different mechanisms can earn points in two different battles.

## Training

- Take one reservoir-sampled reward menu per available act at 16 simulated openings. Try all 191 actions at 47 menus, four paired policy streams each. Of 764 continuations, 647 won. The repeated prefixes, forced actions and original menu logits never enter the PPO sample. The instrumented observer must reproduce the original action records, sampled logits, hidden-state files and terminal summaries.
- Sample 3072 decision positions (3072 distinct), 768 per character and tower. Three joint PPO updates use full terminal returns. The control uses W. Finale uses 0.20 W + 0.80 J. Horizon uses R. Clip the likelihood ratio to [0.8, 1.2]. Add half the weighted value MSE and subtract 0.002 times normalized legal-action entropy.
- At each fork, compute the current policy's expected return using the four-stream action means. Center across options. Give both heroes equal weight, then average within hero over multi-action menus. Add this loss gradient at weight 0.2 or lower if it would exceed the norm of the shared PPO gradients. Clip the combined gradient norm at 0.5. The same build head makes reward-menu choices during training and inference.

## Pick rates

Counts are accepted offers divided by menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The distributions cover different routes. No community counts enter fitting.

| Card | Community | Instinct | Win only | Finale | Horizon |
| --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/36 (0.0%) | 0/39 (0.0%) | 0/38 (0.0%) | 0/39 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 2/17 (11.8%) | 2/16 (12.5%) | 3/19 (15.8%) | 2/18 (11.1%) |
| Stoke | 2782/5602 (49.7%) | 18/18 (100.0%) | 16/16 (100.0%) | 15/15 (100.0%) | 15/15 (100.0%) |
| Bloodletting | 7557/13184 (57.3%) | 9/39 (23.1%) | 8/35 (22.9%) | 7/36 (19.4%) | 8/36 (22.2%) |
| Master Planner | 736/4847 (15.2%) | 0/19 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/20 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/18 (0.0%) | 0/18 (0.0%) | 0/19 (0.0%) | 0/18 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/16 (0.0%) | 0/17 (0.0%) | 0/16 (0.0%) | 0/16 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 13/15 (86.7%) | 15/16 (93.8%) | 13/14 (92.9%) | 14/15 (93.3%) |
| Acrobatics | 4977/11060 (45.0%) | 17/35 (48.6%) | 15/35 (42.9%) | 14/33 (42.4%) | 14/33 (42.4%) |
| Prepared | 12205/32390 (37.7%) | 42/124 (33.9%) | 49/125 (39.2%) | 48/124 (38.7%) | 48/123 (39.0%) |
| Envenom | 1372/4886 (28.1%) | 10/18 (55.6%) | 9/19 (47.4%) | 8/19 (42.1%) | 9/20 (45.0%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. Generate the [fixed public menus](spirejoy/README.md#run-the-four-update-diagnostic) with `v8_fork.py fork`. The historical reference policies and panels used by the report are built with the [reference commands](https://github.com/Arlene036/SpireJoy/blob/9a54de3f94f3e232167daf4a9c7c47fa58196a36/README.md#reproduction). Only their simulation archive through `switch_collect.py train` is required for training Horizon. Keep the original v9 binary intact. The observer builds an isolated instrumented copy. Old archive hashes are platform specific.

```sh
uv run --locked python horizon_collect.py --build --jobs 6
uv run --locked --with torch python horizon_fit.py binary finale horizon
uv run --locked python horizon_trial.py binary finale horizon --jobs 6
uv run --locked --with torch python horizon_choices.py
uv run --locked python horizon_report.py
uv run --locked python horizon_review.py
uv run --locked python -m pytest -q test_horizon.py
```

### Run one game

Use the matching simulator and all three policy views from a single local folder. The standard actor only needs public state. It reports the fixed endpoint and final-boss component. Full cross-fight measurement requires the instrumented evaluation above. Weights, review pages, video and rollout files stay local.

```sh
uv run --locked python horizon_play.py Silent 96895000 --folder runs/horizon/horizon
uv run --locked python horizon_play.py Ironclad 96895000 --folder runs/horizon/binary --full
```
