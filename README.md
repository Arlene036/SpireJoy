# SpireJoy · Stride

A shared Transformer learns deck building and combat for Ironclad and Silent in the solo A10 simulator. A fixed rule scores each run once at the end. A separate training task asks how the next few fights would change if the agent took another card or skipped. Human gameplay informs the design. No human moves or ratings enter training.

[Chinese report](spirejoy/STRIDE.md) · [Gameplay observations](spirejoy/STRIDE_VIDEO.md) · [Aggregate results](spirejoy/results/stride.json) · [Terminal reward](spirejoy/delta_data.py) · [Joint PPO](spirejoy/stride_fit.py) · [Forecast](spirejoy/stride_forecast.py) · [Evaluation](spirejoy/stride_report.py)

## Results

**Stride won 87/128 (68.0%). High scores accounted for 19/87 (21.8%) of wins and 19/128 (14.8%) of starts.** The paired change in high-score wins per 100 starts was +0.781 [-5.469, +7.031] against Win only and -0.781 [-2.344, +0.000] against Rules only. The target requires both more than 70% high scores among wins and more high scores per start than Win only. This pilot falls short. Enjoyment and teachability still require human evaluation.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 94/128 (73.4%) | 24/94 (25.5%) | 24/128 (18.8%) | 54 · 16 | 40 · 8 |
| Win only | 95/128 (74.2%) | 18/95 (18.9%) | 18/128 (14.1%) | 53 · 12 | 42 · 6 |
| Rules only | 86/128 (67.2%) | 20/86 (23.3%) | 20/128 (15.6%) | 49 · 14 | 37 · 6 |
| Stride | 87/128 (68.0%) | 19/87 (21.8%) | 19/128 (14.8%) | 50 · 13 | 37 · 6 |

W and H are wins and high-score wins in 64 fresh development openings per character. All four agents took their top legal actions under the same openings in v0.111.0. The 95% intervals resample 64 opening indices 5,000 times with both roles and all policies together. They exclude training variance. The 1,000 final openings per role remain held out.

Instinct is the upstream reference. All other agents start from the same archived win-only policy. Win only uses W. Rules only uses R. Stride uses R and a training-only forecast. A high score requires a win with Pulse at or above the 75th percentile of independent calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. Pulse overlaps the training objective. Mean continuous R per start was 0.3785 for Win only, 0.3594 for Rules only and 0.3616 for Stride.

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

 Training-only branch from the normalized output of block 4B
    [h_A]   [h_B]   [h_C]   [h_skip]        all legal reward options
      └────────┴───────┴─────────┘
                  │ subtract the menu mean
        [x_A] [x_B] [x_C] [x_skip]        256 features each
                  │
          linear readout B on three folds   ← paired simulator targets
                  │
        predictions on the remaining fold
        [resupply] [energy] [generation] [exhaust]
                  │
           normalized squared error
                  │
        gradients to block 4B and shared layers

 Deployment uses only the policy logits. No simulation or readout at play time.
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

Both towers learn from the same 96 complete on-policy runs, 48 per character. The collector sampled up to 16 decisions per tower per run, yielding 3,058 examples. Three full-batch Adam updates reuse the same behavior probabilities and fixed terminal advantages. Learning rates are 0.00006 for the shared and tower parameters and 0.0006 for the final draft projection. A mean training-menu KL above 0.03 aborts the run.

```text
a        = 0 for Win only, 0.8 for both rule agents
R        = (1 − a) W + a Q
A        = standardize((1 − a)(W − V_W_old) + a(Q − V_Q_old))
ratio    = current action probability / behavior action probability
L_policy = −min(ratio × A, clip(ratio, 0.8, 1.2) × A)
L_value  = (1 − a)(V_W − W)² + a(V_Q − Q)²
L_PPO    = mean(L_policy + 0.5 L_value − 0.002 normalized_entropy)
```

Standardization is separate per character and tower on decisions with multiple legal actions. Forced moves receive zero policy advantage. Entropy is divided by log(max(2, legal count)). Terminal outcomes are undiscounted. No short-term branch enters PPO.

### Paired forecasting

Sample one reward menu per act with offers. At 266 such menus, run all 1,065 legal options twice for 2,130 short continuations, sharing a policy stream across options within each repetition. Use the common prefix length of up to three observed fights at that menu. The environment seed is held fixed. Trajectories can diverge. For each fight and axis use √(n / (n + turns)), where n counts distinct plays contributing to effective damage or spent block on a same-turn path. The axes track extra draws or discard-triggered plays, regenerated energy that is spent, cards generated into hand and played, and exhausting other cards before a linked outcome. The [observer](spirejoy/stride_events.py) can miss delayed, passive or unlinked output.

Center both the final option vectors X and the observed scores Y within each menu after averaging fights and repetitions. Give equal mass to character-act groups, then menus, then their options. Split the training openings into four folds, keeping both roles together. Fit on three folds and predict the fourth, rotating through all four.

```text
G        = X_fitᵀ D_fit X_fit                     D holds observation weights
B        = solve(G + trace(G) I / 32, X_fitᵀ D_fit Y_fit)
scale_j  = max(0.025, weighted RMS of Y_fit on axis j)
L_aux    = weighted mean over rows and axes of ((X_other B − Y_other) / scale)²
c        = min(0.2, ‖g_PPO‖ / (‖g_aux‖ + 1e−12)) on common parameters
g        = clip_global_norm(g_PPO + c g_aux, 0.5)
```

Gradients pass through the solve and the predictions into the build and shared blocks. The auxiliary objective measures prediction error equally in either direction. None of the four quantities is directly maximized. The auxiliary head has no role at deployment.

### Generalization

On 92 menus from 32 separate runs, refit each linear readout on the 96 training runs and report held-out R² against predicting zero within-menu change. Input uses Stride option embeddings before attention. The other columns use the normalized final build block. Order checks the sign of the predicted difference on pairs whose observations differ. Pairs within a menu are correlated.

| Role | Axis | Input | Parent | Win only | Rules only | Stride | Stride order |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | resupply | 0.03364 | 0.04200 | 0.04202 | 0.04184 | 0.04189 | 150/266 (56.4%) |
| Ironclad | energy | -0.01227 | 0.00135 | 0.00126 | 0.00127 | 0.00127 | 72/155 (46.5%) |
| Ironclad | generation | 0.03094 | -0.00726 | -0.00778 | -0.00751 | -0.00747 | 37/65 (56.9%) |
| Ironclad | exhaust | 0.06422 | 0.02514 | 0.02523 | 0.02528 | 0.02531 | 73/122 (59.8%) |
| Silent | resupply | 0.03766 | 0.01632 | 0.01635 | 0.01637 | 0.01638 | 152/272 (55.9%) |
| Silent | energy | 0.01756 | 0.00094 | 0.00039 | 0.00060 | 0.00060 | 45/109 (41.3%) |
| Silent | generation | 0.10268 | 0.03517 | 0.03527 | 0.03513 | 0.03521 | 139/271 (51.3%) |
| Silent | exhaust | -0.42066 | -0.16595 | -0.16559 | -0.16670 | -0.16699 | 2/5 (40.0%) |

Stride changed 0/92 top actions compared with Rules only on this panel and 0/2054 on a separate fixed-menu panel. Only 1 of the 46 Silent menus had any observed difference in exhaustion. Sparse targets make their R² particularly unstable. A [diagnostic copy](spirejoy/stride_stress.py) trained only on predictions for twelve extra steps reduced fit loss from 1.0093 to 0.9837. Both energy readouts then underperformed the zero prediction on held-out openings. The diagnostic copy was discarded.

### What the actors experienced

Of 2,049 natural training menus, 443 were included in the PPO subsample and 266 in the short-fork task. The two subsets can overlap. In the 96 training runs, Master Planner and Corrosive Wave appeared 16 and 13 times respectively. Neither appeared in the forecast training menus. In the held-out subset each had one menu. Forcing the former yielded ten recorded draws and zero plays across both continuations. Forcing the latter yielded no draws. This distinction matters when interpreting an apparent failure to use a card. The [exposure audit](spirejoy/stride_coverage.py) uses names after fitting only.

## Pick rates

Counts are accepted offers divided by menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The distributions cover different routes. No community counts enter fitting.


| Card | Community | Instinct | Win only | Rules only | Stride |
| --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 3/34 (8.8%) | 2/39 (5.1%) | 2/42 (4.8%) | 2/42 (4.8%) |
| Thrash | 2213/5572 (39.7%) | 2/27 (7.4%) | 2/21 (9.5%) | 2/23 (8.7%) | 2/23 (8.7%) |
| Stoke | 2782/5602 (49.7%) | 11/16 (68.8%) | 11/11 (100.0%) | 13/13 (100.0%) | 13/13 (100.0%) |
| Bloodletting | 7557/13184 (57.3%) | 7/50 (14.0%) | 10/52 (19.2%) | 11/53 (20.8%) | 10/53 (18.9%) |
| Master Planner | 736/4847 (15.2%) | 0/17 (0.0%) | 0/13 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/18 (0.0%) | 0/13 (0.0%) | 0/13 (0.0%) | 0/13 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/21 (0.0%) | 0/18 (0.0%) | 0/21 (0.0%) | 0/21 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 24/29 (82.8%) | 25/27 (92.6%) | 25/28 (89.3%) | 25/28 (89.3%) |
| Acrobatics | 4977/11060 (45.0%) | 23/50 (46.0%) | 22/51 (43.1%) | 19/48 (39.6%) | 19/48 (39.6%) |
| Prepared | 12205/32390 (37.7%) | 47/114 (41.2%) | 53/111 (47.7%) | 55/116 (47.4%) | 55/116 (47.4%) |
| Envenom | 1372/4886 (28.1%) | 9/14 (64.3%) | 8/14 (57.1%) | 8/16 (50.0%) | 8/16 (50.0%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. Generate the [fixed public menus](spirejoy/README.md#run-the-four-update-diagnostic) with `v8_fork.py fork`. The historical reference policies and panels used by the report are built with the [reference commands](https://github.com/Arlene036/SpireJoy/blob/9a54de3f94f3e232167daf4a9c7c47fa58196a36/README.md#reproduction). The training stage requires the matching local simulator, the archived trajectories through `orbit_balance.py` (including the Switch sweeps and Tempo trajectories) and the win-only checkpoint. Preserve the original v9 binary. The observer builds a separate executable. The archive, private weights and local pages are external to this checkout. Hashes depend on the build environment.


The observer checks the full natural trajectory and 32 short suffixes against the long-run observer. Keep the reference actor files unchanged. The eight pilot openings per role are separate from training, transfer checks and evaluation.

```sh
uv run --locked python -c 'from horizon_collect import build; build()'
uv run --locked python delta_collect.py --jobs 7
uv run --locked python stride_collect.py --build --jobs 9
uv run --locked python stride_events.py
uv run --locked --with torch python stride_fit.py stride binary joint
uv run --locked python stride_trial.py instinct stride binary joint --jobs 8
uv run --locked --with torch python stride_views.py choices
uv run --locked --with torch python stride_transfer.py
uv run --locked --with torch python stride_stress.py
uv run --locked --with torch python stride_layers.py
uv run --locked --with torch python stride_coverage.py
uv run --locked python stride_report.py
uv run --locked python stride_views.py review
uv run --locked --with torch python -m pytest -q test_stride.py
```

### Run one game

For the evaluated release, `uv run --locked python stride_package.py` builds a local archive and checks three model hashes per arm plus six replays against the published summary and matching evaluation logs. See [usage](spirejoy/STRIDE_USAGE.md). Use all three policy views from a single model directory with the matching simulator. Add `--full` for the event log. Local HTML files in `runs/stride` include a deck and relic browser for independent forecasts (`transfer.html`), a fixed-menu policy comparison (`choices.html`) and paired autonomous runs (`review.html`).

```sh
uv run --locked python stride_views.py play Silent 96899000 --folder runs/stride/stride
uv run --locked python stride_views.py play Ironclad 96899000 --folder runs/stride/joint
```
