# SpireJoy · Prism

Prism is an experimental solo A10 agent for Ironclad and Silent. Both characters use the same Transformer. One rule rewards wins, burst damage, resource chains and repeated conversions at the end of a run. A matched control learns from wins alone. Human gameplay informs the questions we test. No human actions, comments, preference labels or popularity statistics enter training.

[中文报告](spirejoy/PRISM.md) · [Player video evidence](spirejoy/PRISM_VIDEO.md) · [Results](spirejoy/results/prism.json) · [Terminal return](spirejoy/delta_data.py) · [PPO](spirejoy/prism_solver.py) · [Local usage](spirejoy/PRISM_USAGE.md)

## Results

**Prism won 102/128 (79.7%). High scores accounted for 28/102 (27.5%) of wins and 28/128 (21.9%) of starts.** Relative to Win only, the change was +4.679 [-4.698, +14.449] percentage points among wins and +3.906 [-3.906, +11.719] per 100 starts. The target requires more than 70% high scores among wins and more high scores per start than Win only. The five extra high-score wins relative to Win only all came from Ironclad. Instinct and Prism had equal high-score counts in both characters. This pilot falls short. Human enjoyment and learnability remain unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 99/128 (77.3%) | 28/99 (28.3%) | 28/128 (21.9%) | 54 · 15 | 45 · 13 |
| Win only | 101/128 (78.9%) | 23/101 (22.8%) | 23/128 (18.0%) | 57 · 10 | 44 · 13 |
| Prism | 102/128 (79.7%) | 28/102 (27.5%) | 28/128 (21.9%) | 56 · 15 | 46 · 13 |

W and H denote wins and high-score wins. All three agents chose the highest legal logit in 64 fresh development openings per character on v0.111.0. The 95% intervals resample opening indices 5,000 times with both characters and all agents together. They exclude training variance. A win qualifies as high at the frozen 75th percentile of independent calibration wins, 0.7694 for Ironclad and 0.7559 for Silent. This Pulse score overlaps the training objective. Mean terminal rule return per start was 0.4333 for Prism and 0.4305 for Win only. The 1,000 final openings per character remain held out.

Instinct is the upstream reference. Win only and Prism start from one archived win-only policy. On 2,054 fixed reward menus, Prism changed 53 top choices versus Win only, 150 versus initialization and 175 versus Instinct. On these menus it never preferred Master Planner or Corrosive Wave. These diagnostics test choice. Combat proficiency requires separate evidence.

## Architecture

Each bracket represents one visible token. Identical copies may share a token with a count. The agent sees card identity, upgrade, enchantment, visible numbers and partial structured priors. It cannot access hidden draw order or the continuation. The two towers process different decision types. Both receive credit for the same outcome.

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
          Frozen block 4B + norm          Frozen block 4C + norm
            [option] [state]                [option] [state]
                   + [kind]                        + [kind]
                     │                               │
               Frozen fusion                   Frozen fusion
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
                   W (control)    or    R (Prism)
                                │
        Training only: subtract a state baseline fit on other openings
                                │
              Clipped PPO updates w_draft, w_build and w_combat
```

Each option combines the representations of its own token, the first state token and its action kind through three affine maps followed by SiLU. The final linear weight assigns a score to that option. The 768 updated parameters are three vectors of length 256. Shared layers, both tower blocks and the fusion maps are frozen. The per-head scalar bias cancels in the softmax.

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

Both arms use the same 192 complete sampled trajectories. They contain 3,811 card reward decisions, 9,341 other build decisions and 123,105 combat decisions. A reward menu samples at temperature 2.5. A separate random stream switches a combat decision to temperature 5 with probability 1/128. All remaining decisions use temperature 1. [Replay checks](spirejoy/prism_cache.py) reproduce every choice from its recorded conditional logits and check the activation cache against the simulator. The heat draw is independent of the policy parameters.

[Four-fold regression](spirejoy/prism_data.py) estimates the state baseline for each character and head. All decisions from one opening stay together. The fit uses the other three folds and only their terminal payouts. Center the state vectors and target, fit ridge with penalty max(1e-6, trace(XᵀX)/32), restore the intercept, clip predictions to [0, 1] and divide residuals by their root mean square. There is no learned reward function.

```text
payoff y    = W for Win only, R for Prism
advantage A = (y − held-out baseline) / max(1e−6, RMS residual)
ratio r     = new probability of the sampled action / recorded probability
loss        = −mean min(r A, clip(r, 0.8, 1.2) A)
```

Use the same conditional temperature in both probabilities. Each character contributes half of each head's loss. All eligible decisions within each group have equal weight. Each of the three disjoint readouts takes up to five full-batch steps with the initial categorical Fisher matrix and diagonal damping max(1e−8, trace(F)/128). Backtracking requires an improved surrogate and mean KL from the behavior policy below 0.035 for draft, 0.004 for other build actions and 0.001 for combat. These are in-sample bounds. [Export checks](spirejoy/prism_fit.py) compare the updated network against the cached computation before writing inference weights.

## Independent checks

The [video probes](spirejoy/prism_probe.py) count two patterns among wins in the final two boss fights. One requires three consecutive damaging manual plays with increasing effective damage. The other requires three equal outputs of the same card identity within one turn. Multiple hits of one play are grouped. Prism showed these patterns in 65 and 51 wins respectively. Win only showed them in 59 and 55. Neither pattern earns a separate bonus or establishes enjoyment. In all 44 Silent wins with equal outputs under Prism, the first match involved Shivs. A post hoc check for playing the same damaging instance again after redrawing it in the same turn found 4/56 Ironclad wins and 0/46 Silent wins. It misses passive effects, support cards and reuse across turns.

The training runs included 24 reward menus with Master Planner and 20 with Corrosive Wave. Neither was chosen. A separate [follow-up sampler](spirejoy/prism_forks.py) rotates the assigned act across training openings and branches on the first menu where any option has less than 3% probability after temperature scaling. Two policy streams play every legal option to terminal. The [initial audit](spirejoy/results/prism-fork-pilot.json) covers 13 menus from the first nine opening indices. In 16 of 39 non-tied pairs the rule ordering changed across streams. Pairs within each menu are correlated. These interventions do not train Prism and do not enter its evaluation.

## Pick rates

Counts are accepted offers divided by reward menus containing the card. Shop purchases are excluded. The [community reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent A10 solo runs. The populations and routes differ.

| Card | Community | Instinct | Win only | Prism |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/27 (0.0%) | 1/29 (3.4%) | 1/26 (3.8%) |
| Thrash | 2213/5572 (39.7%) | 2/19 (10.5%) | 2/21 (9.5%) | 1/20 (5.0%) |
| Stoke | 2782/5602 (49.7%) | 15/17 (88.2%) | 19/22 (86.4%) | 16/20 (80.0%) |
| Bloodletting | 7557/13184 (57.3%) | 12/41 (29.3%) | 12/49 (24.5%) | 15/47 (31.9%) |
| Master Planner | 736/4847 (15.2%) | 0/18 (0.0%) | 0/24 (0.0%) | 0/23 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/15 (0.0%) | 0/22 (0.0%) | 0/18 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/18 (0.0%) | 0/21 (0.0%) | 0/22 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 7/9 (77.8%) | 9/12 (75.0%) | 9/12 (75.0%) |
| Acrobatics | 4977/11060 (45.0%) | 22/48 (45.8%) | 16/44 (36.4%) | 20/48 (41.7%) |
| Prepared | 12205/32390 (37.7%) | 34/98 (34.7%) | 44/99 (44.4%) | 41/102 (40.2%) |
| Envenom | 1372/4886 (28.1%) | 9/19 (47.4%) | 10/19 (52.6%) | 11/17 (64.7%) |

## Reproduction

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run from `spirejoy`. Generate the [fixed public menus](spirejoy/README.md#run-the-four-update-diagnostic) with `v8_fork.py fork`. The historical reference policies and panels used by the report are built with the [reference commands](https://github.com/Arlene036/SpireJoy/blob/9a54de3f94f3e232167daf4a9c7c47fa58196a36/README.md#reproduction). The training stage requires the matching local simulator, the archived trajectories through `orbit_balance.py` (including the Switch sweeps and Tempo trajectories) and the win-only checkpoint. Preserve the original v9 binary. The observer builds a separate executable. The archive, private weights and local pages are external to this checkout. Hashes depend on the build environment.

```sh
uv run --locked python -c 'from horizon_collect import build; build()'
uv run --locked python prism_collect.py --build --jobs 3
uv run --locked --with torch python prism_cache.py
VECLIB_MAXIMUM_THREADS=1 uv run --locked --with torch python prism_fit.py
uv run --locked python prism_trial.py instinct prism binary --jobs 7
uv run --locked --with torch python prism_views.py choices
uv run --locked python prism_report.py
uv run --locked python prism_views.py review
uv run --locked --with torch python -m pytest -q test_prism.py
```

The local [packaging tool](spirejoy/prism_package.py) compares weight hashes against the published summary and checks four full replays. A matching simulator and reference files are required.

```sh
uv run --locked python prism_package.py
uv run --locked python prism_views.py play Silent 97010000 --folder runs/prism/prism
uv run --locked python prism_views.py play Ironclad 97010000 --folder runs/prism/binary
```
