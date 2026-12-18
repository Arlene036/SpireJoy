# SpireJoy · Junction

Junction trains a shared A10 Ironclad and Silent policy to choose between different ways to win. It combines a single rule-based payment per complete run with comparisons of every legal action at selected reward screens. Both the build and combat towers learn from simulations. Public human gameplay informs the measurements. Training excludes human choices, ratings, comments and named-card targets.

[中文报告](spirejoy/JUNCTION.md) · [Player evidence and methods](spirejoy/JUNCTION_METHODS.md) · [Aggregate results](spirejoy/results/junction.json) · [Training](spirejoy/junction_fit.py) · [Evaluation](spirejoy/junction_views.py)

## Results

Junction won **98/128 (76.6%)**. High scores represented **25/98 (25.5%)** of wins and **25/128 (19.5%)** of starts. The matched control won 99 times with the same 25 high-scoring wins. The slightly larger fraction among wins comes entirely from a smaller denominator. The policy falls short of the 70% target and provides no improvement in high scores per start. This is an experimental checkpoint.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 104/128 (81.2%) | 29/104 (27.9%) | 29/128 (22.7%) | 55 · 18 | 49 · 11 |
| Win + forks | 99/128 (77.3%) | 25/99 (25.3%) | 25/128 (19.5%) | 54 · 14 | 45 · 11 |
| Junction | 98/128 (76.6%) | 25/98 (25.5%) | 25/128 (19.5%) | 50 · 13 | 48 · 12 |

W and H denote wins and high-scoring wins in the table. All agents play the same 64 development openings per character greedily in simulator v0.111.0. The matched win-only control uses identical initial weights, trajectories, menu comparisons and optimizer. It uses binary outcomes in both loss terms. Instinct is a separate original policy. Thresholds of 0.7694 for Ironclad and 0.7559 for Silent come from the 75th percentile of independent calibration wins. The threshold is excluded from training. The underlying continuous score overlaps the reward. These statistics cannot establish player enjoyment or learnability. The final 1,000 openings per character remain held out.

Relative to the matched control, win rate changed by -0.781 [-4.688, +3.125] percentage points, high scores per win by +0.258 [-5.354, +5.990] and high scores per start by +0.000 [-4.688, +4.688]. Brackets give 95% intervals from 5,000 paired bootstrap draws by opening, keeping both characters together. They omit training variability and reuse of the development panel.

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
                Training  ·  sample from softmax(logits / T)
                Evaluation  ·  highest legal logit

            ONE PAYOUT AFTER THE LAST DECISION OF THE RUN
                   W (control)    or    R (Junction)
                                │
        Training only  ·  subtract a state baseline fit on other openings
                                │
                 Clipped PPO + KL   (both towers)
          + 0.20 × relative comparison BCE   (draft head and build tower)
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
R   = W × (0.04 + 0.96 × (0.50 Q³ + 0.50 max(V, U_active)))
```

V follows the same physical card on two damage paths within a turn. After the first path inflicts damage, the card must be drawn again through an extra draw and played again. It may supply resources or directly attack. Only damage downstream of the second play counts, once per hit, before the first enemy action. A fresh duplicate or one multi-hit play cannot qualify alone. This is deliberately narrow. The exponent and weights are design choices, without player calibration.

E requires evidence of at least two distinct events on the same damage path before the first enemy action of the turn. These are playing an extra draw, automatic play after a discard, spending regenerated energy attributed to a supplier, and exhausting a different card during a play. Count each effective hit once, without retroactive credit. The linkage is an observational proxy. It undercounts delayed and defensive payoffs.

For I, take damage before the first enemy action each turn. Require a same-turn traced input or replenishment. Give the output instance full damage credit and divide supply credit evenly among distinct upstream instances other than the output. Sum by physical instance and turn within a fight. Missing turns contribute zero. The same hit can be seen from two roles, each capped by the damage budget. Hits within one turn cannot establish recurrence. This measure can miss delayed or passive effects.

[Within-turn calibration](spirejoy/results/cascade-knots.json) and [recurrence calibration](spirejoy/results/reprise-knots.json) each map the median and 90th percentile to 0.50 and 0.85 on 135 Ironclad and 117 Silent baseline wins, fixing zero and one. Both trained arms pay once at run end. Losing gives zero. There are no bonuses for a particular card, pick, skip, deck size, player HP or agreement with the community.

U_active measures effective damage downstream of a repeated resource supplier or recipient on different turns. Each transfer must connect two distinct physical instances without a recorded creation event. Delayed damage can count up to the current turn's verified new contribution, once per hit. Taking square roots of damage shares, the better fight contributes 65% and the other 35%. The two cycling terms share a 0.48 budget. [Matching rules and limitations](spirejoy/WEAVE_METHODS.md#which-damage-qualifies) explain what is missed.


## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We record all legal scores and reconstruct the chosen actions and hidden states. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win + forks, R for Junction
A    = (y − predicted y) / RMS(y − predicted y)
p    = softmax(logits / temperature)
r    = p(action) / p_old(action)
G    = min(r A, clip(r, 0.8, 1.2) A)
PPO  = sum over routes m E[−G + b KL(p_old || p)]
m    = (0.55, 0.20, 0.25)  for draft, other build, combat
b    = (0.025, 0.10, 0.20)
L    = PPO + 0.20 × mean menu loss
```

Adam runs three full-batch updates. Learning rates are 0.003, 0.00016 and 0.00005 for the reward-menu readout, remaining build parameters and combat parameters. Per-route KL limits are 0.045, 0.005 and 0.0015 respectively.

### Menu comparisons

The [collector](spirejoy/junction_collect.py) selects 12 reward screens per character and act by a fixed ordinal schedule. Each comes from a different trajectory within the character. All 288 legal options at 72 screens get four matched stochastic continuations each. Three enter the comparison loss, and one is reserved for a consistency check on the same state. No forced action enters PPO.

The [comparison loss](spirejoy/junction_loss.py) measures how the margin of one option over another changes from the parent policy. A tie favors keeping the original margin. The three pairs of terminal payments for any two options supply a bounded mean target. All menus have equal weight, and every unordered pair has equal weight inside its menu. The label is a simulator-based training target. It has no human annotation.

```text
d      = return_i − return_j   (one continuation stream)
target = 0.5 + 0.5 × mean over streams of d / (|d| + 0.25 × (return_i + return_j))
         zero divided by zero contributes 0
δ_i    = (current logit_i − parent logit_i) / 2.5
menu   = mean over i < j of BCE(sigmoid(δ_i − δ_j), target)
```

At the same training screens, where both options won together at least once and also won on the reserved stream, rule rankings agreed in 95/173 (54.9%) of comparable pairs after excluding ties. Pairs from the same menu are dependent. The [diagnostic split](spirejoy/JUNCTION_METHODS.md#what-the-tests-establish) also checks first choices and unseen menus.

### What did the lower loss buy?

The mean menu loss fell from 0.693147 to 0.689968, yet Junction retained the initial top choice on all 72 training menus. Of 111 comparisons favoring that choice, 110 moved its margin in the expected direction. Among 79 favoring a challenger, only one moved toward that challenger. [A separate check](spirejoy/junction_export.py) reproduces the comparison loss with the exported policy. An aggregate decrease can conceal failure to learn alternatives.

After centering the logits within each menu, a single scale of 1.095 accounts for 91.2% of the squared change in training-menu logits. On 1,343 separate development decisions, an independently fitted scale of 1.095 accounts for 92.9%. Junction changed only 9 first choices relative to the starting policy there. Scaling every score by the same positive constant preserves rank. This diagnostic explains why the margins can move substantially while first choices barely change.

## One decision at a time

Across 1,343 eligible decisions on fixed development paths, the matched control and Junction disagreed 15 times. We [replayed](spirejoy/junction_switch.py) all 60 legal choices at these menus. Continuing each branch with the original host policy isolates the effect of that single choice. Junction's pick gained 0 wins and lost 0. Among 15 decisions where both choices won, it gained 1 high scores and lost 1. Several decisions can come from one start. One ending per option gives no guarantee for another continuation.

## Pick rates

The [community sample](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent solo A10 runs. Denominators count reward menus offering each card. Shops are excluded. Routes, encounters and survival differ. In a separate comparison on 2,054 common reward menus, Junction and the matched control disagreed on 21 first choices.

| Card | Community | Instinct | Win + forks | Junction |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/53 (1.9%) | 0/45 (0.0%) | 0/43 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 3/23 (13.0%) | 1/22 (4.5%) | 1/25 (4.0%) |
| Stoke | 2782/5602 (49.7%) | 16/18 (88.9%) | 18/20 (90.0%) | 18/20 (90.0%) |
| Bloodletting | 7557/13184 (57.3%) | 12/50 (24.0%) | 10/49 (20.4%) | 11/45 (24.4%) |
| Master Planner | 736/4847 (15.2%) | 0/23 (0.0%) | 0/26 (0.0%) | 0/23 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/18 (0.0%) | 0/18 (0.0%) | 0/18 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/15 (0.0%) | 0/16 (0.0%) | 0/15 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 18/22 (81.8%) | 18/22 (81.8%) | 18/22 (81.8%) |
| Acrobatics | 4977/11060 (45.0%) | 15/38 (39.5%) | 14/39 (35.9%) | 13/38 (34.2%) |
| Prepared | 12205/32390 (37.7%) | 39/99 (39.4%) | 43/99 (43.4%) | 39/99 (39.4%) |
| Envenom | 1372/4886 (28.1%) | 2/15 (13.3%) | 4/14 (28.6%) | 5/15 (33.3%) |

## Local evaluation

Use the [local setup](spirejoy/README.md#local-setup) with the matching simulator and the [unpacked research bundle](spirejoy/JUNCTION_METHODS.md#run-locally). Run from `spirejoy`. Raw simulations, video and weights are local artifacts.

```sh
uv run --locked python junction_views.py play Silent 97070000 --folder runs/junction/unpacked/junction --full
uv run --locked python junction_views.py play Ironclad 97070000 --folder runs/junction/unpacked/victory --full
```
