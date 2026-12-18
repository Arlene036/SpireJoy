# SpireJoy · Chord

Chord is a shared A10 Ironclad and Silent policy. It learns from both the result of a run and how a winning build delivers damage through interacting resources. A rule-based scorer pays once, after the final decision. A separate comparison of complete simulated continuations teaches the build tower about alternatives. Human gameplay informs the design. Training excludes human actions, annotations, comments, named-card targets and community frequencies.

[中文报告](spirejoy/CHORD.md) · [Methods and human gameplay](spirejoy/CHORD_METHODS.md) · [Aggregate results](spirejoy/results/chord.json) · [Joint training](spirejoy/chord_fit.py) · [Evaluation](spirejoy/chord_views.py)

## Results

Chord won **98/128 (76.6%)**. The fixed rule classified **23/98 (23.5%)** of wins and **23/128 (18.0%)** of starts as high. The matched win-only policy won 97 with 23 high scores. The difference in high scores per start is zero. Chord falls short of the 70% conditional target. This is an experimental checkpoint.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 102/128 (79.7%) | 18/102 (17.6%) | 18/128 (14.1%) | 56 · 10 | 46 · 8 |
| Win only | 97/128 (75.8%) | 23/97 (23.7%) | 23/128 (18.0%) | 54 · 13 | 43 · 10 |
| Chord | 98/128 (76.6%) | 23/98 (23.5%) | 23/128 (18.0%) | 53 · 14 | 45 · 9 |

W counts wins and H counts wins above the fixed rule threshold. All policies play the same 64 new development openings per character greedily in simulator v0.111.0. The matched control trains on the same data and budget using binary victory in all objectives. Instinct is an original policy reference. The thresholds are 0.7694 for Ironclad and 0.7559 for Silent, the 75th percentiles of independent calibration wins. The underlying continuous score overlaps the training reward. These measurements do not demonstrate human enjoyment or learnability. The final 1,000 openings per character remain held out.

Relative to the matched control, the changes in percentage points were +0.781 [-6.250, +7.812] for win rate, -0.242 [-9.513, +8.844] for high scores per win and +0.000 [-7.031, +7.031] for high scores per start. Brackets give 95% intervals from 5,000 paired bootstrap draws by opening with both characters together. They omit training variance.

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
                   W (control)    or    R (Chord)
                                │
        Training only  ·  subtract a state baseline fit on other openings
                                │
                 Clipped PPO + KL   (both towers)
          + 0.20 × projected pair BCE   (draft head and build tower)
          Final fit  ·  constrained ridge on the draft vector only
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
y    = W for Win only, R for Chord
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

### Learning to change a choice

Every legal option at 72 training menus gets three training continuations. Three menus per character and act with the highest variation in pairwise win differences get four extra training continuations per option. This gives 1,152 complete training branches and 432 reserved branches. Only natural trajectories enter PPO. The [comparison target](spirejoy/chord_loss.py) averages a bounded payment contrast from the same state.

```text
d      = payment_i − payment_j
target = 0.5 + 0.5 × mean[d / (|d| + 0.25 × (payment_i + payment_j))]
         a double loss contributes zero inside the mean
x, y   = parent and current logits, divided by 2.5 and centered by menu
u      = y − x × dot(x, y) / dot(x, x)   over all legal entries
menu   = mean over i < j of BCE(sigmoid(u_i − u_j), target)
```

Only changing the common scale of all logits cannot improve this menu loss. The [final readout fit](spirejoy/CHORD_METHODS.md#final-constrained-fit) targets the original margin plus twice the log odds of the comparison. It fixes the pooled old-logit slope at one over the 5,435 natural menus and constrains KL. The deployed architecture is unchanged by this training step.

On training menus 45/70 (64.3%) of the comparisons favoring a challenger moved toward it. Chord changed 9 first choices out of 72. On separate development paths it changed 302 of 1343 decisions relative to the common parent. A change alone has no assigned value.

## Build behavior

In Act III, Ironclad skipped 179/387 menus (46.3%) versus 142/392 (36.2%) in the matched control. Its winning decks averaged 32.8 versus 33.6 cards. Silent averaged 34.6 versus 34.5. In the inventory probe, increased discard, draw and energy support raised Master Planner probability on 21 of 28 matched inputs. It was never the top legal option. The matched control showed a similar average response, so this does not establish a learned advantage.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card. Shops are excluded. Routes and survival differ. In a separate comparison on 2,054 fixed menus, Chord and the matched control disagreed on 234 top choices.

| Card | Community | Instinct | Win only | Chord |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/52 (0.0%) | 5/51 (9.8%) | 3/48 (6.2%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 1/25 (4.0%) | 2/26 (7.7%) |
| Stoke | 2782/5602 (49.7%) | 14/15 (93.3%) | 16/19 (84.2%) | 14/17 (82.4%) |
| Bloodletting | 7557/13184 (57.3%) | 6/46 (13.0%) | 13/47 (27.7%) | 8/50 (16.0%) |
| Master Planner | 736/4847 (15.2%) | 0/22 (0.0%) | 0/22 (0.0%) | 0/24 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/13 (0.0%) | 0/12 (0.0%) | 0/11 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/13 (0.0%) | 0/17 (0.0%) | 0/19 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 13/17 (76.5%) | 14/18 (77.8%) | 16/18 (88.9%) |
| Acrobatics | 4977/11060 (45.0%) | 20/36 (55.6%) | 17/32 (53.1%) | 15/36 (41.7%) |
| Prepared | 12205/32390 (37.7%) | 49/104 (47.1%) | 49/105 (46.7%) | 38/100 (38.0%) |
| Envenom | 1372/4886 (28.1%) | 16/22 (72.7%) | 20/26 (76.9%) | 13/21 (61.9%) |

## Local evaluation

Use the [setup](spirejoy/README.md#local-setup) and [unpacked model bundle](spirejoy/CHORD_METHODS.md#run-locally) with the matching simulator. Run from `spirejoy`. Videos, weights and raw trajectories remain local.

```sh
uv run --locked python chord_views.py play Silent 97090000 --folder runs/chord/unpacked/chord --full
uv run --locked python chord_views.py play Ironclad 97090000 --folder runs/chord/unpacked/binary --full
```
