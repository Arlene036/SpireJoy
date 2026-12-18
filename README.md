# SpireJoy · Weave

A dual-tower Transformer policy for Ironclad and Silent on solo A10. Both towers train jointly with one rule-based return at the end of a run. Public human gameplay informed the measurement design. The policy learns from simulator trajectories. Neither human choices nor ratings, comments or specific card preferences enter the objective.

[中文报告](spirejoy/WEAVE.md) · [Player video evidence](spirejoy/WEAVE_METHODS.md) · [Aggregate results](spirejoy/results/weave.json) · [Optimizer](spirejoy/weave_fit.py) · [Evaluation](spirejoy/weave_views.py)

## Results

Weave won **97/128 (75.8%)**. High scores accounted for **25/97 (25.8%)** of wins and **25/128 (19.5%)** of starts. This misses both the 70% target and the win-only agent’s high scores per start. Weave remains an experimental checkpoint. These measures overlap the training signal. Player satisfaction and learning after instruction remain unmeasured.

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 104/128 (81.2%) | 29/104 (27.9%) | 29/128 (22.7%) | 55 · 18 | 49 · 11 |
| Win only | 99/128 (77.3%) | 26/99 (26.3%) | 26/128 (20.3%) | 54 · 14 | 45 · 12 |
| Weave | 97/128 (75.8%) | 25/97 (25.8%) | 25/128 (19.5%) | 50 · 12 | 47 · 13 |

W and H denote wins and high-scoring wins in the table. All agents play the same 64 development openings per character greedily in simulator v0.111.0. The win-only baseline starts from the same checkpoint and uses the same training games and optimizer. The fixed thresholds are 0.7694 for Ironclad and 0.7559 for Silent, the 75th percentiles of independent calibration wins. The final 1,000 openings per character remain held out.

Compared with win-only training, win rate changed by -1.562 [-6.250, +2.344] percentage points, high scores per win by -0.489 [-6.863, +6.218] and high scores per start by -0.781 [-5.469, +3.906]. Intervals use 5,000 paired bootstrap draws by opening, keeping both characters together. Training variability is excluded.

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
                   W (control)    or    R (Weave)
                                │
        Training only  ·  subtract a state baseline fit on other openings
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
y    = W for Win only, R for Weave
A    = (y − predicted y) / RMS(y − predicted y)
p    = softmax(logits / temperature)
r    = p(action) / p_old(action)
G    = min(r A, clip(r, 0.8, 1.2) A)
L    = sum over routes m E[−G + b KL(p_old || p)]
m    = (0.55, 0.20, 0.25)  for draft, other build, combat
b    = (0.025, 0.10, 0.20)
```

Adam runs three full-batch updates. Learning rates are 0.003, 0.00016 and 0.00005 for the reward-menu readout, remaining build parameters and combat parameters. Per-route KL limits are 0.045, 0.005 and 0.0015 respectively.

## Does it choose the better win?

We replayed all 112 legal continuations from 28 Weave menus, the first optional card-only reward of Act III for each of 16 development openings per character that reached one. All four choices won at 21 menus. At 10 of these, only some wins scored high. Weave picked a high-scoring option 4 times. A uniform pick would yield 5 in expectation. These are small retrospective sets with one continuation per option. The actor cannot use the results at decision time.

Across the full 128 starts, the number of wins with repeated resource transfers between the same two physical cards fell from 19 to 14, including qualified delayed damage. The average terminal score under greedy play changed by -0.008 [-0.025, +0.007] per start. No improvement is established. The [measurement notes](spirejoy/WEAVE_METHODS.md) document the limitations.

A separate batch of 256 runs from the same starting policy tested the first gradient on the reward-menu readout. We did not train on it. The initial rule-gradient cosine across batches was 0.916 for Ironclad and −0.623 for Silent. The two-character aggregate of 0.870 hides this discrepancy. These figures describe a single parameter vector before the optimizer step. They do not establish a cause.

## Pick rates

The [community sample](spirejoy/V8_FORK_RESULTS.md) has 30,624 Ironclad and 25,772 Silent A10 solo games. Denominators count reward menus offering each card. Shops are excluded. The populations and routes differ. At 2,054 fixed reward menus, Weave and the win-only agent disagreed on 25 first choices. Of these, 18 switched from taking a card to skipping and 7 switched cards.

| Card | Community | Instinct | Win only | Weave |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/53 (1.9%) | 0/44 (0.0%) | 0/39 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 3/23 (13.0%) | 1/21 (4.8%) | 1/23 (4.3%) |
| Stoke | 2782/5602 (49.7%) | 16/18 (88.9%) | 18/20 (90.0%) | 19/21 (90.5%) |
| Bloodletting | 7557/13184 (57.3%) | 12/50 (24.0%) | 10/48 (20.8%) | 10/44 (22.7%) |
| Master Planner | 736/4847 (15.2%) | 0/23 (0.0%) | 0/26 (0.0%) | 0/24 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/18 (0.0%) | 0/18 (0.0%) | 0/18 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/15 (0.0%) | 0/16 (0.0%) | 0/14 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 18/22 (81.8%) | 18/22 (81.8%) | 17/22 (77.3%) |
| Acrobatics | 4977/11060 (45.0%) | 15/38 (39.5%) | 14/39 (35.9%) | 13/39 (33.3%) |
| Prepared | 12205/32390 (37.7%) | 39/99 (39.4%) | 42/99 (42.4%) | 41/101 (40.6%) |
| Envenom | 1372/4886 (28.1%) | 2/15 (13.3%) | 4/14 (28.6%) | 4/14 (28.6%) |

## Local evaluation

Use the [local setup](spirejoy/README.md#local-setup) for solo A10 v0.111.0. From `spirejoy`, use a matching simulator build and an unpacked research bundle. The [methods](spirejoy/WEAVE_METHODS.md) cover the three inference files, optional terminal observer and reproduction checks. The training cache, weights, game content and interactive review stay local. In the bundle, open forks.html for full pre-choice decks, relics and alternative outcomes, choices.html for fixed menus and review.html for matched full runs.

```sh
uv run --locked python weave_views.py play Silent 97070000 --folder runs/weave/unpacked/weave --full
uv run --locked python weave_views.py play Ironclad 97070000 --folder runs/weave/unpacked/weave --full
```
