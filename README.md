# SpireJoy · Echo and JoyRM 5

**Echo** jointly trains build and combat policies for Ironclad and Silent. **JoyRM 5** is a separate rule-based evaluator. It can rescore a completed run on a machine without the policy or training framework. Human gameplay inspired the checks. Training uses only simulator data. There is no human action imitation, neural preference fit or card-specific pick bonus.

[Report in Chinese](spirejoy/ECHO.md) · [Scoring guide](spirejoy/JOYRM5.md) · [Reward model](spirejoy/joyrm/echo.py) · [Policy trainer](spirejoy/echo_fit.py) · [Aggregate results](spirejoy/results/echo.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 202/256 (78.9%) | 56/202 (27.7%) | 56/256 (21.9%) | 110 · 27 | 92 · 29 |
| Win only | 195/256 (76.2%) | 45/195 (23.1%) | 45/256 (17.6%) | 107 · 31 | 88 · 14 |
| Echo | 179/256 (69.9%) | 44/179 (24.6%) | 44/256 (17.2%) | 98 · 27 | 81 · 17 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Win only uses the same training sample, initial policy and update budget. Instinct is the original reference. H counts wins at or above the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 test openings per character remain separate.

Echo minus Win only, in percentage points with 95% paired bootstrap intervals, gives -6.25 [-11.33, -1.17] for wins, +1.50 [-5.45, +8.53] for high scores per win and -0.39 [-5.47, +4.69] for high scores per start. We resampled openings 5,000 times keeping both characters together. The intervals exclude training variance.

With the training judge's own threshold J ≥ 0.70, Echo recorded 78/179 (43.6%) / 78/256 (30.5%) per win and per start, respectively. Win only recorded 85/195 (43.6%) / 85/256 (33.2%). This is a diagnostic. The 70% target has not been demonstrated.

## Architecture

Brackets show individual public tokens. The encoder includes card identity, upgrade, enchantment, visible numbers and partial structured priors. Equivalent copies can share a count. It has no access to future draws or branch outcomes. Characters share parameters. Each decision uses one tower.

```text
MODEL 1   PUBLIC TOKENS    one bracket = one token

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

        MODEL 2    JoyRM 5 · standalone rule evaluator

       [terminal deck]    [boss 1 event stream]         [boss 2 event stream]
                       [Strength] [status owner] [granted instance IDs]
               │                    │                             │
               └────────────────────┴─────────────────────────────┘
                                    │
         ┌──────────────────┬───────┴────────────┬───────────────────┐
     P · matched         C · linked         S · sustained      D · unsupported
     plays in both       damage share       growth at hits     repeated unused
     boss logs           within turns       and fight end      draws
          └─────────────────┘                    │                    │
             B = (P + C) / 2 ────────────────┬───┴────────────────────┘
                                      J = B + .15 S (1−B) − .08 D P
                      [win W]  ────→  R = W (.10 + .90 J)
                                              │
                         one terminal payment per simulated run
                                              │
                   clipped PPO + KL for both towers, menu comparisons
                       for draft, then a constrained draft readout fit
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

## Independent reward model

The [training bridge](spirejoy/echo_rewards.py) runs a [standalone rule model](spirejoy/joyrm/echo.py) in a separate Python process. It reads the final permanent deck, outcome and two final boss logs. The [passive observer](spirejoy/echo_observe.py) aligns each event with current Strength, status ownership and the IDs of cards granted Sly in this fight. We check the evaluator and replay hashes before loading the 2,272 terminal payments.

For each candidate interaction $g$ and fight $f$, $u_{gf}$ ranges from zero to two. [Ordinary interactions](spirejoy/joyrm/realized.py) count up to two distinct result plays supported by actual partner events. Two additional tests require an attributable player status supplied by a permanent card.

* **Growth across turns.** Require an observed status trigger followed by a Strength increase and a hit from another permanent card with the increase still active. Require two such turns in the opening six and positive net growth at the close. Award one unit, or two if one qualifying play landed multiple hits.
* **Reuse after a grant.** Observe a manually played card acquire Sly, retain it across turns, then get discarded by a permanent card. Verify the same instance plays automatically and produces damage, block, draw or energy. Count up to two such returns. Timing is evidence of association. Block can go unused.

The best single line determines $P$. An empty set scores zero. Redundant paths can hide improvements.

$$
P=\max_g (u_{g1}+u_{g2})/4
$$

For combat, $p_f$ is the share of effective damage linked to same-turn resource transfers between distinct card instances before enemies act. Eligible transfers include extra draws, generation, automatic play after discard and spending returned energy. Each hit counts once. Let $t_f$ be the number of productive turns.

$$
C=\frac12\sum_{f=1}^2\sqrt{p_f}(0.75+0.25\min(1,t_f/2))
$$

For each boss, take the smaller of closing Strength growth and the second largest Strength gain observed on distinct hit turns in the first six turns. Both measurements use opening Strength floored at zero. Require gains at play start and hit time. Clamp the result to [0, 10] and divide by 10. Average the two fights to obtain $S$.

$D$ marks at least one unsupported nonbasic attack or power drawn on two distinct nonterminal turns without recorded use across either fight. Complete supporting engines and common utility functions are exempt. A single use, active discard, exhaust or resource link clears the flag for that card identity. A second suspect card adds no penalty. A situational card can still be misclassified.

$$
B=(P+C)/2,\qquad J=B+0.15 S(1-B)-0.08 D P,\qquad R=W(0.10+0.90J)
$$

Only the terminal payment reaches the policy trainer. No bonus depends directly on HP, deck length, a named pick, a skip or a removal. The same growth may contribute to both $P$ and $S$. The coefficients have no human calibration.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 72 additional menus. The forced option is excluded from PPO. This gives 19,858 natural and 34,297 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each source, character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Echo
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

We compare all four options at 144 simulator menus. Every menu gets three training streams, with four extra streams each at 18 menus chosen by variability of earlier win differences. This yields 2,016 training and 720 reserved continuations. [Selection for 72 menus](spirejoy/canopy_collect.py) prioritizes missing effect combinations in public states before seeing the outcomes. Every eligible action, including skip, receives equal trials at each selected menu. This intervention changes the menu distribution. The [comparison target](spirejoy/chord_loss.py) averages a bounded payment contrast from the same state.

```text
d      = payment_i − payment_j
target = 0.5 + 0.5 × mean[d / (|d| + 0.25 × (payment_i + payment_j))]
         a double loss contributes zero inside the mean
x, y   = parent and current logits, divided by 2.5 and centered by menu
u      = y − x × dot(x, y) / dot(x, x)   over all legal entries
menu   = mean over i < j of BCE(sigmoid(u_i − u_j), target)
```

Only changing the common scale of all logits cannot improve this menu loss. The [final readout fit](spirejoy/CHORD_METHODS.md#final-constrained-fit) targets the original margin plus twice the log odds of the comparison. It fixes the pooled old-logit slope at one over the 13,100 sampled reward menus and constrains KL. The deployed architecture is unchanged by this training step.

## Build behavior

| Character | Policy | Winning deck | Skip rate | End gain / boss | Strength paid | Gap paid | Both bosses linked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Win only | 33.74 | 649/2894 (22.4%) | +15.38 | 100/107 (93.5%) | 9/107 (8.4%) | 72/107 (67.3%) |
| Ironclad | Echo | 33.77 | 579/2859 (20.3%) | +13.98 | 90/98 (91.8%) | 9/98 (9.2%) | 73/98 (74.5%) |
| Silent | Win only | 36.42 | 527/2695 (19.6%) | +3.40 | 46/88 (52.3%) | 1/88 (1.1%) | 59/88 (67.0%) |
| Silent | Echo | 36.48 | 491/2640 (18.6%) | +3.42 | 49/81 (60.5%) | 2/81 (2.5%) | 50/81 (61.7%) |

Echo and Win only chose different actions on 128/1,044 Ironclad and 69/1,010 Silent fixed menus. At 144 training menus with 720 reserved continuations they disagreed only three times. Those continuations hold the downstream policy fixed. In 593 winning Silent training trajectories, only one received a larger terminal payment for a confirmed return after a Sly grant. The data currently provide little feedback about that interaction.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Route, survival and game version can affect comparisons.

| Card | Community | Instinct | Win only | Echo |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 5/87 (5.7%) | 5/83 (6.0%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 2/28 (7.1%) | 2/28 (7.1%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 35/46 (76.1%) | 40/49 (81.6%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 13/85 (15.3%) | 16/77 (20.8%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/31 (0.0%) | 0/29 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 0/45 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/43 (0.0%) | 0/48 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 40/46 (87.0%) | 35/41 (85.4%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 32/80 (40.0%) | 32/80 (40.0%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 100/220 (45.5%) | 98/205 (47.8%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 15/40 (37.5%) | 19/41 (46.3%) |

## Local evaluation

From `spirejoy`, build and inspect the independent evaluator. Python 3.11+ suffices for the packaged scorer. A deck alone returns compatibility diagnostics. Calculating a payment for a win also requires both boss event streams.

```sh
uv run --locked python echo_rewards.py --build
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/echo/JoyRM-5.pyz --pretty
```

For a full simulation, follow the [local setup](spirejoy/README.md#local-setup) and unpack the local policy distribution into `spirejoy/runs/echo/unpacked`. Weights, raw traces and video clips stay local. The [reproduction guide](spirejoy/ECHO.md) lists additional prerequisites for retraining.

```sh
uv run --locked python rise_capture.py --build
uv run --locked python echo_observe.py --build
a=runs/echo/unpacked
runs/horizon/build/target/release/examples/echo "$a/echo/build.e2ew" "$a/echo/combat.e2ew" Ironclad 97130000 eval - --draft "$a/echo/draft.e2ew" > game.jsonl
uv run --no-project python -I -S "$a/JoyRM-5.pyz" --pretty game.jsonl
```
