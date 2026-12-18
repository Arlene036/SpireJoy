# SpireJoy · Rise and JoyRM 4

**Rise** jointly trains build and combat policies for Ironclad and Silent. **JoyRM 4** is a separate rule-based evaluator. It can rescore a completed run on a machine without the policy or training framework. Human gameplay inspired the checks. Training uses only simulator data. There is no human action imitation, neural preference fit or card-specific pick bonus.

[Report in Chinese](spirejoy/RISE.md) · [Scoring guide](spirejoy/JOYRM4.md) · [Reward model](spirejoy/joyrm/rise.py) · [Policy trainer](spirejoy/rise_fit.py) · [Aggregate results](spirejoy/results/rise.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 202/256 (78.9%) | 56/202 (27.7%) | 56/256 (21.9%) | 110 · 27 | 92 · 29 |
| Win only | 195/256 (76.2%) | 45/195 (23.1%) | 45/256 (17.6%) | 107 · 31 | 88 · 14 |
| Rise | 184/256 (71.9%) | 49/184 (26.6%) | 49/256 (19.1%) | 99 · 33 | 85 · 16 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Win only uses the same training sample, initial policy and update budget. Instinct is the original reference. H counts wins above the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 test openings per character remain separate.

Rise versus Win only in percentage points, with 95% paired intervals, gives -4.30 [-9.38, +0.39] for wins, +3.55 [-3.60, +10.26] for high scores per win and +1.56 [-3.52, +6.25] for high scores per start. The bootstrap samples openings 5,000 times, keeping characters together. It excludes training variance.

Applying the training judge's own threshold J ≥ 0.70 gives the following counts per win and per start. Rise recorded 73/184 (39.7%) / 73/256 (28.5%). Win only recorded 80/195 (41.0%) / 80/256 (31.2%). This separate diagnostic does not determine acceptance.

Rise is experimental. It gained four high wins and lost eleven wins relative to Win only. All three intervals include zero. The 70% target remains unmet. On 92 Ironclad openings won by both policies, Rise ended each boss fight with 1.81 less Strength growth on average. Rewarding growth did not establish better scaling. In seven of 21 Ironclad wins with repeated cross-turn growth evidence in both fights, the combination matcher gave zero credit. This is a candidate blind spot for slow engines.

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

        MODEL 2    JoyRM 4 · standalone rule evaluator

       [terminal deck]    [boss 1 events + Strength]    [boss 2 events + Strength]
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

The [training bridge](spirejoy/rise_rewards.py) invokes the [packaged evaluator](spirejoy/rise_bundle.py) in an isolated Python process. The evaluator gets a permanent deck, a win flag and two final boss logs. Strength snapshots are aligned with every event. The training job checks the evaluator, source and replay hashes before loading 2,272 terminal payments.

For each candidate $g$ in the set $G$ of complete role profiles, the [matcher](spirejoy/joyrm/realized.py) checks the actual anchor, partner and result plays. Let $n_{gf}$ count distinct result plays in fight $f$. A multi-hit play counts once. One candidate must account for both encounters to earn full credit. An empty set gives zero. The number of spare copies does not increase the payment for identical play.

$$
P=\max_{g\in G}\frac{\min(2,n_{g1})+\min(2,n_{g2})}{4}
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

Only the terminal payment reaches the policy trainer. No bonus depends directly on HP, deck length, a named pick, a skip or a removal. The [delayed trigger audit](spirejoy/joyrm/lasting.py) records cross-turn evidence outside the reward. Sequence alone cannot establish causality.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 72 additional menus. The forced option is excluded from PPO. This gives 19,858 natural and 34,297 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each source, character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Rise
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

| Agent | Character | Winning deck size | Skip rate | Mean closing gain per boss | Growth paid / wins | Gap cost / wins |
| --- | --- | --- | --- | --- | --- | --- |
| Win only | Ironclad | 33.7 | 649/2894 (22.4%) | +15.38 | 100/107 (93.5%) | 8/107 (7.5%) |
| Win only | Silent | 36.4 | 527/2695 (19.6%) | +3.40 | 46/88 (52.3%) | 1/88 (1.1%) |
| Rise | Ironclad | 34.1 | 585/2865 (20.4%) | +13.71 | 91/99 (91.9%) | 5/99 (5.1%) |
| Rise | Silent | 36.4 | 489/2662 (18.4%) | +3.36 | 50/85 (58.8%) | 2/85 (2.4%) |

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Route, survival and game version can affect comparisons.

| Card | Community | Instinct | Win only | Rise |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 5/87 (5.7%) | 8/80 (10.0%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 2/28 (7.1%) | 2/24 (8.3%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 35/46 (76.1%) | 41/50 (82.0%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 13/85 (15.3%) | 18/81 (22.2%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/31 (0.0%) | 0/29 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 0/44 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/43 (0.0%) | 0/49 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 40/46 (87.0%) | 38/42 (90.5%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 32/80 (40.0%) | 32/83 (38.6%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 100/220 (45.5%) | 95/206 (46.1%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 15/40 (37.5%) | 17/41 (41.5%) |

## Local evaluation

From `spirejoy`, build and inspect the independent evaluator. Python 3.11+ suffices for the packaged scorer. A deck alone returns compatibility diagnostics. Calculating a payment for a win also requires both boss event streams.

```sh
uv run --locked python rise_bundle.py
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/rise/JoyRM-4.pyz --pretty
```

For a full simulation, follow the [local setup](spirejoy/README.md#local-setup) and unpack the local policy distribution into `spirejoy/runs/rise/unpacked`. Weights, raw traces and video clips stay local. The [reproduction guide](spirejoy/RISE.md) lists additional prerequisites for retraining.

```sh
uv run --locked python rise_capture.py --build
a=runs/rise/unpacked
runs/horizon/build/target/release/examples/rise "$a/rise/build.e2ew" "$a/rise/combat.e2ew" Ironclad 97130000 eval - --draft "$a/rise/draft.e2ew" > game.jsonl
uv run --no-project python -I -S "$a/JoyRM-4.pyz" --pretty game.jsonl
```
