# SpireJoy · Joint policy and JoyRM 13

SpireJoy trains a single policy for Ironclad and Silent with separate build and combat towers. An independent program scores the completed run from the deck and both Act 3 boss records. The policy receives a single scalar payment per run. All training trajectories come from simulation. Human gameplay informs the rule design only.

[Policy report](spirejoy/JOY13.md) · [Reward guide](spirejoy/JOYRM13.md) · [Scorer](spirejoy/joyrm/joy13.py) · [Training](spirejoy/joy13_fit.py) · [Aggregate results](spirejoy/results/joy13.json)

## Results

The current policy won 363 of 512 starts. Of those wins, 98 (27.0%) cleared a fixed highlight threshold. The win-only control recorded 103 highlights in 371 wins. Ironclad gained three highlights while Silent lost eight. This remains an experimental policy below the goal of more than 70%. These are proxy measurements. Human satisfaction and transfer to human players remain untested.

| Policy | Wins | High / wins | High / starts | Ironclad boss fights | Pool ≤8 | Cycle | Sustained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | 371/512 (72.5%) | 103/371 (27.8%) | 103/512 (20.1%) | 400 | 2 | 0 | 0 |
| JoyRM 12 | 381/512 (74.4%) | 106/381 (27.8%) | 106/512 (20.7%) | 396 | 1 | 0 | 0 |
| JoyRM 13 | 363/512 (70.9%) | 98/363 (27.0%) | 98/512 (19.1%) | 400 | 2 | 0 | 0 |

The final four columns count Ironclad boss fights in wins. A cycle requires an original card to contribute twice, with an extra draw in between, during a continuous post-exhaust interval with at most eight active cards. The size threshold is for analysis only.

| Set | Role | Policy | Wins | High / wins | High / starts | Wins with J ≥ .70 | Mean R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | Ironclad | Win only | 107/128 (83.6%) | 34/107 (31.8%) | 34/128 (26.6%) | 0 | 0.1592 |
| A | Ironclad | JoyRM 12 | 100/128 (78.1%) | 33/100 (33.0%) | 33/128 (25.8%) | 0 | 0.1473 |
| A | Ironclad | JoyRM 13 | 97/128 (75.8%) | 33/97 (34.0%) | 33/128 (25.8%) | 0 | 0.1432 |
| B | Ironclad | Win only | 93/128 (72.7%) | 27/93 (29.0%) | 27/128 (21.1%) | 0 | 0.1261 |
| B | Ironclad | JoyRM 12 | 98/128 (76.6%) | 27/98 (27.6%) | 27/128 (21.1%) | 0 | 0.1354 |
| B | Ironclad | JoyRM 13 | 103/128 (80.5%) | 31/103 (30.1%) | 31/128 (24.2%) | 0 | 0.1467 |
| A | Silent | Win only | 90/128 (70.3%) | 22/90 (24.4%) | 22/128 (17.2%) | 1 | 0.2044 |
| A | Silent | JoyRM 12 | 91/128 (71.1%) | 27/91 (29.7%) | 27/128 (21.1%) | 1 | 0.1988 |
| A | Silent | JoyRM 13 | 89/128 (69.5%) | 15/89 (16.9%) | 15/128 (11.7%) | 0 | 0.1948 |
| B | Silent | Win only | 81/128 (63.3%) | 20/81 (24.7%) | 20/128 (15.6%) | 2 | 0.1799 |
| B | Silent | JoyRM 12 | 92/128 (71.9%) | 19/92 (20.7%) | 19/128 (14.8%) | 1 | 0.2017 |
| B | Silent | JoyRM 13 | 74/128 (57.8%) | 19/74 (25.7%) | 19/128 (14.8%) | 1 | 0.1699 |
| A | overall | Win only | 197/256 (77.0%) | 56/197 (28.4%) | 56/256 (21.9%) | 1 | 0.1818 |
| A | overall | JoyRM 12 | 191/256 (74.6%) | 60/191 (31.4%) | 60/256 (23.4%) | 1 | 0.1731 |
| A | overall | JoyRM 13 | 186/256 (72.7%) | 48/186 (25.8%) | 48/256 (18.8%) | 0 | 0.1690 |
| B | overall | Win only | 174/256 (68.0%) | 47/174 (27.0%) | 47/256 (18.4%) | 2 | 0.1530 |
| B | overall | JoyRM 12 | 190/256 (74.2%) | 46/190 (24.2%) | 46/256 (18.0%) | 1 | 0.1686 |
| B | overall | JoyRM 13 | 177/256 (69.1%) | 50/177 (28.2%) | 50/256 (19.5%) | 1 | 0.1583 |

Panels A and B contain 128 A10 openings per character each in simulator v0.111.0. All three policies share training data, initial weights, optimizer budget and evaluation openings. Both panels have been used in development. The 1,000-start panel per character remains reserved. The fixed [Pulse](spirejoy/pulse_reward.py) thresholds are 0.7694 for Ironclad and 0.7559 for Silent. This benchmark shares some event types with the training rules. All three policies use JoyRM 13 for the final two columns.

JoyRM 13 policy minus Win only, with 95% intervals from 5,000 paired resamples of openings. Each resample keeps both roles together. The first three columns use percentage points.

| Set | Win rate | High / wins | High / starts | Mean payment |
| --- | --- | --- | --- | --- |
| A | -4.30 [-8.59, -0.39] | -2.62 [-8.89, +3.73] | -3.12 [-7.81, +1.56] | -0.0128 [-0.0260, +0.0002] |
| B | +1.17 [-3.52, +5.86] | +1.24 [-5.69, +7.86] | +1.17 [-3.91, +5.86] | +0.0052 [-0.0075, +0.0176] |

## Architecture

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

        MODEL 2    JoyRM 13 · independent terminal evaluator

        [final deck] [boss 1 events] [boss 2 events] [instance IDs]
                 [draw / spend / discard / hit / block / burn]
                                   │
                      Resource paths + damage ledger
                 ┌─────────────────┴──────────────────┐
         P   output share, active turns,      S   strength, burst,
             overlap across fights                exhaust, discard,
         C   resources turned into outcomes       poison, shivs
         E   productive returns                       │
                 └─────────────────┬──────────────────┘
            J = min(1, .50 P + .25 C + .25 E + .15 max(S))
                                   │
               [terminal win W]  →  R = W (.10 + .90 J²)
                                 │
                    one payment per completed game
                                 │
          clipped PPO + KL for both towers, comparisons for draft,
                       then a constrained draft readout fit
```

The first three shared blocks are frozen. Both fourth blocks, their output norms, fusion and readouts train together. State and option tokens query the full visible sequence. The two characters share 2,001,664 trainable parameters. The policy sees public numerical features and entity IDs with partial structural information. The judge has a separate role catalog and uses the final simulator events only after the game.

## Terminal payment

Output measures the concentration of effective damage by mechanism. Engine weights each mechanism by its coverage over turns. Realization measures overlap of those damage shares across the two fights. Conversion measures linked damage and block actually used. Reuse requires the same card instance to contribute again after a redraw within the current or following turn.

```text
P       = .45 Output + .30 Engine + .25 Realization
General = .50 P + .25 Conversion + .25 Reuse
Bonus   = .15 max(Strength, Burst, Exhaust cycle, Discard cycle, Poison, Shivs)
J       = min(1, General + Bonus)
R       = Win × (.10 + .90 J²)
```

Each style is averaged across fights before taking the maximum. Exhaust credit depends on downstream damage or productive draws and reuse after active exhausts. Strength requires a positive matched damage change. No direct points depend on HP, deck size, skips, the acquisition of named cards or human decisions. Repeated idle cards and missing complements are diagnostic.

| Disabled | All ΔR | Ironclad ΔR | Silent ΔR | Flips / 960 |
| --- | --- | --- | --- | --- |
| Output | 0.0344 | 0.0124 | 0.0619 | 13 |
| Engine | 0.0407 | 0.0182 | 0.0687 | 16 |
| Realization | 0.0172 | 0.0041 | 0.0335 | 13 |
| Conversion | 0.0616 | 0.0433 | 0.0843 | 52 |
| Reuse | 0.0199 | 0.0213 | 0.0182 | 56 |
| Style | 0.0387 | 0.0216 | 0.0602 | 17 |

Mean payment drop after setting each term to zero on the same 1,431 winning simulator trajectories. Effects overlap. The final column counts strict reversals of menu preferences. On 109 held pairs where both routes win and only one clears Pulse, JoyRM 13 ranks that route higher 89 times. These observations share 31 openings. They measure agreement with a rule, with no human labels.

**Limitations.** Burst leads 668 of 794 Ironclad training wins. Only 71 of 1,183 boss fights with supported strength hits have a matched increase. Of 196 Silent wins with positive discard-cycle credit, 193 have a higher shiv score. The [support audit](spirejoy/joy13_support.py) finds 54 boss fights with productive automatic plays and no associated direct damage. These plays may still contribute to conversion, but they get zero discard-style credit. Unobserved links can depress the score.

[A human Ironclad recording](https://www.bilibili.com/video/BV1tWPnzwES2/?t=8) shows repeated 13-point changes within a single turn. That observation motivated a check for rapid reuse. The simulator can verify physical instance IDs which are ambiguous in footage. No creator actions or audience reactions enter training.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. Both characters contribute equal mass per type. For natural trajectories a four-fold ridge baseline uses states from other openings within each character and decision type. For interventions the baseline is the mean outcome of the other two random continuations with the same opening, decision index and forced action. Normalization is separate by source, character and decision type. The two towers share the resulting trajectory contrast before normalization. The residual still covers all subsequent decisions, so it cannot say which action made the difference.

```text
y    = W for Win only, R for JoyRM 13
b₀   = cross-fitted prediction for natural starts
       mean of the other two returns within a forced choice for forks
A    = (y − b₀) / RMS(y − b₀)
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

We compare all four options at 160 simulator menus. Every menu gets three training streams, with four extra streams each at 18 menus chosen by variability of earlier win differences. This yields 2,208 training and 784 reserved continuations. [Selection for 72 menus](spirejoy/canopy_collect.py) prioritizes missing effect combinations in public states before seeing the outcomes. [A further 16](spirejoy/tandem_collect.py) prioritize underrepresented functional combinations with stronger support already in the deck. Every eligible action, including skip, receives equal trials at each selected menu. This intervention changes the menu distribution. The [comparison target](spirejoy/chord_loss.py) averages a bounded payment contrast from the same state.

```text
d      = payment_i − payment_j
target = 0.5 + 0.5 × mean[d / (|d| + 0.25 × (payment_i + payment_j))]
         a double loss contributes zero inside the mean
x, y   = parent and current logits, divided by 2.5 and centered by menu
u      = y − x × dot(x, y) / dot(x, x)   over all legal entries
menu   = mean over i < j of BCE(sigmoid(u_i − u_j), target)
```

Only changing the common scale of all logits cannot improve this menu loss. The [final readout fit](spirejoy/CHORD_METHODS.md#final-constrained-fit) targets the original margin plus twice the log odds of the comparison. It fixes the pooled old-logit slope at one over the 14,259 sampled reward menus and constrains KL. The deployed architecture is unchanged by this training step.

## Build behavior

| Role | Policy | Size | Skip | Used | Idle F | Net STR | P | C | E | Attributed to a mechanism |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Win only | 33.3 | 1280/5691 (22.5%) | 59.9% | 0.287 | +15.0 | 0.140 | 0.446 | 0.187 | 0.128 |
| Ironclad | JoyRM 12 | 33.9 | 1164/5704 (20.4%) | 62.2% | 0.269 | +14.6 | 0.146 | 0.455 | 0.182 | 0.134 |
| Ironclad | JoyRM 13 | 34.9 | 988/5692 (17.4%) | 60.6% | 0.308 | +14.8 | 0.147 | 0.472 | 0.181 | 0.134 |
| Silent | Win only | 36.1 | 1089/5330 (20.4%) | 65.6% | 0.250 | +3.4 | 0.420 | 0.494 | 0.102 | 0.399 |
| Silent | JoyRM 12 | 35.9 | 1098/5312 (20.7%) | 64.2% | 0.240 | +3.2 | 0.410 | 0.484 | 0.104 | 0.389 |
| Silent | JoyRM 13 | 36.3 | 1018/5316 (19.1%) | 65.7% | 0.224 | +3.7 | 0.423 | 0.495 | 0.093 | 0.406 |

Skip covers all runs. Other measures use wins. Size refers to the final deck. Used is the share of draws played, discarded or exhausted within the turn. Idle F measures repeated missed opportunities. Net STR measures the mean change in strength per boss fight. The last column gives the mean share of damage assigned to a recognized mechanism.

## Pick rates

| Card | Community | Instinct A | Win only | JoyRM 12 | JoyRM 13 |
| --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 16/170 (9.4%) | 10/169 (5.9%) | 17/169 (10.1%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 8/75 (10.7%) | 9/79 (11.4%) | 6/75 (8.0%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 73/93 (78.5%) | 83/102 (81.4%) | 73/96 (76.0%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 24/166 (14.5%) | 37/153 (24.2%) | 38/155 (24.5%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/76 (0.0%) | 0/71 (0.0%) | 0/69 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/79 (0.0%) | 1/87 (1.1%) | 0/79 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/84 (0.0%) | 1/83 (1.2%) | 0/87 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 67/81 (82.7%) | 65/77 (84.4%) | 62/73 (84.9%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 61/158 (38.6%) | 55/147 (37.4%) | 73/155 (47.1%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 176/428 (41.1%) | 173/407 (42.5%) | 172/412 (41.7%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 32/76 (42.1%) | 30/72 (41.7%) | 30/77 (39.0%) |

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 solo runs. Each rate divides picks by menus offering that card, excluding shops. Instinct uses panel A. Trained policies pool A and B. Versions, routes and survival may differ. On matched states the current policy changed its top pick relative to Win only in 140/1,044 Ironclad menus and 69/1,010 Silent menus. Community rates play no role in training.

## Local evaluation

Build the standalone scorer from the spirejoy directory. A deck alone provides structural diagnostics. To score a win, supply a complete trace including both boss fights.

```sh
uv run --locked python -c "from joy13_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/joy13/JoyRM-13.pyz --pretty
```

The separate Apple Silicon policy bundle includes both policies, the simulator, scorer, local viewers and sample inputs. Open rewards.html to change score components for a recorded run. The viewer keeps all actions fixed. From that extracted folder, run the following commands with fresh output paths.

```sh
uv run --no-project python joy13_play.py Ironclad 97130010 --trace game.jsonl --loops loops.json
uv run --no-project python joy13_play.py Silent 97130000 --policy binary
uv run --no-project python -I -S JoyRM-13.pyz game.jsonl --pretty
```

See the [reproduction notes](spirejoy/JOY13.md) for required local simulation caches. Policy weights, playthrough logs and video clips remain local.
