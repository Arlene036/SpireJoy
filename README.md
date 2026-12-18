# SpireJoy · Cadence and JoyRM 12

**Cadence** learns to build a deck and play it in combat. Ironclad and Silent share the policy. **JoyRM 12** scores the final deck and both Act 3 boss fights, then makes one payment per run. It is an independent, deterministic program. Every action used for policy training comes from simulation.

[Model and evaluation report](spirejoy/CADENCE.md) · [Reward guide](spirejoy/JOYRM12.md) · [Scorer](spirejoy/joyrm/cadence.py) · [Training](spirejoy/cadence_fit.py) · [Aggregate data](spirejoy/results/cadence.json)

## Paired results

| Policy | Wins | High / wins | High / starts | Ironclad boss fights | Pool ≤8 | Cycle | Sustained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | 371/512 (72.5%) | 103/371 (27.8%) | 103/512 (20.1%) | 400 | 2 | 0 | 0 |
| Cadence | 381/512 (74.4%) | 106/381 (27.8%) | 106/512 (20.7%) | 396 | 1 | 0 | 0 |

Each policy played 512 starts across two development panels. The last four columns count individual Ironclad boss fights on wins. The Pulse high-win fraction remains below the target of more than 70% of wins. No human ratings or learning-transfer tests have been collected for this policy.

| Set | Role | Policy | Wins | High / wins | High / starts | Wins with J ≥ .70 | Mean R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | Ironclad | Win only | 107/128 (83.6%) | 34/107 (31.8%) | 34/128 (26.6%) | 34 | 0.3659 |
| A | Ironclad | Cadence | 100/128 (78.1%) | 33/100 (33.0%) | 33/128 (25.8%) | 28 | 0.3375 |
| B | Ironclad | Win only | 93/128 (72.7%) | 27/93 (29.0%) | 27/128 (21.1%) | 23 | 0.3062 |
| B | Ironclad | Cadence | 98/128 (76.6%) | 27/98 (27.6%) | 27/128 (21.1%) | 25 | 0.3226 |
| A | Silent | Win only | 90/128 (70.3%) | 22/90 (24.4%) | 22/128 (17.2%) | 10 | 0.2525 |
| A | Silent | Cadence | 91/128 (71.1%) | 27/91 (29.7%) | 27/128 (21.1%) | 7 | 0.2538 |
| B | Silent | Win only | 81/128 (63.3%) | 20/81 (24.7%) | 20/128 (15.6%) | 7 | 0.2284 |
| B | Silent | Cadence | 92/128 (71.9%) | 19/92 (20.7%) | 19/128 (14.8%) | 10 | 0.2493 |
| A | overall | Win only | 197/256 (77.0%) | 56/197 (28.4%) | 56/256 (21.9%) | 44 | 0.3092 |
| A | overall | Cadence | 191/256 (74.6%) | 60/191 (31.4%) | 60/256 (23.4%) | 35 | 0.2957 |
| B | overall | Win only | 174/256 (68.0%) | 47/174 (27.0%) | 47/256 (18.4%) | 30 | 0.2673 |
| B | overall | Cadence | 190/256 (74.2%) | 46/190 (24.2%) | 46/256 (18.0%) | 35 | 0.2860 |

Panels A and B each contain 128 A10 openings per character in simulator v0.111.0. Panel A is reused and B is fresh. The two policies use the same openings and make independent decisions. Original Instinct won 202 of 256 on A, with 56 high wins. Win only matches the training data, starting weights and update budget. A high win meets the fixed [Pulse](spirejoy/pulse_reward.py) threshold of 0.7694 for Ironclad or 0.7559 for Silent. Pulse shares event types with the training judge. The separate column for J ≥ .70 reports self-assessment by the training rules. The formal 1,000 starts per character remain reserved.

Cadence minus Win only, with 95% intervals from 5,000 paired resamples of openings. Both roles stay together. Rates are in percentage points.

| Set | Win rate | High / wins | High / starts | Mean payment |
| --- | --- | --- | --- | --- |
| A | -2.34 [-7.42, +2.34] | +2.99 [-3.24, +9.40] | +1.56 [-3.12, +6.64] | -0.0135 [-0.0380, +0.0107] |
| B | +6.25 [+0.78, +12.11] | -2.80 [-10.39, +4.67] | -0.39 [-6.25, +5.08] | +0.0186 [-0.0071, +0.0457] |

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

        MODEL 2    JoyRM 12 · independent terminal evaluator

             [final deck]    [boss 1 events]    [boss 2 events]
                  │           [Strength at each event]   │
                  │           [instance IDs, transfers]  │
                  │           [status before / after]    │
                  │           [target, instance, amount] │
                  ├── role coverage ──────────┐          │
                  └── engine candidates ──┐   │          │
                                          ▼   ▼          ▼
                  P confirmed core plays     C direct + delayed links
                  D unresolved role gap      U early impact
                  E supported returns            S retained growth
                                 │
                      B₀ = .35 P + .30 C + .35 U
                B = 1 − (1−B₀)(1−.25 E)(1−.25 S) − .08 P D
                                 │
              X recurring pairs        Y rapid redraw / resource relay
                   J = B + (1 − B)(.15 X + .80 Y)
                                 │
               [terminal win W]  →  R = W (.10 + .90 J²)
                                 │
                    one payment per completed game
                                 │
          clipped PPO + KL for both towers, comparisons for draft,
                       then a constrained draft readout fit
```

The first three shared blocks are frozen. Both fourth blocks, their output norms, fusion and readouts train together. State and option tokens query the full visible sequence. The two characters share 2,001,664 trainable parameters. The policy sees public numerical features and entity IDs with partial structural information. The judge has a separate role catalog and uses the final simulator events only after the game.

## What earns reward

Only a win earns a payment. A core combination must appear in the final deck and have observable support in a boss fight. P counts realized core use, C measures the effective damage associated with direct and delayed resource links, and U measures payoff in the first six turns. E measures damage after supported redraws. S credits retained strength used on later hits by another card. D flags a component missing a functional partner and unused in both fights. X measures overlap in the pairs of cards that delivered results across fights.

Y measures the better of a productive redraw of the same physical copy and a resource chain with at least two links. Take the best two-turn window per path in each fight, then average the two fight maxima. The window must have effective damage. Repeated use and the fraction of draws that contribute on the same turn improve its score. Marks for repeated idle cards are diagnostic. No direct points depend on a card name, final HP, skip, deck size, exhaust count or human actions. The finite set of recognized effects can still favor easier-to-detect play styles.

| Term | Wins affected | Mean ΔR | Ironclad ΔR | Silent ΔR | Pair flips | Disjoint maxima | Advantage flips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P Core realized | 1231 | +0.17828 | +0.16749 | +0.19174 | 79 | 19 | 90 |
| C Linked damage | 1419 | +0.10033 | +0.08965 | +0.11365 | 34 | 17 | 46 |
| U Early impact | 1172 | +0.06029 | +0.06167 | +0.05858 | 38 | 15 | 42 |
| Y Fast flow | 1003 | +0.03325 | +0.04557 | +0.01790 | 35 | 17 | 38 |
| E Supported hits | 1194 | +0.01860 | +0.02650 | +0.00877 | 13 | 7 | 24 |
| S Strength used | 725 | +0.00925 | +0.01641 | +0.00033 | 8 | 0 | 8 |
| X Recurring pairs | 1016 | +0.01607 | +0.02220 | +0.00844 | 12 | 2 | 14 |
| D Missing support | 3 | -0.00008 | -0.00004 | -0.00013 | 0 | 0 | 0 |

Mean ΔR is the average full payment minus payment with one field set to zero over 1,431 winning simulator trajectories. Effects overlap. The final three columns count strict preference reversals in 960 comparisons, changes to a disjoint set of best mean options in 160 menus, and advantage sign reversals in 1,056 continuations. These are fixed-trajectory sensitivity checks.

[A human Ironclad recording](https://www.bilibili.com/video/BV1tWPnzwES2/?t=8) shows repeated 13-point changes within a single turn. That observation motivated a check for rapid reuse. The simulator can verify physical instance IDs which are ambiguous in footage. No creator actions or audience reactions enter training.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. Both characters contribute equal mass per type. For natural trajectories a four-fold ridge baseline uses states from other openings within each character and decision type. For interventions the baseline is the mean outcome of the other two random continuations with the same opening, decision index and forced action. Normalization is separate by source, character and decision type. The two towers share the resulting trajectory contrast before normalization. The residual still covers all subsequent decisions, so it cannot say which action made the difference.

```text
y    = W for Win only, R for Cadence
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

## Combat deck compression

| Set | Policy | Fight | N | Initial | Exhaust events | Original copies exhausted | Last pool | Ever ≤8 | Extra draw after | Cycle | Sustained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Win only | Boss 1 | 107 | 33.26 | 12.58 | 9.61 | 29.36 | 1 | 0 | 0 | 0 |
| A | Win only | Boss 2 | 107 | 33.26 | 13.51 | 10.13 | 29.07 | 1 | 1 | 0 | 0 |
| A | Cadence | Boss 1 | 100 | 33.84 | 13.42 | 10.41 | 29.89 | 0 | 0 | 0 | 0 |
| A | Cadence | Boss 2 | 100 | 33.84 | 13.43 | 10.52 | 30.75 | 0 | 0 | 0 | 0 |
| B | Win only | Boss 1 | 93 | 33.25 | 12.72 | 9.48 | 31.28 | 0 | 0 | 0 | 0 |
| B | Win only | Boss 2 | 93 | 33.25 | 11.40 | 9.03 | 30.04 | 0 | 0 | 0 | 0 |
| B | Cadence | Boss 1 | 98 | 33.95 | 13.50 | 10.03 | 29.56 | 1 | 0 | 0 | 0 |
| B | Cadence | Boss 2 | 98 | 33.95 | 12.66 | 9.53 | 31.96 | 0 | 0 | 0 | 0 |

The first four measurements after the fight count are means. The remaining columns count fights. The last pool sums the hand, draw pile and discard pile at the final stable decision. A cycle requires a pool of at most eight after an original card was exhausted, then two useful plays of the same original copy separated by an additional draw within that small pool. A sustained cycle requires useful returns across multiple turns, including an extra draw. This audit does not enter training.

In 1588 Ironclad training fights, 914 scored for flow. Only 2 met the strict small-cycle test and 1 of those had a qualifying extra redraw inside the selected redraw window. Short chains can score in large decks. These continuations share opening histories.

## Build behavior

| Set | Role | Policy | Deck | Skip | Used | Δ STR | Both | X | Shuffled | F | Y |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Ironclad | Win only | 33.26 | 673/2888 (23.3%) | 60.8% | +14.8 | 75/107 | 0.358 | 0.154 | 0.282 | 0.152 |
| A | Ironclad | Cadence | 33.84 | 607/2865 (21.2%) | 62.8% | +14.8 | 65/100 | 0.339 | 0.150 | 0.243 | 0.151 |
| B | Ironclad | Win only | 33.25 | 607/2803 (21.7%) | 58.8% | +15.3 | 58/93 | 0.350 | 0.155 | 0.294 | 0.137 |
| B | Ironclad | Cadence | 33.95 | 557/2839 (19.6%) | 61.6% | +14.4 | 66/98 | 0.329 | 0.154 | 0.295 | 0.141 |
| A | Silent | Win only | 36.08 | 529/2673 (19.8%) | 65.9% | +3.3 | 57/90 | 0.139 | 0.079 | 0.233 | 0.061 |
| A | Silent | Cadence | 35.88 | 557/2674 (20.8%) | 64.2% | +3.2 | 60/91 | 0.128 | 0.068 | 0.235 | 0.046 |
| B | Silent | Win only | 36.10 | 560/2657 (21.1%) | 65.3% | +3.6 | 54/81 | 0.112 | 0.067 | 0.269 | 0.049 |
| B | Silent | Cadence | 35.83 | 541/2638 (20.5%) | 64.2% | +3.2 | 56/92 | 0.132 | 0.079 | 0.245 | 0.060 |

Deck size, same-turn use, net Strength, repeated core and component means are conditional on a win. Skip uses all reward menus. Use includes play, discard and exhaust. Shuffled X permutes linked card names in the second encounter 64 times. F tracks repeated idle draws and has no price. In 28 paired tests of discard support, Master Planner rose in predicted probability 23 times and led zero menus. The policy has yet to demonstrate reliable use of this engine.

## Pick rates

| Card | Community | Instinct A | Win only A | Cadence A | Win only B | Cadence B |
| --- | --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 7/82 (8.5%) | 4/78 (5.1%) | 9/88 (10.2%) | 6/91 (6.6%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 3/25 (12.0%) | 3/29 (10.3%) | 5/50 (10.0%) | 6/50 (12.0%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 37/50 (74.0%) | 42/55 (76.4%) | 36/43 (83.7%) | 41/47 (87.2%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 10/83 (12.0%) | 17/75 (22.7%) | 14/83 (16.9%) | 20/78 (25.6%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/33 (0.0%) | 0/32 (0.0%) | 0/43 (0.0%) | 0/39 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 1/48 (2.1%) | 0/34 (0.0%) | 0/39 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/42 (0.0%) | 0/42 (0.0%) | 0/42 (0.0%) | 1/41 (2.4%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 39/45 (86.7%) | 36/44 (81.8%) | 28/36 (77.8%) | 29/33 (87.9%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 28/82 (34.1%) | 27/76 (35.5%) | 33/76 (43.4%) | 28/71 (39.4%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 92/221 (41.6%) | 91/211 (43.1%) | 84/207 (40.6%) | 82/196 (41.8%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 17/42 (40.5%) | 15/37 (40.5%) | 15/34 (44.1%) | 15/35 (42.9%) |

[Community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 solo runs. Each rate divides picks by menus offering the card, excluding shops. Versions, routes and survival may differ. On shared states Cadence changed the top pick relative to Win only in 129/1,044 Ironclad menus and 75/1,010 Silent menus. Community frequencies play no role in training.

## Local evaluation

Build the standalone scorer from the spirejoy directory. A deck alone provides structural diagnostics. To score a win, supply a complete trace including both boss fights.

```sh
uv run --locked python -c "from cadence_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/cadence/JoyRM-12.pyz --pretty
```

The separate Apple Silicon policy bundle includes both policies, the simulator, scorer, local viewers and sample inputs. Open rewards.html to change score components for a recorded run. The viewer keeps all actions fixed. From that extracted folder, run the following commands with fresh output paths.

```sh
uv run --no-project python cadence_play.py Ironclad 97130010 --trace game.jsonl --loops loops.json
uv run --no-project python cadence_play.py Silent 97130000 --policy binary
uv run --no-project python -I -S JoyRM-12.pyz game.jsonl --pretty
```

See the [reproduction notes](spirejoy/CADENCE.md) for required local simulation caches. Policy weights, playthrough logs and video clips remain local.
