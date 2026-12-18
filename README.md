# SpireJoy · Joint policy and JoyRM 14

SpireJoy trains a single policy for Ironclad and Silent with separate build and combat towers. An independent program scores the completed run from the deck and both Act 3 boss records. The policy receives a single scalar payment per run. All training trajectories come from simulation. Human gameplay informs the rule design only.

[Policy report](spirejoy/JOY14.md) · [Reward guide](spirejoy/JOYRM14.md) · [Scorer](spirejoy/joyrm/joy14.py) · [Training](spirejoy/joy14_fit.py) · [Aggregate results](spirejoy/results/joy14.json) · [Frozen-policy component audit](spirejoy/JOY15_PROBE.md)

## Results

The JoyRM 14 policy won 358 of 512 games. A fixed [Pulse](spirejoy/pulse_reward.py) benchmark flagged 100 wins, or 27.9% of wins and 19.5% of starts. Win only had 103 highlights in 371 wins. This experimental policy remains below the goal of more than 70% highlights among wins. Human enjoyment and learning transfer remain untested.

| Policy | Wins | High / wins | High / starts | Ironclad boss fights | Pool ≤8 | Cycle | Sustained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | 371/512 (72.5%) | 103/371 (27.8%) | 103/512 (20.1%) | 400 | 2 | 0 | 0 |
| JoyRM 14 | 358/512 (69.9%) | 100/358 (27.9%) | 100/512 (19.5%) | 400 | 5 | 0 | 0 |

| Role | Policy | Wins | High / wins | High / starts |
| --- | --- | --- | --- | --- |
| Ironclad | Win only | 200/256 (78.1%) | 61/200 (30.5%) | 61/256 (23.8%) |
| Ironclad | JoyRM 14 | 200/256 (78.1%) | 69/200 (34.5%) | 69/256 (27.0%) |
| Silent | Win only | 171/256 (66.8%) | 42/171 (24.6%) | 42/256 (16.4%) |
| Silent | JoyRM 14 | 158/256 (61.7%) | 31/158 (19.6%) | 31/256 (12.1%) |

Two previously used development panels contain 128 simulator v0.111.0 A10 openings per character each, separate from training. Both policies use identical initial weights, data, update budgets and evaluation starts. Each takes the highest scoring legal action. Pulse thresholds are 0.7694 for Ironclad and 0.7559 for Silent. Pulse and the training rules use partly overlapping events. The 1,000 final openings per character remain separate.

Differences from Win only with 95% intervals from 5,000 paired bootstrap samples. Both characters stay together within each opening, stratified by panel. The first three differences use percentage points.

| Reference | Win rate | High / wins | High / starts | Mean payment |
| --- | --- | --- | --- | --- |
| Win only | -2.54 [-5.86, +0.78] | +0.17 [-4.34, +4.69] | -0.59 [-3.91, +2.73] | -0.0071 [-0.0155, +0.0013] |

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

        MODEL 2    JoyRM 14 · independent terminal evaluator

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

Style scores average the two battles before taking the maximum. The judge follows resource transfers to effective damage, sourced delayed effects and block actually absorbed. Total block credit is capped at half the effective damage. Matched hits provide evidence for strength gains. For unmatched supported hits the scorer discounts the estimated contribution by half. The evaluator records estimates separately. Exhaust credit requires an outcome or productive reuse after compression. No direct reward depends on HP, deck size, skips, human decisions, community rates or picking particular cards.

A [human Silent run at 30m18s](https://www.bilibili.com/video/BV1ZRPfzsEu7/?t=1818) shows consecutive discard decisions alongside rising energy and falling enemy health. This informed a test of downstream resource use. The frames do not identify every energy source or give a subjective rating.

| Disabled | All ΔR | Ironclad ΔR | Silent ΔR | Flips / 960 |
| --- | --- | --- | --- | --- |
| Output | 0.0243 | 0.0182 | 0.0320 | 11 |
| Engine | 0.0352 | 0.0284 | 0.0436 | 13 |
| Realization | 0.0113 | 0.0074 | 0.0161 | 16 |
| Conversion | 0.0561 | 0.0484 | 0.0658 | 42 |
| Reuse | 0.0195 | 0.0234 | 0.0147 | 62 |
| Style | 0.0281 | 0.0214 | 0.0365 | 13 |

Each row omits a scoring term while keeping all game effects intact on 1,431 winning training trajectories and reports the mean drop in terminal payment. The effects overlap. Flips count strict reversals among 960 menu pairs. On 109 pairs of winning alternatives where only one reached Pulse, JoyRM 14 favored the highlight in 74 pairs across 31 openings. These pairs use held continuations from training menus.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. Both characters contribute equal mass per type. For natural trajectories a four-fold ridge baseline uses states from other openings within each character and decision type. For interventions the baseline is the mean outcome of the other two random continuations with the same opening, decision index and forced action. Normalization is separate by source, character and decision type. The two towers share the resulting trajectory contrast before normalization. The residual still covers all subsequent decisions, so it cannot say which action made the difference.

```text
y    = W for Win only, R for JoyRM 14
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
| Ironclad | Win only | 33.3 | 1280/5691 (22.5%) | 59.9% | 0.287 | +15.0 | 0.225 | 0.445 | 0.187 | 0.216 |
| Ironclad | JoyRM 14 | 35.1 | 906/5704 (15.9%) | 60.2% | 0.312 | +15.0 | 0.224 | 0.453 | 0.171 | 0.214 |
| Silent | Win only | 36.1 | 1089/5330 (20.4%) | 65.6% | 0.250 | +3.4 | 0.252 | 0.437 | 0.101 | 0.227 |
| Silent | JoyRM 14 | 36.7 | 991/5290 (18.7%) | 64.8% | 0.258 | +3.5 | 0.253 | 0.441 | 0.086 | 0.231 |

Skip rates include losses. Other columns describe wins. Used counts cards played, discarded or exhausted on the draw turn. Idle F records repeated unused opportunities. Net strength is a diagnostic. The last column includes estimated damage attribution.

Across 28 matched context changes, stronger discard support increased the score probability of Master Planner 24 times, but it never became the first choice. A four-fold [readout experiment](spirejoy/joy14_prior.py) varied how much of the original margin was retained. Removing it entirely increased changes from 28 to 94 menus out of 160. The observed change in held highlight wins was −0.63 percentage points, with a 95% interval from −3.77 to +2.56. Each measurement changes one choice with cached continuations.

A [boss replay audit](spirejoy/JOY15_REVIEW.md) reproduced 16 of 16 fights from snapshots taken before entry. Ordered card instances, action scores and the observed event stream matched across 1,072 decisions. No card or relic effect was disabled. Of 316 final boss fights in Silent victories, 312 included an original card with no recorded direct damage on a same-turn resource path to another card’s hit. Such paths help identify candidates for a causal test.

**Discard payoffs.** In 256 Silent runs, the policy took Tactician on 3 of 143 offers and Reflex on 2 of 147. Of 158 winning final decks, none contained Tactician and three contained Reflex. In the 637 winning Silent training trajectories, native discard-triggered energy and draw were observed in only 10 and 9 distinct openings respectively. [Aggregate checks](spirejoy/results/joy15-review.json) separate repeated continuations from distinct starts.

## Pick rates

| Card | Community | Instinct A | Win only | JoyRM 14 |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 16/170 (9.4%) | 20/169 (11.8%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 8/75 (10.7%) | 4/76 (5.3%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 73/93 (78.5%) | 72/95 (75.8%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 24/166 (14.5%) | 38/155 (24.5%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/76 (0.0%) | 0/70 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/79 (0.0%) | 0/80 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/84 (0.0%) | 0/84 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 67/81 (82.7%) | 65/75 (86.7%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 61/158 (38.6%) | 67/158 (42.4%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 176/428 (41.1%) | 171/415 (41.2%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 32/76 (42.1%) | 30/79 (38.0%) |

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 solo runs. Rates divide picks by offers outside shops. Instinct A uses the first panel. The matched policies pool both panels. Routes, versions and survival can change which cards appear.

## Local evaluation

Build the standalone scorer from the spirejoy directory. A deck alone provides structural diagnostics. To score a win, supply a complete trace including both boss fights.

```sh
uv run --locked python -c "from joy14_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/joy14/JoyRM-14.pyz --pretty
```

The separate Apple Silicon policy bundle includes both policies, the simulator, scorer, local viewers and sample inputs. Open rewards.html to change score components for a recorded run. The viewer keeps all actions fixed. From that extracted folder, run the following commands with fresh output paths.

```sh
uv run --no-project python joy14_play.py Ironclad 97130010 --trace game.jsonl --loops loops.json
uv run --no-project python joy14_play.py Silent 97130000 --policy binary
uv run --no-project python -I -S JoyRM-14.pyz game.jsonl --pretty
```

See the [reproduction notes](spirejoy/JOY14.md) for required local simulation caches. Policy weights, playthrough logs and video clips remain local.
