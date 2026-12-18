# SpireJoy 17 · Joint policy and JoyRM 16

SpireJoy trains a single policy for Ironclad and Silent with separate build and combat towers. An independent program scores the completed run from the deck and both Act 3 boss records. The policy receives a single scalar payment per run. All training trajectories come from simulation. Human gameplay informs the rule design only.

[Policy report](spirejoy/JOY17.md) · [Reward guide](spirejoy/JOYRM16.md) · [Scorer](spirejoy/joyrm/joy16.py) · [Training](spirejoy/joy17_fit.py) · [Aggregate results](spirejoy/results/joy17.json)

## Results

Joy17 won 366/512 (71.5%) of the evaluation starts. The fixed [Pulse scorer](spirejoy/pulse_reward.py) flagged 92/366 (25.1%) of its wins, or 92/512 (18.0%) of starts. The target is over 70% of wins. Human enjoyment and learning transfer are untested. This is a research checkpoint. The live advisor remains unchanged.

| Role | Training objective | Win rate | Highlights / wins | Highlights / starts |
| --- | --- | --- | --- | --- |
| Ironclad | Win + entropy | 200/256 (78.1%) | 56/200 (28.0%) | 56/256 (21.9%) |
| Ironclad | Joy17 | 199/256 (77.7%) | 63/199 (31.7%) | 63/256 (24.6%) |
| Silent | Win + entropy | 170/256 (66.4%) | 39/170 (22.9%) | 39/256 (15.2%) |
| Silent | Joy17 | 167/256 (65.2%) | 29/167 (17.4%) | 29/256 (11.3%) |
| Both | Win + entropy | 370/512 (72.3%) | 95/370 (25.7%) | 95/512 (18.6%) |
| Both | Joy17 | 366/512 (71.5%) | 92/366 (25.1%) | 92/512 (18.0%) |

The policies share a starting checkpoint, simulated training set, update budget and evaluation openings. Both choose the highest legal logit. Two development panels each contain 128 A10 starts per role in simulator v0.111.0. These panels are separate from training and have been used for research before. The final 1,000 openings per role remain reserved. Pulse uses thresholds of 0.7694 and 0.7559 for Ironclad and Silent. It shares some observations with the training rules. Both objectives use an entropy coefficient of 0.02 during PPO.

| Joy17 minus Win + entropy | Win rate | Highlights / wins | Highlights / starts |
| --- | --- | --- | --- |
| Ironclad | -0.39 [-5.08, +4.30] | +3.66 [-3.47, +10.56] | +2.73 [-3.12, +8.20] |
| Silent | -1.17 [-5.47, +3.12] | -5.58 [-12.38, +0.99] | -3.91 [-8.59, +0.39] |
| Both | -0.78 [-3.71, +2.15] | -0.54 [-5.47, +4.17] | -0.59 [-4.10, +2.93] |

Differences are percentage points with paired 95% bootstrap intervals over 5,000 resamples. Both roles and policies stay together within each opening, stratified by panel.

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

        MODEL 2    JoyRM 16 · independent terminal evaluator

        [final deck] [boss 1 events] [boss 2 events] [instance IDs]
                 [draw / spend / discard / hit / block / burn]
         [resource caller] [card instance] [power] [relic slot]
                                   │
                      Resource paths + damage ledger
                 ┌─────────────────┴──────────────────┐
         P   output share, active turns,      S   strength, burst,
             recurring links, overlap             exhaust, discard,
         C   resources turned into outcomes       poison, shivs
         E   productive returns                       │
                 └─────────────────┬──────────────────┘
            J = min(1, .50 P + .25 C + .25 E + .15 max(S))
                                   │
               [terminal win W]  →  R = W (.10 + .90 J²)
                                   │
                    one payment per completed game
                                   │
          PPO + KL − 0.02 × entropy, draft comparisons,
                       then a constrained draft readout fit
```

The first three shared blocks are frozen. Both fourth blocks, their output norms, fusion and readouts train together. State and option tokens query the full visible sequence. The two characters share 2,001,664 trainable parameters. The policy sees public numerical features and entity IDs with partial structural information. The judge has a separate role catalog and uses the final simulator events only after the game.

## Terminal payment

Output measures the concentration of effective damage by mechanism. Engine weights each mechanism by its coverage over turns. Realization measures overlap of those damage shares across the two fights. Conversion measures linked damage and block actually used. Reuse requires the same card instance to contribute again after a redraw within the current or following turn.

```text
P       = .30 Output + .25 Engine + .25 Synergy + .20 Realization
General = .50 P + .25 Conversion + .25 Reuse
Bonus   = .15 max(Strength, Burst, Exhaust cycle, Discard cycle, Poison, Shivs)
J       = min(1, General + Bonus)
R       = Win × (.10 + .90 J²)
```

Style scores average the two battles before taking the maximum. The judge follows resource transfers to effective damage, sourced delayed effects and block actually absorbed. Total block credit is capped at half the effective damage. Matched hits provide evidence for strength gains. For unmatched supported hits the scorer discounts the estimated contribution by half. The evaluator records estimates separately. Exhaust credit requires an outcome or productive reuse after compression. No direct reward depends on HP, deck size, skips, human decisions, community rates or picking particular cards.

### What counts as synergy

The [event ledger](spirejoy/joyrm/lineage.py) follows extra draws and energy to the actions that use them. It separates the current play from the source of a nested resource transfer. An identifiable relic slot or uniquely sourced power can participate. Multiple indistinguishable powers can contribute to conversion as a group. An unknown provider receives no individual attribution.

A qualifying path connects at least two distinct original components to effective damage. The same upstream instance must participate in a qualifying path on at least two output turns. The downstream beneficiary can change. Count each qualifying damage packet once, divide by total effective damage and take the square root. Average this score across the two fights. Conversion and reuse can overlap with these events. Missing links can lower the score. Observed connections alone cannot identify causal interaction or irreplaceable components.

A [human Ironclad run at 29m01s](https://www.bilibili.com/video/BV12f5v6SEBo/?t=1741) shows a nearly empty hand filling again. The evaluation distinguishes created cards from productive returns by tracking individual instances. A [human Silent run at 30m18s](https://www.bilibili.com/video/BV1ZRPfzsEu7/?t=1818) motivates checking what happens after discards. The clips supplied design examples only.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. Both characters contribute equal mass per type. For natural trajectories a four-fold ridge baseline uses states from other openings within each character and decision type. For interventions the baseline is the mean outcome of the other two random continuations with the same opening, decision index and forced action. Normalization is separate by source, character and decision type. The two towers share the resulting trajectory contrast before normalization. The residual still covers all subsequent decisions, so it cannot say which action made the difference.

```text
y    = W for matched control, R for Joy17
b₀   = cross-fitted prediction for natural starts
       mean of the other two returns within a forced choice for forks
A    = (y − b₀) / RMS(y − b₀)
p    = softmax(logits / temperature)
r    = p(action) / p_old(action)
G    = min(r A, clip(r, 0.8, 1.2) A)
PPO  = sum over routes m E[−G + b KL(p_old || p) − .02 H(p)]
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

## What the policy learned

| Role | Objective | Cards in wins | Skips | Same-turn use | Friction | Strength gain | JoyRM per start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Win + entropy | 33.26 | 1286/5679 (22.6%) | 59.9% | 0.282 | +14.85 | 0.1533 |
| Ironclad | Joy17 | 35.25 | 891/5671 (15.7%) | 60.6% | 0.338 | +14.54 | 0.1512 |
| Silent | Win + entropy | 35.96 | 1088/5321 (20.4%) | 65.3% | 0.256 | +3.59 | 0.1335 |
| Silent | Joy17 | 36.32 | 1013/5329 (19.0%) | 64.3% | 0.244 | +3.58 | 0.1324 |

Deck size, usage, friction and net strength describe wins. Usage includes a same-turn play, discard or exhaust. Skips cover all card rewards. JoyRM is evaluated across all starts. No named card is a target. The [analysis](spirejoy/JOY17.md) separates fixed-menu interventions from actual play. In 25 of 28 matched inventory comparisons, a stronger discard package raised the probability of Master Planner. Its rank never improved. In established Act 3 builds with no measured structural gain on offer, Joy17 skipped 20/63 Ironclad and 15/63 Silent rewards. This screen cannot establish whether those builds were sufficient to win.

At inference, temperature scaling preserved the top choice in all 13,200 multi-action test states. Sampling and choosing the most probable action are separate experiments. Only the latter is used for the results above.

### Card reward picks

| Card | Community | Instinct A | Win + entropy | Joy17 |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 14/166 (8.4%) | 17/169 (10.1%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 7/74 (9.5%) | 5/76 (6.6%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 71/91 (78.0%) | 73/91 (80.2%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 25/165 (15.2%) | 35/159 (22.0%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/74 (0.0%) | 0/69 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/77 (0.0%) | 1/80 (1.2%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/83 (0.0%) | 1/84 (1.2%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 65/79 (82.3%) | 62/73 (84.9%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 61/157 (38.9%) | 64/156 (41.0%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 174/424 (41.0%) | 171/415 (41.2%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 32/75 (42.7%) | 31/78 (39.7%) |

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 solo runs. Rates divide picks by offers outside shops. Instinct A uses the first panel. The matched policies pool both panels. Routes, versions and survival can change which cards appear.

## Local evaluation

Build the standalone scorer from the spirejoy directory. A deck alone provides structural diagnostics. To score a win, supply a complete trace including both boss fights and the resource origin records.

```sh
uv run --locked python -c "from joy16_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/joy16/JoyRM-16.pyz --pretty
```

The separate Apple Silicon policy bundle includes four trained policies, the simulator, scorer and local viewers. Open rewards.html to change score components for a recorded run. The viewer keeps all actions fixed. From that extracted folder, run the following commands with fresh output paths.

```sh
uv run --no-project python joy17_play.py Ironclad 97130010 --trace game.jsonl --loops loops.json
uv run --no-project python joy17_play.py Silent 97130000 --policy win17
uv run --no-project python -I -S JoyRM-16.pyz game.jsonl --pretty
```

See the [reproduction notes](spirejoy/JOY17.md) for required local simulation caches. Policy weights, playthrough logs and video clips remain local.
