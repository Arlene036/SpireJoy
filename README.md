# SpireJoy · Joint policy and JoyRM 16

SpireJoy trains a single policy for Ironclad and Silent with separate build and combat towers. An independent program scores the completed run from the deck and both Act 3 boss records. The policy receives a single scalar payment per run. All training trajectories come from simulation. Human gameplay informs the rule design only.

[Policy report](spirejoy/JOY16.md) · [Reward guide](spirejoy/JOYRM16.md) · [Scorer](spirejoy/joyrm/joy16.py) · [Training](spirejoy/joy16_fit.py) · [Aggregate results](spirejoy/results/joy16.json)

## Results

The policy won 370/512 (72.3%) of the evaluation starts. The fixed [Pulse scorer](spirejoy/pulse_reward.py) flagged 102/370 (27.6%) of those wins, or 102/512 (19.9%) of starts. The target is over 70% of wins. The result falls short. Human enjoyment and learning transfer are untested.

| Role | Training objective | Win rate | Highlights / wins | Highlights / starts |
| --- | --- | --- | --- | --- |
| Ironclad | Win only | 200/256 (78.1%) | 61/200 (30.5%) | 61/256 (23.8%) |
| Ironclad | JoyRM 16 | 201/256 (78.5%) | 65/201 (32.3%) | 65/256 (25.4%) |
| Silent | Win only | 171/256 (66.8%) | 42/171 (24.6%) | 42/256 (16.4%) |
| Silent | JoyRM 16 | 169/256 (66.0%) | 37/169 (21.9%) | 37/256 (14.5%) |
| Both | Win only | 371/512 (72.5%) | 103/371 (27.8%) | 103/512 (20.1%) |
| Both | JoyRM 16 | 370/512 (72.3%) | 102/370 (27.6%) | 102/512 (19.9%) |

The policies share a starting checkpoint, simulated training set, update budget and evaluation openings. Both choose the highest legal logit. Two development panels each contain 128 A10 starts per role in simulator v0.111.0. These panels are separate from training and have been used for research before. The final 1,000 openings per role remain reserved. Pulse uses thresholds of 0.7694 and 0.7559 for Ironclad and Silent. It shares some observations with the training rules.

| Difference from Win only | Win rate | Highlights / wins | Highlights / starts |
| --- | --- | --- | --- |
| Ironclad | +0.39 [-4.30, +5.08] | +1.84 [-5.23, +9.14] | +1.56 [-4.30, +7.42] |
| Silent | -0.78 [-5.47, +3.91] | -2.67 [-9.24, +4.03] | -1.95 [-6.26, +2.35] |
| Both | -0.20 [-3.52, +3.12] | -0.20 [-5.03, +4.60] | -0.20 [-3.91, +3.52] |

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
          clipped PPO + KL for both towers, comparisons for draft,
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
y    = W for Win only, R for JoyRM 16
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


## What the policy learned

The [analysis](spirejoy/JOY16.md) distinguishes fixed-start games, fixed-menu interventions and post-training checks. In 12 menus with four actions each, changing both downstream towers changed the winning outcome on seven of 48 paired continuations. Five of 12 menus had disjoint sets of highest-paying actions. One paired random stream per option is insufficient to establish the best choice.

During data collection, only one of 30 continuations after taking Master Planner ended with a dense support package under a conservative screen for discard, draw and energy. The card received a higher probability in the better supplied inventory in 25 of 28 comparisons. Its rank never improved. These post-training card checks have no effect on sampling, payment or loss.

| Role | Policy | Cards in wins | Skip rate | Same-turn use |
| --- | --- | --- | --- | --- |
| Ironclad | Win only | 33.26 | 1280/5691 (22.5%) | 59.9% |
| Ironclad | JoyRM 16 | 35.26 | 880/5677 (15.5%) | 60.6% |
| Silent | Win only | 36.09 | 1089/5330 (20.4%) | 65.6% |
| Silent | JoyRM 16 | 36.25 | 1021/5335 (19.1%) | 64.3% |

Same-turn use counts drawn cards played, discarded or exhausted during the same turn in the two last bosses of winning games. A smaller circulating pool is diagnostic only.

In 402 final-act boss fights from Ironclad victories, the circulating pool fell to at most eight cards after exhausting an original card in five fights. None showed a productive same-instance return from additional draw while the pool stayed that small. The threshold is diagnostic only.

## Pick rates

| Card | Community | Instinct A | Win only | JoyRM 16 |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 16/170 (9.4%) | 16/169 (9.5%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 8/75 (10.7%) | 3/77 (3.9%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 73/93 (78.5%) | 70/88 (79.5%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 24/166 (14.5%) | 38/155 (24.5%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/76 (0.0%) | 0/69 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/79 (0.0%) | 1/81 (1.2%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/84 (0.0%) | 1/85 (1.2%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 67/81 (82.7%) | 63/74 (85.1%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 61/158 (38.6%) | 65/154 (42.2%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 176/428 (41.1%) | 175/423 (41.4%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 32/76 (42.1%) | 30/80 (37.5%) |

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 solo runs. Rates divide picks by offers outside shops. Instinct A uses the first panel. The matched policies pool both panels. Routes, versions and survival can change which cards appear.

## Local evaluation

Build the standalone scorer from the spirejoy directory. A deck alone provides structural diagnostics. To score a win, supply a complete trace including both boss fights and the resource origin records.

```sh
uv run --locked python -c "from joy16_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/joy16/JoyRM-16.pyz --pretty
```

The separate Apple Silicon policy bundle includes both policies, the simulator, scorer, local viewers and sample inputs. Open rewards.html to change score components for a recorded run. The viewer keeps all actions fixed. From that extracted folder, run the following commands with fresh output paths.

```sh
uv run --no-project python joy16_play.py Ironclad 97130010 --trace game.jsonl --loops loops.json
uv run --no-project python joy16_play.py Silent 97130000 --policy binary
uv run --no-project python -I -S JoyRM-16.pyz game.jsonl --pretty
```

See the [reproduction notes](spirejoy/JOY16.md) for required local simulation caches. Policy weights, playthrough logs and video clips remain local.
