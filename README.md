# SpireJoy · Mesh and JoyRM 11

**Mesh** learns to build a deck and play it in combat. Ironclad and Silent share the policy. **JoyRM 11** scores the final deck and both Act 3 boss fights, then makes one payment per run. It is an independent, deterministic program. Every action used for policy training comes from simulation.

[Model and evaluation report](spirejoy/MESH.md) · [Reward guide](spirejoy/JOYRM11.md) · [Scorer](spirejoy/joyrm/mesh.py) · [Training](spirejoy/mesh_fit.py) · [Aggregate data](spirejoy/results/mesh.json)

## Paired results

| Set | Role | Policy | Wins | High / wins | High / starts | Wins with J ≥ .70 | Mean R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | Ironclad | Win only | 107/128 (83.6%) | 34/107 (31.8%) | 34/128 (26.6%) | 2 | 0.2310 |
| A | Ironclad | Mesh | 103/128 (80.5%) | 34/103 (33.0%) | 34/128 (26.6%) | 0 | 0.2200 |
| B | Ironclad | Win only | 100/128 (78.1%) | 30/100 (30.0%) | 30/128 (23.4%) | 1 | 0.2258 |
| B | Ironclad | Mesh | 102/128 (79.7%) | 28/102 (27.5%) | 28/128 (21.9%) | 1 | 0.2227 |
| A | Silent | Win only | 90/128 (70.3%) | 22/90 (24.4%) | 22/128 (17.2%) | 0 | 0.1443 |
| A | Silent | Mesh | 93/128 (72.7%) | 16/93 (17.2%) | 16/128 (12.5%) | 0 | 0.1500 |
| B | Silent | Win only | 78/128 (60.9%) | 16/78 (20.5%) | 16/128 (12.5%) | 0 | 0.1196 |
| B | Silent | Mesh | 71/128 (55.5%) | 18/71 (25.4%) | 18/128 (14.1%) | 0 | 0.1120 |
| A | overall | Win only | 197/256 (77.0%) | 56/197 (28.4%) | 56/256 (21.9%) | 2 | 0.1877 |
| A | overall | Mesh | 196/256 (76.6%) | 50/196 (25.5%) | 50/256 (19.5%) | 0 | 0.1850 |
| B | overall | Win only | 178/256 (69.5%) | 46/178 (25.8%) | 46/256 (18.0%) | 1 | 0.1727 |
| B | overall | Mesh | 173/256 (67.6%) | 46/173 (26.6%) | 46/256 (18.0%) | 1 | 0.1674 |

A and B are disjoint development sets of 128 starts per character in the v0.111.0 A10 simulator. A is reused and B is fresh. Original Instinct on A won 202 of 256, including 56 high wins. Win only matches the data, initialization and update budget. High means a win meeting the fixed [Pulse](spirejoy/pulse_reward.py) threshold of 0.7694 for Ironclad or 0.7559 for Silent. This measure shares some evidence with the training judge. The target of over 70% high wins among wins remains unmet. Human enjoyment and learning transfer have yet to be measured. The formal panel of 1,000 starts per character remains reserved.

Mesh minus Win only. Rate differences are in percentage points. Intervals use 5,000 paired opening bootstrap samples with both characters together. They exclude retraining variability.

| Set | Win rate | High / wins | High / starts | Mean payment |
| --- | --- | --- | --- | --- |
| A | -0.39 [-5.08, +4.30] | -2.92 [-9.47, +4.11] | -2.34 [-7.81, +3.12] | -0.0026 [-0.0174, +0.0118] |
| B | -1.95 [-6.26, +2.73] | +0.75 [-6.79, +8.19] | +0.00 [-5.09, +5.08] | -0.0053 [-0.0219, +0.0109] |

## Architecture

Brackets represent public tokens. Equivalent copies can share a count. Card tokens include identity, upgrade, enchantment, visible values and partial structured priors. The attention block receives no future pile order or counterfactual outcomes. Three blocks are frozen. Each tower has its own fourth block, fusion and output parameters. Together the towers update 2,001,664 parameters.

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

        MODEL 2    JoyRM 11 · independent terminal evaluator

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
              X link overlap   F repeated missed opportunities
                   J = (.60 B + .40 X)(1 − .30 F)
                                 │
               [terminal win W]  →  R = W (.10 + .90 J²)
                                 │
                    one payment per completed game
                                 │
          clipped PPO + KL for both towers, comparisons for draft,
                       then a constrained draft readout fit
```

## Independent reward model

Core credit P counts observed triggers of the strongest engine. C measures direct and delayed damage from linked actions. U covers useful damage, peak output and consumed block from linked plays in the opening six turns. E requires productive redraws of the same permanent instance. S credits retained strength from a traced source used by a different permanent card. D marks a verified missing role with unused draws in both fights.

X measures how much of the outcome was produced by the same pairs of distinct card identities in both fights. For each fight, attribute a packet of effective damage or consumed block to supported resource, strength or delayed-effect links. Split its amount among eligible pairs. Cap credited block at half the damage. Normalize by damage plus credited block. Sum each pair’s smaller share across fights and take the square root. This can favor repetitive lines and undercount unusual single-fight plays.

F follows ordinary early draws, excluding the final turn, and tracks later play or deliberate discard and exhaust by instance. For each eligible card name take the smaller unused fraction across fights. Exempt verified partners and names already charged by D. If these fractions sum to z, F is z/(2+z). This rule charged 995 of 1,431 training wins and can mistake a sensible reserve for a dead draw. With identical simulated continuations, the judge agreed with Pulse on 61/109 comparisons between two wins with different Pulse outcomes. There are no direct payments for health, deck size, skipping, exhaust count or specific card identities.

A [human Ironclad run at 29:08](https://www.bilibili.com/video/BV1m4QcB5E1j/?t=1748) and [31:03](https://www.bilibili.com/video/BV1m4QcB5E1j/?t=1863) motivated checking whether the same combination can pay off twice. A video observation cannot establish a human preference label.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. Both characters contribute equal mass per type. For natural trajectories a four-fold ridge baseline uses states from other openings within each character and decision type. For interventions the baseline is the mean outcome of the other two random continuations with the same opening, decision index and forced action. Normalization is separate by source, character and decision type. The two towers share the resulting trajectory contrast before normalization. The residual still covers all subsequent decisions, so it cannot say which action made the difference.

```text
y    = W for Win only, R for Mesh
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

| Policy | Fight | N | Initial | Exhaust events | Original copies exhausted | Last pool | Ever ≤8 | Extra draw after | Cycle | Sustained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Win only | Boss 1 | 107 | 33.26 | 12.58 | 9.61 | 29.36 | 1 | 0 | 0 | 0 |
| Win only | Boss 2 | 107 | 33.26 | 13.51 | 10.13 | 29.07 | 1 | 1 | 0 | 0 |
| Mesh | Boss 1 | 103 | 33.88 | 13.17 | 10.08 | 30.87 | 0 | 0 | 0 | 0 |
| Mesh | Boss 2 | 103 | 33.88 | 13.39 | 10.32 | 30.32 | 0 | 0 | 0 | 0 |

Set A, winning Ironclad runs only. The first four measurements after N are per-fight means. The remaining columns count fights. Last pool sums hand, draw and discard at the last stable decision. A cycle requires a pool of 1–8 after exhausting an original card, then a productive play, an extra draw of that same original instance and another productive play while still in range. Sustained adds a productive return on a second turn. This is evidence of reuse. It cannot prove an infinite loop. [Zone observations](spirejoy/mesh_loop.py) and the [alternative score](spirejoy/mesh_shadow.py) are diagnostics only.

## Build behavior

| Set | Role | Policy | Deck | Skip | Used | Δ STR | Both | X | Shuffled | F |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Ironclad | Win only | 33.26 | 673/2888 (23.3%) | 60.8% | +14.8 | 75/107 | 0.358 | 0.154 | 0.282 |
| A | Ironclad | Mesh | 33.88 | 583/2902 (20.1%) | 62.0% | +14.0 | 70/103 | 0.344 | 0.149 | 0.249 |
| B | Ironclad | Win only | 33.39 | 643/2867 (22.4%) | 60.6% | +13.8 | 78/100 | 0.361 | 0.148 | 0.272 |
| B | Ironclad | Mesh | 34.72 | 541/2886 (18.7%) | 60.9% | +13.4 | 75/102 | 0.336 | 0.144 | 0.238 |
| A | Silent | Win only | 36.08 | 529/2673 (19.8%) | 65.9% | +3.3 | 57/90 | 0.139 | 0.079 | 0.233 |
| A | Silent | Mesh | 36.35 | 517/2679 (19.3%) | 65.2% | +3.3 | 62/93 | 0.130 | 0.072 | 0.218 |
| B | Silent | Win only | 36.54 | 531/2570 (20.7%) | 66.1% | +2.8 | 50/78 | 0.112 | 0.064 | 0.251 |
| B | Silent | Mesh | 36.77 | 469/2518 (18.6%) | 66.7% | +3.3 | 48/71 | 0.126 | 0.067 | 0.270 |

Skip includes losses. Other statistics cover wins only. Used measures same-turn play, discard or exhaust. Both counts wins with the same leading core in both boss fights. Shuffled reports mean X across 64 permutations of linked identities in fight two with graph weights fixed.

In 28 matched synthetic comparisons with denser discard and energy support, Mesh raised Master Planner probability in 23 cases, from 0.24% to 0.50% on average. It never selected that option first. The evidence does not establish mastery.

## Pick rates

| Card | Community | Instinct A | Win only A | Mesh A | Win only B | Mesh B |
| --- | --- | --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 7/82 (8.5%) | 6/85 (7.1%) | 10/71 (14.1%) | 7/82 (8.5%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 3/25 (12.0%) | 1/29 (3.4%) | 5/42 (11.9%) | 7/41 (17.1%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 37/50 (74.0%) | 42/57 (73.7%) | 34/43 (79.1%) | 35/44 (79.5%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 10/83 (12.0%) | 12/76 (15.8%) | 20/64 (31.2%) | 26/75 (34.7%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/33 (0.0%) | 0/35 (0.0%) | 0/40 (0.0%) | 0/39 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 0/41 (0.0%) | 0/36 (0.0%) | 0/36 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/42 (0.0%) | 0/45 (0.0%) | 0/31 (0.0%) | 0/39 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 39/45 (86.7%) | 34/43 (79.1%) | 25/33 (75.8%) | 18/29 (62.1%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 28/82 (34.1%) | 25/73 (34.2%) | 31/68 (45.6%) | 31/63 (49.2%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 92/221 (41.6%) | 90/213 (42.3%) | 86/187 (46.0%) | 82/178 (46.1%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 17/42 (40.5%) | 18/37 (48.6%) | 13/32 (40.6%) | 14/32 (43.8%) |

[Community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent A10 solo runs. Each rate divides picks by menus offering that card, excluding shops. Routes and survival can vary. On identical states Mesh changed the top pick from Win only in 143/1,044 Ironclad menus and 76/1,010 Silent menus. Community frequencies play no role in training.

## Local evaluation

Build the standalone scorer from the spirejoy directory. A deck alone provides structural diagnostics. To score a win, supply a complete trace including both boss fights.

```sh
uv run --locked python -c "from mesh_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/mesh/JoyRM-11.pyz --pretty
```

The separate Apple Silicon policy bundle includes both policies, the simulator, scorer, local viewers and sample inputs. From that extracted folder, run the following commands with fresh output paths.

```sh
uv run --no-project python mesh_play.py Ironclad 97130010 --trace game.jsonl --loops loops.json
uv run --no-project python mesh_play.py Silent 97130000 --policy binary
uv run --no-project python -I -S JoyRM-11.pyz game.jsonl --pretty
```

See the [reproduction notes](spirejoy/MESH.md) for required local simulation caches. Policy weights, playthrough logs and video clips remain local.
