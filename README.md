# SpireJoy · Judge and JoyRM

Two separate models share a single terminal signal. **Judge** plays A10 Ironclad and Silent. **JoyRM** is a standalone rule-based evaluator that scores the final inventory and the execution observed in the last two boss fights. Only the policy learns. Human gameplay motivates the design. No human moves, annotations, comment sentiment, card pick targets or community frequencies enter this experiment's training data.

[中文报告](spirejoy/JUDGE.md) · [Reward model](spirejoy/JOYRM.md) · [Rule implementation](spirejoy/joyrm/__init__.py) · [Policy training](spirejoy/judge_fit.py) · [Results](spirejoy/results/judge.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 97/128 (75.8%) | 25/97 (25.8%) | 25/128 (19.5%) | 54 · 19 | 43 · 6 |
| Win only | 91/128 (71.1%) | 29/91 (31.9%) | 29/128 (22.7%) | 53 · 20 | 38 · 9 |
| Judge | 89/128 (69.5%) | 23/89 (25.8%) | 23/128 (18.0%) | 49 · 17 | 40 · 6 |

W counts wins and H counts high-scoring wins under the fixed [Pulse](spirejoy/pulse_reward.py) proxy. All actors played the same 64 development openings per hero in simulator v0.111.0. The matched control trains on the same sample and budget with binary victory only. Instinct is the original reference. Fixed thresholds of 0.7694 and 0.7559 come from independently calibrated Ironclad and Silent wins. The proxy and the training objective both use combat logs. Neither measures human satisfaction directly. The 1,000 evaluation openings per character remain separate.

Relative to the matched control, the changes in percentage points are -1.562 [-8.594, +4.688] for wins, -6.025 [-14.424, +2.923] for high scores per win and -4.688 [-10.938, +1.562] for high scores per start. Intervals are 95% paired bootstrap intervals over openings with the two characters kept together, from 5,000 resamples. They exclude training variance.

Applying JoyRM to both panels gives mean build scores of 0.692 versus 0.706 and combat scores of 0.472 versus 0.445 among wins. At the illustrative cutoff J ≥ 0.70, Judge has 26 high wins and the control has 22. The fixed proxy moves in the opposite direction. The checkpoint misses the 70% share target. We have no evidence of improved human enjoyment or learnability.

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

            MODEL 2    JoyRM  ·  after the final action only
                 [final deck]        [boss 1] [boss 2]
                      │                     │
              role lookup + 11       event attribution
              support profiles        per encounter
                      │                     │
                 build B            mean execution C
                      └───────┬─────────────┘
                      J = 0.5 B + 0.5 C
                      R = W × (0.1 + 0.9 J)
                   W (control)    or    R (JoyRM)
                                │
        Training only  ·  subtract a state baseline fit on other openings
                                │
                 Clipped PPO + KL   (both towers)
          + 0.20 × projected pair BCE   (draft head and build tower)
          Final fit  ·  constrained ridge on the draft vector only
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

## Independent reward model

The [scorer](spirejoy/joyrm) has its own effect catalog, rules, command line and read-only checks. It accepts one JSON object per line. A deck alone returns B with anchors, partners and missing roles. A full run adds combat evidence, J and R. No policy logits, weights or predictions from a value head are inputs. The [offline bridge](spirejoy/judge_score.py) binds terminal payments to trajectories before training.

For each of eleven role combinations, an anchor supplies 1 and each supporting role supplies $s_i=1-2^{-n_i/k_i}$. Here $n_i$ counts qualifying partners of a different card type from the anchor and $k_i$ is a role-specific half-saturation count. A missing required role zeros that combination. The best combination determines the build score.

$$
B=\max_{g}\sqrt{\min_{i\in g}s_i \cdot (\prod_{i\in g}s_i)^{1/|g|}}
$$

The combat score measures the share $p_f$ of effective enemy damage associated with same-turn resource transfers between distinct physical cards before the enemy acts. We track extra draws, generation, automatic play after discard and spending attributed energy. Each hit contributes once. Let $t_f$ count productive turns in fight $f$.

$$
C=\frac{1}{2}\sum_{f=1}^2 \sqrt{p_f}(0.75+0.25\min(1,t_f/2))
$$

$$
J=\frac{B+C}{2},\qquad R=W(0.10+0.90J)
$$

Losing pays zero. There is no direct bonus for any particular pick, player HP, deck length or skipping. Extra supporting copies can still inflate B. The static feature prior is partial, some registered status effects map to only one card, and the combat ledger misses passive, delayed and defensive outcomes. B and C can refer to different combinations. In 432 held-back continuations, 29 of 251 wins had B ≥ 0.70 and C < 0.30. One of 53 wins with J ≥ 0.70 never played the identified anchor in either fight. The optional audit reports these cases and structural sensitivity to removing one card. It does not alter the frozen payment.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We record all legal scores and reconstruct the chosen actions and hidden states. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Judge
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

## Build behavior

Ironclad winning decks averaged 33.6 cards with Judge and 33.3 with the binary objective.
Silent winning decks averaged 35.2 cards with Judge and 35.3 with the binary objective.
Judge and the binary control chose different top options on 100 of 2,054 identical menus. In a small inventory probe, increasing discard, draw and energy support raised the probability of Master Planner on 23 of 28 comparisons. It was never the top legal option. Greater probability alone gives no evidence of competent execution.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Survival and route differences change exposure.

| Card | Community | Instinct | Win only | Judge |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 6/51 (11.8%) | 5/48 (10.4%) | 5/40 (12.5%) |
| Thrash | 2213/5572 (39.7%) | 2/21 (9.5%) | 2/21 (9.5%) | 1/21 (4.8%) |
| Stoke | 2782/5602 (49.7%) | 26/31 (83.9%) | 15/22 (68.2%) | 16/22 (72.7%) |
| Bloodletting | 7557/13184 (57.3%) | 11/35 (31.4%) | 10/37 (27.0%) | 8/40 (20.0%) |
| Master Planner | 736/4847 (15.2%) | 0/16 (0.0%) | 0/20 (0.0%) | 0/19 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/17 (0.0%) | 0/16 (0.0%) | 0/17 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/21 (0.0%) | 0/18 (0.0%) | 0/15 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 18/22 (81.8%) | 17/19 (89.5%) | 17/19 (89.5%) |
| Acrobatics | 4977/11060 (45.0%) | 21/32 (65.6%) | 21/36 (58.3%) | 19/34 (55.9%) |
| Prepared | 12205/32390 (37.7%) | 41/89 (46.1%) | 38/85 (44.7%) | 32/77 (41.6%) |
| Envenom | 1372/4886 (28.1%) | 9/17 (52.9%) | 10/17 (58.8%) | 10/19 (52.6%) |

## Local evaluation

From `spirejoy`, try the reward model by itself using the checked-in rules and effect table.

```sh
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --locked python -m joyrm --audit --pretty
```

The [standalone package](spirejoy/judge_pack.py) runs with Python 3.11+ and the standard library alone. To play a run, use the [local setup](spirejoy/README.md#local-setup) and unpack the policy bundle in `spirejoy/runs/judge/unpacked`. Simulated traces, policy weights and video clips stay local.

```sh
uv run --locked python judge_views.py play Silent 97100000 --folder runs/judge/unpacked/judge --full > run.jsonl
uv run --locked python -m joyrm --pretty --audit run.jsonl
uv run --locked python judge_views.py play Ironclad 97100000 --folder runs/judge/unpacked/binary
```
