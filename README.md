# SpireJoy · Canopy and JoyRM 3

**Canopy** plays Ironclad and Silent in the A10 simulator. **JoyRM 3** runs independently. It receives the final deck, two boss event logs and a win flag. It measures whether the deck's complementary effects appeared in combat and returns a single scalar. Only Canopy learns. Human footage informed diagnostics. The optimizer sees simulated play, with no human decisions, preference labels, comments or target pick rates.

[Chinese report](spirejoy/CANOPY.md) · [Standalone evaluator](spirejoy/JOYRM3.md) · [Payout](spirejoy/joyrm/reuse.py) · [Policy training](spirejoy/canopy_fit.py) · [Aggregate results](spirejoy/results/canopy.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 202/256 (78.9%) | 56/202 (27.7%) | 56/256 (21.9%) | 110 · 27 | 92 · 29 |
| Win only | 195/256 (76.2%) | 45/195 (23.1%) | 45/256 (17.6%) | 107 · 31 | 88 · 14 |
| Canopy | 191/256 (74.6%) | 47/191 (24.6%) | 47/256 (18.4%) | 101 · 27 | 90 · 20 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Win only uses the same training sample, initial policy and update budget. Instinct is the original reference. H counts wins above the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 test openings per character remain separate.

Relative to Win only, changes in percentage points are -1.562 [-6.250, +3.516] for wins, +1.530 [-5.719, +8.792] for high scores per win and +0.781 [-4.688, +6.250] for high scores per start. Paired 95% intervals resample openings 5,000 times, keeping characters together. These intervals exclude training variance.

Applying JoyRM 3 itself with J ≥ 0.70 gives Canopy 74/191 (38.7%) per win and 74/256 (28.9%) per start. Win only records 73/195 (37.4%) and 73/256 (28.5%). The 70% high-win share target remains unmet. Canopy is experimental. It gained two fixed high wins over the matched control and ended below the original reference.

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

        MODEL 2    JoyRM 3 · standalone rule-based terminal evaluator

         [permanent deck]         [boss log 1]      [boss log 2]
                │                       └─────────┬────────┘
     11 complementary role checks                 │
         eligible anchors ────────────┬───────────┴───────────────┐
                                      │                           │
                         match partner & result         same-turn resource graph
                           by play index and               linked effective
                            fight, count n                     damage
                                      │                           │
                       P = best mean(min(n,2)/2)                  C
                                      └───────────┬───────────────┘
                                            J = (P + C) / 2
            [win W] ──────────────────→ R = W × (0.10 + 0.90 J)
                                                  │
                               Payments file  ·  one scalar per episode
                                  │
        Training only  ·  subtract a state baseline fit on other openings
                                │
                 Clipped PPO + KL   (both towers)
          + 0.20 × projected pair BCE   (draft head and build tower)
          Final fit  ·  constrained ridge on the draft vector only
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

## Independent reward model

The [offline scorer](spirejoy/joyrm) has its own effect catalog, evidence checks, CLI and distribution. It reads no policy parameters. The [training bridge](spirejoy/canopy_rewards.py) invokes the standalone distribution in a clean Python process. It supplies just the final deck, win flag and two boss logs. The job verifies all 2,272 scalar payments before optimization. Actor fitting reads the resulting file. The executable is rebuilt from source with Python’s standard library and runs in an isolated process. The win-only objective uses only the win flags.

For each candidate $g$ in the set $G$ of complete role profiles, the [matcher](spirejoy/joyrm/realized.py) checks the actual anchor, partner and result plays. Let $n_{gf}$ count distinct result plays in fight $f$. A multi-hit play counts once. One candidate must account for both encounters to earn full credit. An empty set gives zero. The number of spare copies does not increase the payment for identical play.

$$
P=\max_{g\in G}\frac{\min(2,n_{g1})+\min(2,n_{g2})}{4}
$$

For combat, $p_f$ is the share of effective damage linked to same-turn resource transfers between distinct card instances before enemies act. Eligible transfers include extra draws, generation, automatic play after discard and spending returned energy. Each hit counts once. Let $t_f$ be the number of productive turns.

$$
C=\frac12\sum_{f=1}^2\sqrt{p_f}(0.75+0.25\min(1,t_f/2)),\qquad J=(P+C)/2,\qquad R=W(0.10+0.90J)
$$

Losses pay zero. No pick, skip, deck length or player HP bonus applies. Some status tags are specific to one effect. Status expiration, relics, defense and delayed damage can be misattributed. The damage path can be separate from the best combination. The [audit](spirejoy/joyrm/review.py) reports how much linked damage passes through a matching play, without changing the score.

The [defense audit](spirejoy/joyrm/guard.py) tracks block supplied by linked plays and actually consumed on the same turn. Among 164 wins on 288 reserved continuations, 132 had linked block and 17 had linked block but zero P. This diagnostic never changes the payout.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 72 additional menus. The forced option is excluded from PPO. This gives 19,858 natural and 34,297 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each source, character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Canopy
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

Ironclad winning decks averaged 33.9 cards with Canopy and 33.7 with the binary objective.
Silent winning decks averaged 36.0 cards with Canopy and 36.4 with the binary objective.

Canopy and Win only chose different top options on 214 of 2,054 identical menus. A separate inventory probe found higher Master Planner probability on 22 of 28 pairs with greater discard, draw and energy support. The mean choice probability rose from 0.18% to 0.79%. It never became the top choice in either group. This measures sensitivity and cannot establish mastery.

Among wins with the corresponding deck roles, Ironclad recorded exhaust evidence in 40/41 cases versus 37/37 for Win only. Silent recorded discard-return evidence in 9/25 versus 10/23. Opportunity sets depend on the policy.

The [delayed-use audit](spirejoy/joyrm/revisit.py) follows an individual card from an adjacent status flash to automatic play after discard on a later turn. In two simulated winning branches, this pattern produced block with no same-turn energy gain. The current rule missed both instances. This check requires a recorded trigger owner. The observation does not establish a causal link.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Route, survival and game version can affect comparisons.

| Card | Community | Instinct | Win only | Canopy |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 5/87 (5.7%) | 5/78 (6.4%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 2/28 (7.1%) | 1/24 (4.2%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 35/46 (76.1%) | 40/50 (80.0%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 13/85 (15.3%) | 18/85 (21.2%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/31 (0.0%) | 0/30 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 0/43 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/43 (0.0%) | 0/48 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 40/46 (87.0%) | 36/40 (90.0%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 32/80 (40.0%) | 35/83 (42.2%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 100/220 (45.5%) | 102/209 (48.8%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 15/40 (37.5%) | 17/44 (38.6%) |

## Local evaluation

From `spirejoy`, inspect the evaluator without any policy weights.

```sh
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --locked python -m joyrm --version 3 --audit --pretty
```

Build and run the [standalone file](spirejoy/joyrm/bundle.py) using Python 3.11+ and its standard library. This command needs no simulator logs, policy or environment setup.

```sh
uv run --no-project python -E -S -m joyrm.bundle JoyRM-3.pyz
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S JoyRM-3.pyz --audit --pretty
```

The optional examples are included in the local distribution. For a simulated run, follow the [local setup](spirejoy/README.md#local-setup) and unpack the policy bundle in `spirejoy/runs/canopy/unpacked`. Simulation logs, model weights and video clips stay local.

```sh
uv run --locked python canopy_views.py play Silent 97130000 --folder runs/canopy/unpacked/canopy --full > run.jsonl
uv run --no-project python -I -S runs/canopy/unpacked/JoyRM-3.pyz --audit --pretty run.jsonl
uv run --locked python canopy_views.py play Ironclad 97130000 --folder runs/canopy/unpacked/binary
```
