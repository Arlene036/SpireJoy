# SpireJoy · Recur and JoyRM 3

**Recur** plays Ironclad and Silent in the A10 simulator. **JoyRM 3** runs independently. It receives the final deck, two boss event logs and a win flag. It measures whether the deck's complementary effects appeared in combat and returns a single scalar. Only Recur learns. Human footage informed diagnostics. The optimizer sees simulated play, with no human decisions, preference labels, comments or target pick rates.

[Chinese report](spirejoy/RECUR.md) · [Standalone evaluator](spirejoy/JOYRM3.md) · [Payout](spirejoy/joyrm/reuse.py) · [Policy training](spirejoy/judge_fit.py) · [Aggregate results](spirejoy/results/recur.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 190/256 (74.2%) | 52/190 (27.4%) | 52/256 (20.3%) | 104 · 32 | 86 · 20 |
| Win only | 186/256 (72.7%) | 39/186 (21.0%) | 39/256 (15.2%) | 105 · 27 | 81 · 12 |
| Recur | 183/256 (71.5%) | 40/183 (21.9%) | 40/256 (15.6%) | 106 · 28 | 77 · 12 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Win only uses the same training sample, initial policy and update budget. Instinct is the original reference. H counts wins above the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 test openings per character remain separate.

Relative to Win only, changes in percentage points are -1.172 [-6.250, +3.906] for wins, +0.890 [-5.721, +7.373] for high scores per win and +0.391 [-4.297, +5.078] for high scores per start. Paired 95% intervals resample openings 5,000 times, keeping characters together. These intervals exclude training variance.

Applying JoyRM 3 itself with J ≥ 0.70 gives Recur 58/183 (31.7%) per win and 58/256 (22.7%) per start. Win only records 73/186 (39.2%) and 73/256 (28.5%). The 70% high-win share target remains unmet.

The experiment does not support replacing Win only. In the [matched analysis](spirejoy/results/recur_common.json), both policies won 94 Ironclad openings. Among those, Recur gained five JoyRM high wins and lost fifteen. Mean realized build credit fell by 0.069 while the mean combat component changed by +0.001. The 66 common Silent wins had six changes each way. These are descriptive comparisons conditioned on survival.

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
                               One scalar per complete trajectory
                                  │
        Training only  ·  subtract a state baseline fit on other openings
                                │
                 Clipped PPO + KL   (both towers)
          + 0.20 × projected pair BCE   (draft head and build tower)
          Final fit  ·  constrained ridge on the draft vector only
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

## Independent reward model

The [offline scorer](spirejoy/joyrm) has its own effect catalog, evidence checks, CLI and distribution. It reads no policy parameters. The [training bridge](spirejoy/recur_score.py) binds scalar payments to simulator trajectories before policy optimization.

For each candidate $g$ in the set $G$ of complete role profiles, the [matcher](spirejoy/joyrm/realized.py) checks the actual anchor, partner and result plays. Let $n_{gf}$ count distinct result plays in fight $f$. A multi-hit play counts once. One candidate must account for both encounters to earn full credit. An empty set gives zero. The number of spare copies does not increase the payment for identical play.

$$
P=\max_{g\in G}\frac{\min(2,n_{g1})+\min(2,n_{g2})}{4}
$$

For combat, $p_f$ is the share of effective damage linked to same-turn resource transfers between distinct card instances before enemies act. Eligible transfers include extra draws, generation, automatic play after discard and spending returned energy. Each hit counts once. Let $t_f$ be the number of productive turns.

$$
C=\frac12\sum_{f=1}^2\sqrt{p_f}(0.75+0.25\min(1,t_f/2)),\qquad J=(P+C)/2,\qquad R=W(0.10+0.90J)
$$

Losses pay zero. No pick, skip, deck length or player HP bonus applies. Some status tags are specific to one effect. Status expiration, relics, defense and delayed damage can be misattributed. The damage path can be separate from the best combination. The [audit](spirejoy/joyrm/review.py) reports how much linked damage passes through a matching play, without changing the score.

On 432 held continuations, 197 of 251 wins had a witnessed combination. Duplicating all existing cards with the combat logs fixed changed zero payments. The build component reached its maximum on 121 wins, limiting discrimination.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We record all legal scores and reconstruct the chosen actions and hidden states. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Recur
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

Ironclad winning decks averaged 33.3 cards with Recur and 32.9 with the binary objective.
Silent winning decks averaged 36.2 cards with Recur and 35.9 with the binary objective.

Recur and Win only chose different top options on 154 of 2,054 identical menus. A separate inventory probe found higher Master Planner probability on 22 of 28 pairs with greater discard, draw and energy support. Its top-choice count changed from 0 to 0. This measures sensitivity and cannot establish mastery.

Among wins with the corresponding deck roles, Ironclad recorded exhaust evidence in 29/33 cases versus 37/39 for Win only. Silent recorded discard-return evidence in 4/17 versus 3/14. Opportunity sets depend on the policy.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Route, survival and game version can affect comparisons.

| Card | Community | Instinct | Win only | Recur |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 0/78 (0.0%) | 1/71 (1.4%) | 0/68 (0.0%) |
| Thrash | 2213/5572 (39.7%) | 3/40 (7.5%) | 5/47 (10.6%) | 5/45 (11.1%) |
| Stoke | 2782/5602 (49.7%) | 34/39 (87.2%) | 25/34 (73.5%) | 32/40 (80.0%) |
| Bloodletting | 7557/13184 (57.3%) | 24/69 (34.8%) | 25/74 (33.8%) | 21/75 (28.0%) |
| Master Planner | 736/4847 (15.2%) | 0/47 (0.0%) | 0/45 (0.0%) | 0/43 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/44 (0.0%) | 0/39 (0.0%) | 0/42 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/35 (0.0%) | 0/39 (0.0%) | 0/37 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 30/37 (81.1%) | 27/32 (84.4%) | 29/34 (85.3%) |
| Acrobatics | 4977/11060 (45.0%) | 27/68 (39.7%) | 25/62 (40.3%) | 21/59 (35.6%) |
| Prepared | 12205/32390 (37.7%) | 74/207 (35.7%) | 77/205 (37.6%) | 74/209 (35.4%) |
| Envenom | 1372/4886 (28.1%) | 22/45 (48.9%) | 21/46 (45.7%) | 17/43 (39.5%) |

## Local evaluation

From `spirejoy`, inspect the evaluator without any policy weights.

```sh
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --locked python -m joyrm --version 3 --audit --pretty
```

The [standalone package](spirejoy/judge_pack.py) needs Python 3.11+ and its standard library. For a simulated run, follow the [local setup](spirejoy/README.md#local-setup) and unpack the policy bundle in `spirejoy/runs/recur/unpacked`. Simulation logs, model weights and video clips stay local.

```sh
uv run --locked python recur_views.py play Silent 97120000 --folder runs/recur/unpacked/recur --full > run.jsonl
uv run --locked python -m joyrm --version 3 --pretty --audit run.jsonl
uv run --locked python recur_views.py play Ironclad 97120000 --folder runs/recur/unpacked/binary
```
