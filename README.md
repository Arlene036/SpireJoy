# SpireJoy · Proof and JoyRM 2

**Proof** plays Ironclad and Silent in the A10 simulator. **JoyRM 2** is a separate, rule-based model. It scores the final deck and checks whether an identified combination actually appeared in the last two boss fights. Proof receives one scalar after the run ends. Only Proof learns. Human clips inform the rules. No human moves, annotation labels, comments, target pick rates or explicit card preferences enter the training objective.

[中文报告](spirejoy/PROOF.md) · [Reward model](spirejoy/JOYRM2.md) · [Evidence rules](spirejoy/joyrm/realized.py) · [Policy training](spirejoy/judge_fit.py) · [Aggregate results](spirejoy/results/proof.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 95/128 (74.2%) | 27/95 (28.4%) | 27/128 (21.1%) | 57 · 21 | 38 · 6 |
| Win only | 101/128 (78.9%) | 26/101 (25.7%) | 26/128 (20.3%) | 55 · 16 | 46 · 10 |
| Proof | 105/128 (82.0%) | 26/105 (24.8%) | 26/128 (20.3%) | 57 · 18 | 48 · 8 |

Each agent played the same 64 development openings per character in simulator v0.111.0. The win-only control uses the same training data and update budget. Instinct is the original reference. H counts wins above the fixed [Pulse](spirejoy/pulse_reward.py) proxy cutoffs, 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 evaluation openings per character remain separate.

Relative to the win-only control, the changes in percentage points are +3.125 [-4.688, +10.938] for wins, -0.981 [-10.028, +8.083] for high scores per win and +0.000 [-7.812, +7.812] for high scores per start. The 95% paired intervals resample openings 5,000 times, keeping characters together. They exclude training variance.

Using the training scorer itself, at J ≥ 0.70, Proof has 17/105 (16.2%) high scores per win and 17/128 (13.3%) per start. The corresponding control figures are 23/101 (22.8%) and 23/128 (18.0%). The 70% high-win share goal remains unmet. Proof recorded the same number of Pulse high wins as the control. Ironclad gained two and Silent lost two. The experiment does not justify replacing the control.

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

        MODEL 2    JoyRM 2 · standalone terminal evaluation

        [final deck]              [boss event log 1] [boss event log 2]
              │                                  │
       11 role profiles                trace plays and resources
       per possible anchor                       │
              │                   ┌──────────────┴──────────────┐
              B_g ──────→ match same anchor + partners       resource graph
                          per fight → evidence e_g,f        linked damage C
              └─────────→ P = max_g(B_g × mean_f e_g,f)        │
                                         └────────┬─────────────┘
                                           J = (P + C) / 2
        [victory W] ───────────────────→ R = W × (0.10 + 0.90 J)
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

The [offline scorer](spirejoy/joyrm) takes a deck, raw boss logs and a win flag. It has its own effect catalog, evidence rules, CLI and standalone distribution. It never reads policy logits or weights. The [training bridge](spirejoy/proof_score.py) binds the scalar payments to simulation data before the optimizer runs.

Every candidate combination $g$ must include an anchor. Its support is 1. For each other required role, $s_i=1-2^{-n_i/k_i}$ where $n_i$ counts qualifying cards of a different identity from the anchor and $k_i$ is the half-saturation count. A missing role zeros the profile. The maximum potential is available for inspection.

$$
B_g=\sqrt{\min_{i\in g}s_i \cdot (\prod_{i\in g}s_i)^{1/|g|}},\qquad B=\max_g B_g
$$

The [evidence matcher](spirejoy/joyrm/realized.py) checks each candidate's own anchor and partners. The evidence weight $e_{gf}$ is 0, 0.75 or 1 for zero, one or multiple qualifying result plays in encounter $f$. A multi-hit play counts once. The same candidate must account for both encounters to earn full credit.

$$
P=\max_g B_g\,\frac{e_{g1}+e_{g2}}{2}
$$

The combat component also considers other productive chains. Let $p_f$ be the share of effective enemy damage attributed to same-turn transfers between distinct card instances before enemies act. These include extra draws, generation, automatic play after discard and spending earned energy. Count each hit once. Let $t_f$ count productive turns.

$$
C=\frac{1}{2}\sum_{f=1}^2 \sqrt{p_f}(0.75+0.25\min(1,t_f/2)),\qquad
J=\frac{P+C}{2},\qquad R=W(0.10+0.90J)
$$

A loss pays zero. There are no bonuses for a particular pick, player HP, deck length or skipping. Extra support copies can still inflate a qualifying profile. Matching event order is observational. Some effects are unique to one card, status expiration is imperfectly tracked, and relic, defensive and delayed contributions can be missed. On 432 held continuations, 233 of 251 wins had a complete structural profile. Only 197 showed corresponding execution and 158 had evidence for the credited combination in both fights.

A [spare-copy check](spirejoy/proof_audit.py) kept the fight logs fixed and added one unused copy of the partner with the highest structural gain. For all 117 held wins with full evidence weight, the score increased. The mean payment gain was 0.0255. An audit-only alternative requires role coverage and uses observed plays for intensity. It was unchanged on all 117 perturbations. This alternative did not train Proof.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We record all legal scores and reconstruct the chosen actions and hidden states. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Proof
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

Ironclad winning decks averaged 32.3 cards with Proof and 32.4 with the binary objective.
Silent winning decks averaged 34.6 cards with Proof and 34.2 with the binary objective.

Proof and the matched control chose different top options on 162 of 2,054 identical menus. A separate inventory probe found higher Master Planner probability on 22 of 28 menu pairs after switching to higher discard, draw and energy support. Neither inventory group yielded a top choice for that card. This screen cannot establish effective use in combat.

Ironclad wins showed a matched exhaust combination in 23 of 25 eligible cases, compared with 18 of 23 for the control. Silent wins showed a matched discard return in 6 of 13 eligible cases, compared with 4 of 7. These denominators depend on the decks each agent built. The small samples do not establish a causal improvement.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Survival and route differences change exposure.

| Card | Community | Instinct | Win only | Proof |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 2/40 (5.0%) | 3/43 (7.0%) | 2/41 (4.9%) |
| Thrash | 2213/5572 (39.7%) | 0/21 (0.0%) | 3/21 (14.3%) | 2/20 (10.0%) |
| Stoke | 2782/5602 (49.7%) | 16/17 (94.1%) | 14/18 (77.8%) | 17/19 (89.5%) |
| Bloodletting | 7557/13184 (57.3%) | 13/44 (29.5%) | 18/41 (43.9%) | 15/43 (34.9%) |
| Master Planner | 736/4847 (15.2%) | 0/16 (0.0%) | 0/15 (0.0%) | 0/21 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/22 (0.0%) | 0/19 (0.0%) | 0/17 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/22 (0.0%) | 0/25 (0.0%) | 0/22 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 18/19 (94.7%) | 18/19 (94.7%) | 17/19 (89.5%) |
| Acrobatics | 4977/11060 (45.0%) | 20/37 (54.1%) | 21/40 (52.5%) | 27/42 (64.3%) |
| Prepared | 12205/32390 (37.7%) | 35/108 (32.4%) | 46/113 (40.7%) | 44/109 (40.4%) |
| Envenom | 1372/4886 (28.1%) | 4/19 (21.1%) | 5/14 (35.7%) | 5/11 (45.5%) |

## Local evaluation

From `spirejoy`, inspect the reward model's structural output without any policy weights.

```sh
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --locked python -m joyrm --version 2 --audit --pretty
```

The [standalone package](spirejoy/judge_pack.py) needs only Python 3.11+ and its standard library. For a simulated run, follow the [local setup](spirejoy/README.md#local-setup) and unpack the policy bundle in `spirejoy/runs/proof/unpacked`. Simulation logs, policy weights and video clips stay local.

```sh
uv run --locked python proof_views.py play Silent 97110000 --folder runs/proof/unpacked/proof --full > run.jsonl
uv run --locked python -m joyrm --version 2 --pretty --audit run.jsonl
uv run --locked python proof_views.py play Ironclad 97110000 --folder runs/proof/unpacked/binary
```
