# SpireJoy · Cohort and JoyRM 10

**Cohort** trains two Transformer towers for building and fighting, shared by Ironclad and Silent. **JoyRM 10** is a separate rule-based model. It consumes a completed trajectory and produces one terminal payment. Only simulator actions enter policy training. Human gameplay informs hypotheses about enjoyable builds.

[Chinese report](spirejoy/COHORT.md) · [Scorer guide](spirejoy/JOYRM10.md) · [Reward model](spirejoy/joyrm/cohort.py) · [Training](spirejoy/cohort_fit.py) · [Aggregate results](spirejoy/results/cohort.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 202/256 (78.9%) | 56/202 (27.7%) | 56/256 (21.9%) | 110 · 27 | 92 · 29 |
| Win only | 197/256 (77.0%) | 56/197 (28.4%) | 56/256 (21.9%) | 107 · 34 | 90 · 22 |
| Cohort | 193/256 (75.4%) | 62/193 (32.1%) | 62/256 (24.2%) | 101 · 34 | 92 · 28 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Instinct is the original reference. Win only holds the training data, starting policy and update budget fixed. H counts wins meeting the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 and 0.7559 for Ironclad and Silent respectively. Both judges rely on overlapping evidence from battle logs. Neither measures human enjoyment. The 1,000 evaluation openings per character are still reserved.

Paired differences versus Win only in percentage points were -1.56 [-6.25, +3.12] for win rate, +3.70 [-3.07, +10.65] for high wins per win and +2.34 [-2.73, +7.81] for high wins per start. Intervals cover 95% of 5,000 opening bootstrap samples, each keeping both characters together. They exclude variation from retraining.

At J ≥ 0.70, the training judge flagged 19/193 (9.8%) of the policy's wins and 19/197 (9.6%) of Win only's wins. Mean payments across all starts were 0.2647 and 0.2668. The target of over 70% high wins remains unmet. This is an experimental release.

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

        MODEL 2    JoyRM 10 · independent terminal evaluator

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
                J = 1 − (1−B₀)(1−.25 E)(1−.25 S) − .08 P D
                                 │
               [terminal win W]  →  R = W (.10 + .90 J²)
                                 │
                    one payment per completed game
                                 │
          clipped PPO + KL for both towers, comparisons for draft,
                       then a constrained draft readout fit
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

## Independent reward model

The [training bridge](spirejoy/cohort_rewards.py) runs a [standalone rule model](spirejoy/joyrm/cohort.py) in a separate Python process. It reads the final permanent deck, outcome and two final boss logs. The [passive observer](spirejoy/wake_observe.py) aligns each event with current Strength, status ownership and the IDs of cards granted Sly in this fight. We check the evaluator and replay hashes before loading the 2,464 terminal payments.

For each candidate interaction $g$ and fight $f$, $u_{gf}$ ranges from zero to two. [Ordinary interactions](spirejoy/joyrm/realized.py) count up to two distinct result plays supported by actual partner events. Two additional tests require an attributable player status supplied by a permanent card.

* **Growth across turns.** Require an observed status trigger followed by a Strength increase and a hit from another permanent card with the increase still active. Require two such turns in the opening six and positive net growth at the close. Award one unit, or two if one qualifying play landed multiple hits.
* **Reuse after a grant.** Observe a manually played card acquire Sly, retain it across turns, then get discarded by a permanent card. Verify the same instance plays automatically and produces damage, block, draw or energy. Count up to two such returns. Timing is evidence of association. When block is the only result, require a tracked shortfall if that gain is subtracted through the next turn. A reset or unexplained change stops the check.

The best single line determines $P$. An empty set scores zero. Other demonstrated lines may still contribute to U.

$$
P=\max_g (u_{g1}+u_{g2})/4
$$

For combat, $p_f$ is the share of effective damage supported by either of two non-overlapping event types. Direct hits require same-turn resource transfers between distinct card instances before enemies act. Eligible transfers include extra draws, generation, automatic play after discard and spending returned energy. Each hit counts once.
Delayed hits require all of the following.

1. A permanent card resolves with a measured increase in a single target status instance. Match that increase to receipts inside a non-nested play. Reject an explicit enemy source. Unknown applier fields require the same matching checks.
2. After the last play that turn, a hit without an identified dealer matches exactly one current status amount of at least two. Require a second match to the same target and instance on another turn with a different amount.
3. Require two distinct permanent card identities already contributing to the status or linked by a resource transfer to the applying play. Cap each hit at both effective damage and the observed contribution still tracked. Deduct observed net decreases from the oldest credited increments first. Additional unexplained increases never create credit.

Let $t_f$ be the larger of the two productive turn counts. This is a lower bound on the size of their union. The two channels are disjoint at the hit level. The evidence is observational. A [human Silent run](https://www.bilibili.com/video/BV1zbXhBEENZ/?t=2420) shows 16 energy left just before the enemy turn and a displayed hit of 339 at the transition. One lethal tick alone cannot pass the repetition check. These delayed hits affect C only.

$$
C=\frac12\sum_{f=1}^2\sqrt{p_f}(0.75+0.25\min(1,t_f/2))
$$

$U$ measures how much of the fight the observed combinations delivered. For the first six turns, take the union of their result plays and follow their same-turn resource transfers. Count each effective hit or used block allocation at most once. For each fight, let $d$ and $b$ be the amounts attributed to these plays. Let $T$ and $B$ be all effective damage and all block consumed during the fight. Let $h$ be the largest single turn of attributed damage. Take the mean of the following score across fights.

$$
U_f=\frac12\left(\sqrt{\frac{d+\min(b,T/2)}{T+\min(B,T/2)}}+\sqrt{h/T}\right)
$$

A [sequence of hits at zero energy](https://www.bilibili.com/video/BV1b7eS6CExL/?t=1083) and a [turn with repeated discard choices and energy gains](https://www.bilibili.com/video/BV1zbXhBEENZ/?t=2397) motivated the distinction between resources generated and outcomes delivered. These observations are from archived human gameplay clips. We infer no emotional labels from them. The rule can miss delayed damage and passive interactions.

$S$ measures retained Strength growth. Count increases above the nonnegative opening baseline only when a positive self receipt matches a simultaneous increase in the player's snapshots. A direct source must be a permanent play with a Strength role. A passive trigger requires a unique permanent source type, a later turn and matching player ownership in both the event and the observer. This can recover an untagged power. Debit decreases from the oldest remaining grants first.

For each player hit from another permanent card type, cap the growth $x$ by the eligible grants still present at the end and already present before the play. Also cap it by the observed growth at play start, impact and close. Weight $x/(10+x)$ by the fraction of effective damage dealt by the hit. Sum within each fight and average across both fights. These are co-occurrences. The measured damage includes the base attack.

$E$ measures attacks that recur after support. The same permanent instance must hit, finish, get drawn again and hit again. Require either an extra draw supplied by a different instance or an in-play exhaust of another permanent instance after the previous play began and before the redraw, in the repeat turn or the turn immediately before it. For each fight take the square root of repeated damage divided by all effective damage. Average the two fights. An [archived human run](https://www.bilibili.com/video/BV1LpPQzPErg/?t=1426) motivated this check. The same artwork can appear repeatedly without identifying a particular physical instance. A long fight can also produce coincidental redraws. [Delayed damage](https://www.bilibili.com/video/BV1yNNGzKEFC/?t=2708) may fall outside all play scopes.

$D$ scores evidence of stranded draws of eligible permanent attacks or powers. Exclude basic and utility cards, active discards, exhausts, played cards, witnessed links and alternate supported combinations. Only count draws before the last turn. Charge once when a specific required role is missing and the type was drawn in both fights without a witnessed use. Unknown roles and one-fight gaps remain visible on the receipt with zero cost. An [archived human Silent run](https://www.bilibili.com/video/BV1xAQ8BWEdm/?t=1808) shows two cards at the enemy turn after a retention prompt. We additionally track plays on later turns using instance IDs. This is a diagnostic. Endgame use alone cannot establish that an earlier draft was a mistake.

$$
B_0=0.35P+0.30C+0.35U
$$

$$
J=1-(1-B_0)(1-0.25E)(1-0.25S)-0.08PD
$$

$$
R=W(0.10+0.90J^2)
$$

The recurrence and growth terms share the remaining room in the score. Squaring J increases relative separation near the high end. The rule includes no direct reward for specific cards, HP, deck length, skips or removals. Its weights have no human calibration.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. Both characters contribute equal mass per type. For natural trajectories a four-fold ridge baseline uses states from other openings within each character and decision type. For interventions the baseline is the mean outcome of the other two random continuations with the same opening, decision index and forced action. Normalization is separate by source, character and decision type. The two towers share the resulting trajectory contrast before normalization. The residual still covers all subsequent decisions, so it cannot say which action made the difference.

```text
y    = W for Win only, R for Cohort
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

| Class | Agent | Winning deck | Skips | Net Strength / fight | Growth bonus | Idle penalty | Same core twice | Same-turn use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Win only | 33.26 | 673/2888 (23.3%) | +14.78 | 87/107 | 0/107 | 75/107 | 60.8% |
| Ironclad | Cohort | 33.26 | 636/2889 (22.0%) | +14.52 | 82/101 | 0/101 | 70/101 | 62.4% |
| Silent | Win only | 36.08 | 529/2673 (19.8%) | +3.27 | 19/90 | 0/90 | 57/90 | 65.9% |
| Silent | Cohort | 36.08 | 545/2691 (20.3%) | +3.47 | 20/92 | 0/92 | 61/92 | 64.4% |

All columns except skips condition on a win. Same-turn use covers plays, discards and exhausts. The candidate and control picked different options on 120/1044 (11.5%) Ironclad and 72/1010 (7.1%) Silent frozen menus.

## Reward diagnostics

Of 352 sets of three continuations at a fixed menu and forced choice, 106 had different outcomes under win only and 255 had different payments under JoyRM. Among 784 held continuations on seen menus, 109 pairs of wins differed on Pulse. JoyRM ranked the Pulse high win first in 70 pairs. Within a fixed choice, just 20 such pairs were available across six seeds. Agreement was 10/20. These are two different slices of the same held data.

Each row below recomputes the targets of the same simulations with one term removed. The experiment does not retrain an actor per row. New best means the sets of actions with the highest mean payment are disjoint. Sign flips refer to nonzero contrasts on both sides of the comparison. Removing P also removes its interaction with D.

| Character | Omitted term | Menus affected / 80 | Preference flips / 480 | New best / 80 | Suffix sign flips / 528 |
| --- | --- | --- | --- | --- | --- |
| Ironclad | P | 67 | 50 | 12 | 49 |
| Ironclad | C | 68 | 28 | 12 | 28 |
| Ironclad | U | 66 | 26 | 9 | 21 |
| Ironclad | S | 65 | 8 | 5 | 14 |
| Ironclad | E | 67 | 13 | 6 | 21 |
| Ironclad | D | 2 | 0 | 0 | 0 |
| Silent | P | 53 | 17 | 9 | 31 |
| Silent | C | 55 | 10 | 9 | 14 |
| Silent | U | 53 | 11 | 2 | 25 |
| Silent | S | 12 | 0 | 0 | 0 |
| Silent | E | 54 | 3 | 1 | 2 |
| Silent | D | 0 | 0 | 0 | 0 |

## Tower swaps

Each configuration played both characters from the first 32 development openings, giving 64 natural starts. The build swap includes drafting. Both towers act from the start, so paths can diverge. These starts overlap the main evaluation. The high-win interaction, both minus build minus combat plus control, was +6.25 [+0.00, +14.06] percentage points. The interval resamples openings, keeping the four policies and both characters together.

| Policy | Wins | High wins | Mean payment |
| --- | --- | --- | --- |
| Win only | 53 | 10 | 0.2614 |
| Swap build | 49 | 7 | 0.2435 |
| Swap combat | 52 | 9 | 0.2465 |
| Swap both | 50 | 10 | 0.2587 |

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. The denominator is the number of reward menus offering that card. Shops are excluded. Route, survival and data collection differences limit comparability. Both use v0.111.0.

| Card | Community | Instinct | Win only | Cohort |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 7/82 (8.5%) | 9/84 (10.7%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 3/25 (12.0%) | 3/31 (9.7%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 37/50 (74.0%) | 42/53 (79.2%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 10/83 (12.0%) | 18/79 (22.8%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/33 (0.0%) | 0/31 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 1/48 (2.1%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/42 (0.0%) | 0/43 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 39/45 (86.7%) | 36/45 (80.0%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 28/82 (34.1%) | 30/78 (38.5%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 92/221 (41.6%) | 87/213 (40.8%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 17/42 (40.5%) | 20/40 (50.0%) |

## Local evaluation

From `spirejoy`, build and inspect the independent evaluator. Python 3.11+ suffices for the packaged scorer. A deck alone returns compatibility diagnostics. Calculating a payment for a win also requires both boss event streams.

```sh
uv run --locked python -c "from cohort_rewards import build; build()"
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/cohort/JoyRM-10.pyz --pretty
```

On Apple Silicon, run `uv run --no-project python cohort_play.py Silent 97130000` in the unpacked local bundle. Add `--policy binary` to play the control or `--trace run.jsonl` to save a new trace.

To build the simulator from source, follow the [local setup](spirejoy/README.md#local-setup) and unpack the local policy distribution into `spirejoy/runs/cohort/unpacked`. Weights, raw traces and video clips stay local. The [reproduction guide](spirejoy/COHORT.md) lists additional prerequisites for retraining.

```sh
uv run --locked python rise_capture.py --build
uv run --locked python echo_observe.py --build
uv run --locked python wake_observe.py --build-only
a=runs/cohort/unpacked
runs/horizon/build/target/release/examples/wake "$a/cohort/build.e2ew" "$a/cohort/combat.e2ew" Ironclad 97130000 trace-eval - --draft "$a/cohort/draft.e2ew" > game.jsonl
uv run --no-project python -I -S "$a/JoyRM-10.pyz" --pretty game.jsonl
```
