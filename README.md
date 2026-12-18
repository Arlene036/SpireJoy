# SpireJoy · Tandem and JoyRM 6

**Tandem** jointly trains build and combat policies for Ironclad and Silent. **JoyRM 6** is a separate, deterministic reward model. It runs after a game ends, on a machine with no policy or training framework installed. All training trajectories come from the simulator. Human play informs the design of the rules. No human decision labels or card-specific rewards enter training.

[Chinese report](spirejoy/TANDEM.md) · [Scoring guide](spirejoy/JOYRM6.md) · [Evaluator](spirejoy/joyrm/tandem.py) · [Training](spirejoy/tandem_fit.py) · [Results](spirejoy/results/tandem.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 202/256 (78.9%) | 56/202 (27.7%) | 56/256 (21.9%) | 110 · 27 | 92 · 29 |
| Win only | 196/256 (76.6%) | 56/196 (28.6%) | 56/256 (21.9%) | 107 · 39 | 89 · 17 |
| Tandem | 191/256 (74.6%) | 63/191 (33.0%) | 63/256 (24.6%) | 103 · 41 | 88 · 22 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Win only uses the same training sample, initial policy and update budget. Instinct is the original reference. H counts wins at or above the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 test openings per character remain separate.

Tandem minus Win only, in percentage points with paired 95% bootstrap intervals, gives -1.95 [-6.64, +2.73] for wins, +4.41 [-2.69, +11.38] for high scores per win and +2.73 [-2.73, +8.20] for high scores per start. We resampled openings 5,000 times keeping both characters together. This excludes training variation.

At the training judge's own J ≥ 0.70 threshold, Tandem recorded 5/191 (2.6%) / 5/256 (2.0%) per win and per start, respectively. Win only recorded 10/196 (5.1%) / 10/256 (3.9%). All 5 and 10 of these wins respectively also passed Pulse. Mean payment per start fell from 0.3892 to 0.3802 (paired difference −0.0090, 95% interval [−0.0360, +0.0194]). The extra Pulse wins did not translate into a higher training return. These are secondary diagnostics. The goal of more than 70% enjoyable wins has yet to be demonstrated.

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

        MODEL 2    JoyRM 6 · standalone rule evaluator

          [final deck]        [boss 1 events]        [boss 2 events]
                         [Strength] [ownership] [instance history]
                │                      │                       │
                └───────────┬──────────┴────────────┬──────────┘
                            │                       │
             P   confirmed core plays         C   linked damage
             D   unused cards with gaps       U   early impact
             S   sustained Strength               of all engines
                            │                       │
                max((.35−.08D)P, .15S)   +    .30 C + .35 U
                            └──────────┬────────────┘
                                       J
                      [win W] ──→ R = W (.10 + .90 J)
                                       │
                      one payment per completed trajectory
                                       │
           clipped PPO + KL for both towers, comparisons for draft,
                         then a constrained draft readout fit
```

The fourth block in each tower uses the same self-attention and SwiGLU layout as the shared blocks. Each option combines three linear maps of the state, option and action kind, followed by SiLU. A linear projection returns one scalar per option. The build tower has separate projections for reward menus and other decisions. The 2,001,664 trainable parameters include both fourth blocks, final norms, fusion maps and three readout vectors. Output biases cancel in the softmax. During training, we compute the last attention layer only at state and option query positions. Keys and values still include every visible token.

## Independent reward model

The [training bridge](spirejoy/tandem_rewards.py) runs a [standalone rule model](spirejoy/joyrm/tandem.py) in a separate Python process. It reads the final permanent deck, outcome and two final boss logs. The [passive observer](spirejoy/echo_observe.py) aligns each event with current Strength, status ownership and the IDs of cards granted Sly in this fight. We check the evaluator and replay hashes before loading the 2,464 terminal payments.

For each candidate interaction $g$ and fight $f$, $u_{gf}$ ranges from zero to two. [Ordinary interactions](spirejoy/joyrm/realized.py) count up to two distinct result plays supported by actual partner events. Two additional tests require an attributable player status supplied by a permanent card.

* **Growth across turns.** Require an observed status trigger followed by a Strength increase and a hit from another permanent card with the increase still active. Require two such turns in the opening six and positive net growth at the close. Award one unit, or two if one qualifying play landed multiple hits.
* **Reuse after a grant.** Observe a manually played card acquire Sly, retain it across turns, then get discarded by a permanent card. Verify the same instance plays automatically and produces damage, block, draw or energy. Count up to two such returns. Timing is evidence of association. When block is the only result, require a tracked shortfall if that gain is subtracted through the next turn. A reset or unexplained change stops the check.

The best single line determines $P$. An empty set scores zero. Other demonstrated lines may still contribute to U.

$$
P=\max_g (u_{g1}+u_{g2})/4
$$

For combat, $p_f$ is the share of effective damage linked to same-turn resource transfers between distinct card instances before enemies act. Eligible transfers include extra draws, generation, automatic play after discard and spending returned energy. Each hit counts once. Let $t_f$ be the number of productive turns.

$$
C=\frac12\sum_{f=1}^2\sqrt{p_f}(0.75+0.25\min(1,t_f/2))
$$

$U$ measures how much of the fight the observed combinations delivered. For the first six turns, take the union of their result plays and follow their same-turn resource transfers. Count each effective hit or used block allocation at most once. For each fight, let $d$ and $b$ be the amounts attributed to these plays. Let $T$ and $B$ be all effective damage and all block consumed during the fight. Let $h$ be the largest single turn of attributed damage. Take the mean of the following score across fights.

$$
U_f=\frac12\left(\sqrt{\frac{d+\min(b,T/2)}{T+\min(B,T/2)}}+\sqrt{h/T}\right)
$$

A [sequence of hits at zero energy](https://www.bilibili.com/video/BV1b7eS6CExL/?t=1083) and a [turn with repeated discard choices and energy gains](https://www.bilibili.com/video/BV1zbXhBEENZ/?t=2397) motivated the distinction between resources generated and outcomes delivered. These observations are from archived human gameplay clips. We infer no emotional labels from them. The rule can miss delayed damage and passive interactions.

For each boss, take the smaller of closing Strength growth and the second largest Strength gain observed on distinct hit turns in the first six turns. Both measurements use opening Strength floored at zero. Require gains at play start and hit time. Clamp the result $x$ at zero from below and use $x/(x+10)$. Average the two fights to obtain $S$.

$D$ marks at least one unsupported nonbasic attack or power drawn on two distinct nonterminal turns without recorded use across either fight. Complete supporting engines and common utility functions are exempt. A single use, active discard, exhaust or resource link clears the flag for that card identity. A second suspect card adds no penalty. A situational card can still be misclassified.

$$
J=0.30 C+0.35 U+\max\{(0.35-0.08D)P,\;0.15 S\},\qquad R=W(0.10+0.90J)
$$

Growth provides a floor on the build term. A single identified gap reduces that term by at most 0.08. The policy gets no direct reward for a specified card, HP, deck length, skips or removals. The dimensions overlap and the weights have no human calibration.

## Training

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each source, character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Tandem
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

| Character | Policy | Winning deck | Skip rate | End gain / boss | Strength paid | Gap paid | Both bosses linked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ironclad | Win only | 33.25 | 684/2896 (23.6%) | +15.04 | 10/107 (9.3%) | 3/107 (2.8%) | 78/107 (72.9%) |
| Ironclad | Tandem | 33.67 | 628/2856 (22.0%) | +14.48 | 14/103 (13.6%) | 9/103 (8.7%) | 70/103 (68.0%) |
| Silent | Win only | 35.92 | 536/2650 (20.2%) | +3.33 | 15/89 (16.9%) | 1/89 (1.1%) | 57/89 (64.0%) |
| Silent | Tandem | 35.91 | 544/2661 (20.4%) | +3.32 | 13/88 (14.8%) | 1/88 (1.1%) | 60/88 (68.2%) |

Tandem and Win only changed their first choice on 114/1,044 Ironclad and 61/1,010 Silent fixed menus. At the 160 training menus, the policies disagreed nine times. Comparing those first choices on reserved streams with the same continuation policy favors Tandem four times and Win only three times, with two ties.

Holding the opening and continuation stream fixed, 109 pairs of winning branches had different Pulse classifications. JoyRM 6 ranked the high branch first in 33/64 Ironclad pairs and 35/45 Silent pairs. Together this gives 62.4% with a 95% interval of 48.3% to 75.0% after resampling the 31 informative opening seeds. These are seen states with fresh continuation streams. Pulse also uses combat logs and cannot validate human preferences.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Route, survival and game version can affect comparisons.

| Card | Community | Instinct | Win only | Tandem |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 7/81 (8.6%) | 12/82 (14.6%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 2/25 (8.0%) | 1/32 (3.1%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 35/48 (72.9%) | 38/51 (74.5%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 10/83 (12.0%) | 18/83 (21.7%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/33 (0.0%) | 0/29 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 0/47 (0.0%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/41 (0.0%) | 0/42 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 39/45 (86.7%) | 35/43 (81.4%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 29/82 (35.4%) | 29/81 (35.8%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 94/222 (42.3%) | 87/207 (42.0%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 17/42 (40.5%) | 19/42 (45.2%) |

## Local evaluation

From `spirejoy`, build and inspect the independent evaluator. Python 3.11+ suffices for the packaged scorer. A deck alone returns compatibility diagnostics. Calculating a payment for a win also requires both boss event streams.

```sh
uv run --locked python tandem_rewards.py --build
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/tandem/JoyRM-6.pyz --pretty
```

On Apple Silicon, run `uv run --no-project python tandem_play.py Silent 97130000` in the unpacked local bundle. Add `--policy binary` to play the control or `--trace run.jsonl` to save a new trace.

To build the simulator from source, follow the [local setup](spirejoy/README.md#local-setup) and unpack the local policy distribution into `spirejoy/runs/tandem/unpacked`. Weights, raw traces and video clips stay local. The [reproduction guide](spirejoy/TANDEM.md) lists additional prerequisites for retraining.

```sh
uv run --locked python rise_capture.py --build
uv run --locked python echo_observe.py --build
a=runs/tandem/unpacked
runs/horizon/build/target/release/examples/echo "$a/tandem/build.e2ew" "$a/tandem/combat.e2ew" Ironclad 97130000 eval - --draft "$a/tandem/draft.e2ew" > game.jsonl
uv run --no-project python -I -S "$a/JoyRM-6.pyz" --pretty game.jsonl
```
