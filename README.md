# SpireJoy · Wake and JoyRM 8

**Wake** shares a Transformer backbone across Ironclad and Silent and trains the build and combat towers together. **JoyRM 8** is a separate rule-based model that evaluates a completed game in an isolated Python process. Simulator trajectories supply all policy training data. Human gameplay informs the scoring design. No human moves or ratings enter training.

[Experiment report in Chinese](spirejoy/WAKE.md) · [Scoring guide](spirejoy/JOYRM8.md) · [Reward model](spirejoy/joyrm/wake.py) · [Training](spirejoy/wake_fit.py) · [Results](spirejoy/results/wake.json)

## Results

| Agent | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
| --- | --- | --- | --- | --- | --- |
| Instinct | 202/256 (78.9%) | 56/202 (27.7%) | 56/256 (21.9%) | 110 · 27 | 92 · 29 |
| Win only | 196/256 (76.6%) | 56/196 (28.6%) | 56/256 (21.9%) | 107 · 39 | 89 · 17 |
| Wake | 188/256 (73.4%) | 58/188 (30.9%) | 58/256 (22.7%) | 100 · 34 | 88 · 24 |

Each policy played the same 128 development openings per character in simulator v0.111.0. Win only uses the same training sample, initial policy and update budget. Instinct is the original reference. H counts wins at or above the fixed [Pulse](spirejoy/pulse_reward.py) thresholds of 0.7694 for Ironclad and 0.7559 for Silent. Pulse and JoyRM both use combat logs. Neither establishes human enjoyment or learnability. The 1,000 test openings per character remain separate.

Wake minus Win only, in percentage points with paired 95% intervals, gives -3.12 [-7.81, +1.56] for wins, +2.28 [-4.91, +9.23] for high scores per win and +0.78 [-4.69, +6.25] for high scores per start. The bootstrap resampled opening seeds 5,000 times with both characters kept together. It excludes variation from retraining.

At the training judge's separate J ≥ 0.70 threshold, Wake reached 20/188 (10.6%) / 20/256 (7.8%) per win and per start respectively. Win only reached 22/196 (11.2%) / 22/256 (8.6%). The same judge scores both policies at evaluation. Mean terminal payments per start were 0.2642 and 0.2818. Both metrics are proxies. Human enjoyment and learning transfer have yet to be measured.

Silent gained seven high wins while losing one win. Ironclad lost five high wins and seven wins. Winning decks grew slightly for both. The training objective fell by 0.0176 per start (paired 95% interval −0.0419 to +0.0065). This experimental policy has not replaced the deployed champion.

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

        MODEL 2    JoyRM 8 · independent terminal evaluator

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

The [training bridge](spirejoy/wake_rewards.py) runs a [standalone rule model](spirejoy/joyrm/wake.py) in a separate Python process. It reads the final permanent deck, outcome and two final boss logs. The [passive observer](spirejoy/wake_observe.py) aligns each event with current Strength, status ownership and the IDs of cards granted Sly in this fight. We check the evaluator and replay hashes before loading the 2,464 terminal payments.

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

$S$ measures retained Strength growth. For each effective hit in a player play, take the minimum of Strength at play start, at the hit and at the last event of the fight. Subtract opening Strength floored at zero, then clamp the difference $x$ to zero from below. Weight $x/(10+x)$ by the hit's share of total effective damage and sum. Average across both fights. This measures co-occurrence with effective hits. It cannot identify causal damage.

$E$ measures attacks that recur after support. The same permanent instance must hit, finish, get drawn again and hit again. Require either an extra draw supplied by a different instance or an in-play exhaust of another permanent instance after the previous play began and before the redraw, in the repeat turn or the turn immediately before it. For each fight take the square root of repeated damage divided by all effective damage. Average the two fights. An [archived human run](https://www.bilibili.com/video/BV1LpPQzPErg/?t=1426) motivated this check. The same artwork can appear repeatedly without identifying a particular physical instance. A long fight can also produce coincidental redraws. [Delayed damage](https://www.bilibili.com/video/BV1yNNGzKEFC/?t=2708) may fall outside all play scopes.

$D$ flags a nonbasic attack or power with a specific missing partner role, drawn before the final turn in both fights, with no observed use. Active discard, exhaust, resource links, utility roles and complete alternate combinations clear the flag. An unknown role is never enough. The penalty applies at most once.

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

The [simulator sample](spirejoy/axis_rollout.py) has 128 full trajectories per character and 195,395 decisions with multiple legal choices. We sample every reward-menu decision, one quarter of other build decisions and one sixteenth of combat decisions, independently of the terminal outcome. We also train on stochastic actions taken after each intervention at 88 selected menus. The forced option is excluded from PPO. This gives 19,858 natural and 40,398 post-intervention samples with all their legal alternatives. Each source contributes half the mass within each decision type. We check stored logits and states against the parent policies. Sampling temperature is 2.5 at card rewards and 1 elsewhere, except for a 1/128 chance of temperature 5 per combat decision. A four-fold ridge baseline uses states from other openings within each source, character and decision type. Both characters contribute equal mass per type.

```text
y    = W for Win only, R for Wake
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
| Ironclad | Win only | 33.25 | 684/2896 (23.6%) | +15.04 | 101/107 (94.4%) | 0/107 (0.0%) | 78/107 (72.9%) |
| Ironclad | Wake | 33.46 | 648/2875 (22.5%) | +15.33 | 95/100 (95.0%) | 0/100 (0.0%) | 62/100 (62.0%) |
| Silent | Win only | 35.92 | 536/2650 (20.2%) | +3.33 | 51/89 (57.3%) | 0/89 (0.0%) | 57/89 (64.0%) |
| Silent | Wake | 36.33 | 541/2690 (20.1%) | +3.25 | 50/88 (56.8%) | 0/88 (0.0%) | 62/88 (70.5%) |

On fixed menus, the agents chose differently on 118/1,044 Ironclad and 72/1,010 Silent states. The gap penalty affected 0 of 384 wins. Its low coverage limits conclusions about off-theme picks.

On 784 reserved continuations of training states, 109 pairs were both wins but differed on Pulse. JoyRM 8 ranked the high outcome first in 69 pairs, or 63.3% [50.0%, 74.7%] with a 95% interval over 31 informative seeds. This comparison uses two rules. It cannot establish human preference. Among the 195 winning Silent continuations, the delayed channel counted 14,147 effective damage, all from the same status type. Rotating amounts within each encounter gave 65.5 on average. This checks timing and exposes a narrow effect channel.

## Pick rates

The [community reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 games. Denominators count reward menus offering the card, excluding shops. Route, survival and game version can affect comparisons.

| Card | Community | Instinct | Win only | Wake |
| --- | --- | --- | --- | --- |
| Juggling | 1571/14151 (11.1%) | 1/83 (1.2%) | 7/81 (8.6%) | 11/86 (12.8%) |
| Thrash | 2213/5572 (39.7%) | 1/31 (3.2%) | 2/25 (8.0%) | 3/30 (10.0%) |
| Stoke | 2782/5602 (49.7%) | 42/55 (76.4%) | 35/48 (72.9%) | 35/49 (71.4%) |
| Bloodletting | 7557/13184 (57.3%) | 16/82 (19.5%) | 10/83 (12.0%) | 19/83 (22.9%) |
| Master Planner | 736/4847 (15.2%) | 0/28 (0.0%) | 0/33 (0.0%) | 0/30 (0.0%) |
| Corrosive Wave | 617/4748 (13.0%) | 0/40 (0.0%) | 0/45 (0.0%) | 1/47 (2.1%) |
| Grand Finale | 183/4907 (3.7%) | 0/43 (0.0%) | 0/41 (0.0%) | 0/41 (0.0%) |
| Adrenaline | 3707/4877 (76.0%) | 36/42 (85.7%) | 39/45 (86.7%) | 35/43 (81.4%) |
| Acrobatics | 4977/11060 (45.0%) | 30/78 (38.5%) | 29/82 (35.4%) | 29/82 (35.4%) |
| Prepared | 12205/32390 (37.7%) | 75/220 (34.1%) | 94/222 (42.3%) | 85/211 (40.3%) |
| Envenom | 1372/4886 (28.1%) | 18/41 (43.9%) | 17/42 (40.5%) | 20/40 (50.0%) |

## Local evaluation

From `spirejoy`, build and inspect the independent evaluator. Python 3.11+ suffices for the packaged scorer. A deck alone returns compatibility diagnostics. Calculating a payment for a win also requires both boss event streams.

```sh
uv run --locked python wake_rewards.py --build
echo '{"deck":["INFLAME","TWIN_STRIKE"]}' | uv run --no-project python -I -S runs/wake/JoyRM-8.pyz --pretty
```

On Apple Silicon, run `uv run --no-project python wake_play.py Silent 97130000` in the unpacked local bundle. Add `--policy binary` to play the control or `--trace run.jsonl` to save a new trace.

To build the simulator from source, follow the [local setup](spirejoy/README.md#local-setup) and unpack the local policy distribution into `spirejoy/runs/wake/unpacked`. Weights, raw traces and video clips stay local. The [reproduction guide](spirejoy/WAKE.md) lists additional prerequisites for retraining.

```sh
uv run --locked python rise_capture.py --build
uv run --locked python echo_observe.py --build
uv run --locked python wake_observe.py --build-only
a=runs/wake/unpacked
runs/horizon/build/target/release/examples/wake "$a/wake/build.e2ew" "$a/wake/combat.e2ew" Ironclad 97130000 trace-eval - --draft "$a/wake/draft.e2ew" > game.jsonl
uv run --no-project python -I -S "$a/JoyRM-8.pyz" --pretty game.jsonl
```
