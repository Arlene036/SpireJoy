# SpireJoy · Relay

A shared Transformer builds decks and plays fights for Ironclad and Silent. Relay asks whether the same resource providers and damage dealers contribute to both final boss fights. We evaluate a card under two different policies that take over after the choice. No player actions, votes or comments enter the learner.

[Full study in Chinese](spirejoy/SWITCH.md) · [Results](spirejoy/results/switch.json) · [Human play](spirejoy/SWITCH_VIDEO.md) · [Terminal rule](spirejoy/switch_reward.py) · [Training](spirejoy/switch_fit.py) · [Audit](spirejoy/switch_audit.py)

## Results

Relay won 63 of 96 runs. Its 17 high scores account for 27.0% of wins and 17.7% of starts. Win only recorded 21 high scores and Instinct recorded 22. The evidence does not support promoting Relay. The target of more than 70% of wins remains unmet.

Five policies each played 48 fresh opening indices per character in solo A10 v0.111.0. All actions were greedy, including every reward choice. Instinct is the upstream baseline. Start is the common checkpoint before this experiment. The last three arms share starting weights, Adam state, trajectories, sampled decisions and training budget.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instinct | 71/96 (74.0%) | 22/71 (31.0%) | 22/96 (22.9%) | 41 · 12 | 30 · 10 |
| Start | 74/96 (77.1%) | 25/74 (33.8%) | 25/96 (26.0%) | 41 · 15 | 33 · 10 |
| Win only | 66/96 (68.8%) | 21/66 (31.8%) | 21/96 (21.9%) | 38 · 15 | 28 · 6 |
| Pulse | 64/96 (66.7%) | 17/64 (26.6%) | 17/96 (17.7%) | 36 · 9 | 28 · 8 |
| Relay | 63/96 (65.6%) | 17/63 (27.0%) | 17/96 (17.7%) | 37 · 10 | 26 · 7 |

A high score requires a win and a Pulse score at or above the 75th percentile of independent calibration wins. The cutoffs are 0.7694 for Ironclad and 0.7559 for Silent. The new recurrence term never changes those cutoffs. The high-score rate per start for Relay differs by **-4.2 [-12.5, +4.2]** percentage points from win only and **-5.2 [-14.6, +3.1]** from Instinct. Intervals are paired 95% bootstrap estimates over the 48 opening indices, keeping both characters together. They omit retraining variance. Human enjoyment and teachability remain unmeasured.

## Network

One bracket denotes an example token. The observation includes visible numeric values, individual cards, duplicates, upgrades, enchantments, relics, potions and legal actions. The 48 prior slots encode partial static properties. Self-attention takes Q, K and V from the current tokens. Each decision uses a single tower, and both characters share all weights. Critics are training-only.

```text
              Public observations · one bracket per example token

BUILD    [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
         [Offer A] [Offer B+] [Offer C] [Skip]
COMBAT   [Run] [Player] [Enemy 1] [Power] [Hand A] [Hand B] [Pile C] ...
         [Play A → Enemy 1] [Play B] [End turn]

                       For each visible token
         ID / category / section         210 numeric + 48 prior slots
               embeddings                 symlog → 512 → SiLU → 256
                   └──────────────── add ──────────────────┘
                                      │
                         [x₀] [x₁] ... [xₙ]   d = 256
                                      │
                ┌────── Shared Transformer block × 3 ──────┐
                │ U = RMSNorm(X)                           │
                │ Q = U Wq       K = U Wk       V = U Wv   │
                │ Y = X + SelfAttention(Q,K,V)  4 × 64     │
                │ Z = Y + SwiGLU(RMSNorm(Y))   256→704→256 │
                └─────────────────────┬────────────────────┘
                                      │
                         Route by public decision type
                 ┌────────────────────┴─────────────────────┐
           BUILD TOWER                                 COMBAT TOWER
         Block 4B → RMSNorm                         Block 4C → RMSNorm
            │            │                           │             │
 [option] [state] [kind] │                [option] [state] [kind]  │
            │         [state]                        │          [state]
       Select head     V_W,V_J                  Combat head      V_W,V_J
     ┌──────┴─────┐   MSE loss                 256 → 1          MSE loss
 Reward menu   Other build                           │
 Draft head    Build head                      Legal softmax
  256 → 1       256 → 1                              │
     │             │                             Combat PPO
 Legal softmax  Legal softmax
     │             │
 Stage 1 · Build PPO using both projections and one shared build MLP
 Stage 2 · Clone the draft MLP + projection, fit only this copy to forks

 Head(a) = Linear₁(SiLU(Wo optionₐ + Ws state + Wk kindₐ + bias))
```

Joint PPO updates 5,908,231 parameters. The second stage copies the complete reward-menu head and fits its 197,121 parameters with the encoder frozen. At inference each reward choice uses this copy. All other choices keep their respective PPO heads.

## Terminal reward

The [gameplay observations](spirejoy/SWITCH_VIDEO.md) motivated two distinct questions. Can a combo pay off even when its individual hits are small? Can a slow engine keep producing results across fights? Rules use simulator events only. They have no trainable parameters and no terms for picking named cards, keeping player HP, skipping or reducing deck size.

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, C is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 C + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
```

Each style is normalized with [frozen quantiles](spirejoy/results/pulse-knots.json). Each boss fight also yields two distributions of effective linked damage divided by all enemy HP loss. For each observed hit that can be traced to a different upstream instance, credit its damage once to the final card type. Split a separate copy equally across distinct upstream types. Only equality of anonymous types matters. Matching the two ends separately cannot prove the same exact pair fired in both fights.

```text
x = 0.5 Σₜ min(source₁ₜ, source₂ₜ) + 0.5 Σₜ min(payoff₁ₜ, payoff₂ₜ)
C* = interpolate(x)     0 → 0, median → 0.50, 90th percentile → 0.85, 1 → 1
R_win   = W
R_pulse = W × (0.20 + 0.80 S)
R_relay = W × (0.20 + 0.48 S + 0.32 C*)
```

W is 1 on a win and 0 on a loss. The [recurrence calibration](spirejoy/results/switch-knots.json) uses the same 160 independent starts per character. All rewards arrive once at termination. A loss pays zero. There is no step discount.

## Training and validation

A fixed policy sampled one reward menu uniformly per reached act across 16 natural runs. We tried every legal option at 47 menus, including skip. Each of the 191 options received four simulated continuations from each of two policies, keeping the prefix and initial game state fixed. Two additional streams per policy and option were reserved for replication. Only the policy sampling stream changes on repetition. The two continuations differ in both learned parameters and sampling sharpness.

PPO uses only autonomous decisions after the fork by the second policy. Advantages average the difference from the old critic and the difference from the other three continuations of the same option. Three steps use the same 3,840 draws, with a clipped ratio of 0.8 to 1.2, value MSE weight 0.5 and normalized entropy weight 0.002. The menu head then learns from centered option returns. When the estimated difference between the two continuation policies is noisy, their returns are pooled. An average total variation limit of 0.12 on 1,073 guard screens bounds movement. [Equations and limitations](spirejoy/SWITCH.md)

The two continuations selected disjoint top sets on 31 of 47 discovery menus. Of 123 option pairs with opposite rankings, 25 retained both directions on fresh policy streams. Choosing separate discovery winners for each continuation instead of a common winner changed held-out return by +0.0033 [-0.0245, +0.0298]. This is exploratory evidence from eight opening clusters.

On 2,054 fixed historical menus Relay changed 114 first choices relative to win only, 53 relative to Pulse and 161 relative to Instinct. On a separate 87-menu probe with 1,396 simulated continuations, Relay and win only made different choices on three menus. All later moves used the same fixed parent. The estimated change in mean return was −0.0005 [−0.0022, +0.0006].

### A counterexample

In Silent opening 96840013, the upstream and win-only policies lost. Relay won with 41 cards. Against the first final boss, a discard was followed by an automatic play on multiple turns. Both fights showed linked damage from generated attacks. The recurrence share was 17.98%, yet the Pulse score was only 0.584. Neither of the two Silent wins featuring this multi-turn discard pattern cleared the fixed threshold. No human verdict was collected. This case is a reason to test what the metric misses.

The supplemental pass tried all 177 actions on 44 additional menus, chosen by coverage of anonymous option types. It increased coverage from 45 to 87 types for Ironclad and 44 to 86 for Silent on these training prefixes. Each extra action has only one continuation. None entered fitting.

## Draft distribution

Picks per reward menu containing that card. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) covers 30,624 Ironclad and 25,772 Silent solo A10 runs on v0.111.0, excluding shops. Different routes lead to different offers. The comparison is descriptive.

| Card | Community | Instinct | Start | Win only | Pulse | Relay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JUGGLING | 1571/14151 (11.1%) | 0/28 (0.0%) | 0/26 (0.0%) | 0/31 (0.0%) | 0/27 (0.0%) | 0/32 (0.0%) |
| THRASH | 2213/5572 (39.7%) | 3/16 (18.8%) | 1/16 (6.2%) | 4/14 (28.6%) | 2/12 (16.7%) | 2/12 (16.7%) |
| STOKE | 2782/5602 (49.7%) | 10/12 (83.3%) | 12/16 (75.0%) | 10/12 (83.3%) | 8/10 (80.0%) | 8/11 (72.7%) |
| BLOODLETTING | 7557/13184 (57.3%) | 9/34 (26.5%) | 5/30 (16.7%) | 8/31 (25.8%) | 8/37 (21.6%) | 9/33 (27.3%) |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/9 (0.0%) | 0/12 (0.0%) | 0/14 (0.0%) | 0/16 (0.0%) | 0/15 (0.0%) |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/13 (0.0%) | 0/13 (0.0%) | 0/14 (0.0%) | 0/18 (0.0%) | 0/17 (0.0%) |
| GRAND_FINALE | 183/4907 (3.7%) | 0/15 (0.0%) | 0/14 (0.0%) | 0/14 (0.0%) | 0/12 (0.0%) | 0/13 (0.0%) |
| ADRENALINE | 3707/4877 (76.0%) | 6/10 (60.0%) | 7/12 (58.3%) | 8/10 (80.0%) | 6/8 (75.0%) | 7/9 (77.8%) |
| ACROBATICS | 4977/11060 (45.0%) | 8/26 (30.8%) | 14/32 (43.8%) | 11/36 (30.6%) | 11/31 (35.5%) | 13/31 (41.9%) |
| PREPARED | 12205/32390 (37.7%) | 28/74 (37.8%) | 27/71 (38.0%) | 21/71 (29.6%) | 23/73 (31.5%) | 22/69 (31.9%) |
| ENVENOM | 1372/4886 (28.1%) | 7/15 (46.7%) | 6/15 (40.0%) | 8/16 (50.0%) | 8/16 (50.0%) | 10/17 (58.8%) |

## Reproduction

Use the [local setup and V8-B checkpoint](spirejoy/README.md#local-setup) for solo A10 v0.111.0. Run in `spirejoy` with empty output directories. The supplied calibration files are fixed. The transfer study also requires [the historical public menus](spirejoy/README.md#run-the-four-update-diagnostic) generated with `v8_fork.py fork`. Simulated trajectories, training checkpoints, media and the populated review page stay local.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python v9_collect.py
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked python match_trial.py confirm --jobs 4
uv run --locked --with torch python soft_fit.py collect --jobs 4
uv run --locked --with torch python soft_fit.py soft
uv run --locked python switch_collect.py train --jobs 4
uv run --locked python switch_collect.py confirm --jobs 4
uv run --locked --with torch python switch_fit.py all
for label in instinct start win pulse relay
do
  uv run --locked python switch_trial.py "$label" --jobs 4
done
uv run --locked python replica_probe.py collect --jobs 4
uv run --locked --with torch python switch_probe.py
uv run --locked python switch_audit.py
uv run --locked python switch_expand.py --jobs 4
uv run --locked python switch_report.py > runs/switch/report.json
uv run --locked --with torch python switch_review.py
uv run --locked --with torch python -m pytest -q test_switch.py
```

The last review command checks the local counts against the published results before generating `runs/switch/review.html` in Chinese. The supplemental coverage pass in `switch_expand.py` supplies an audit only. Fitting never opens it.

### Run one game

Each model folder contains three Rust-compatible views and a SHA-256 manifest. Keep the three views together. The launcher checks their hashes and prints the actual objective and frozen Pulse outcome by default. The full log includes both terminal fights when the run wins. These are simulator weights.

```sh
uv run --locked python switch_play.py Silent 96840000 --folder runs/switch/relay
uv run --locked python switch_play.py Ironclad 96840000 --folder runs/switch/win --full
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
