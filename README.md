# SpireJoy · Pulse Balanced

Ironclad and Silent share one Transformer with separate build and combat blocks. Both learn from simulator outcomes in solo A10. A fixed terminal rule draws on human gameplay videos. No player decisions, human ratings or card preferences enter optimization.

[Study in Chinese](spirejoy/BALANCE.md) · [Paired results](spirejoy/results/balance.json) · [Human gameplay evidence](spirejoy/PULSE_VIDEO.md) · [Two copies or one redraw?](spirejoy/BALANCE_VIDEO.md) · [Reward](spirejoy/pulse_reward.py) · [Joint training](spirejoy/balance_fit.py) · [Fixed decisions](spirejoy/balance_probe.py)

## Results

**Keep Instinct as the reference.** The rule policy reached the high-score threshold on exactly as many starts as Instinct and won six fewer games. One fewer start reached the threshold than with the matched win-only control. None of the three policies reached the target of 70% of wins. Human enjoyment and learnability remain unmeasured.

This is a reused development panel with 48 opening indices per character. Each policy selected the highest-scoring legal option throughout each game. Both trained arms used the same source data, PPO samples, starting weights, Adam state and evaluation binary. Instinct is the upstream reference. Only the matched control isolates the training objective.

| Policy | Wins | High / wins | High / starts | Ironclad wins · high | Silent wins · high |
|---|---:|---:|---:|---:|---:|
| Instinct | 72/96 (75.0%) | 20/72 (27.8%) | 20/96 (20.8%) | 39 · 13 | 33 · 7 |
| Win only | 70/96 (72.9%) | 21/70 (30.0%) | 21/96 (21.9%) | 38 · 11 | 32 · 10 |
| Pulse Balanced | 66/96 (68.8%) | 20/66 (30.3%) | 20/96 (20.8%) | 35 · 14 | 31 · 6 |

The difference in high scores per start against Instinct was 0.0 percentage points with a paired 95% bootstrap interval of −9.4 to +9.4 points. Against win only it was −1.0 points with an interval of −9.4 to +7.3. The bootstrap keeps both characters on each opening index together. It does not measure training variance. High means a win reaching the 75th percentile among calibration wins from 160 separate starts per character. The fixed cutoffs on S are 0.7694 and 0.7559 respectively. Neither cutoff enters the loss.

## Draft and combat diagnostics

On 2,054 fixed reward menus the trained arms differed on 19 first choices. The rule policy kept all 1,371 choices where the parent assigned at least 99% probability to its first choice. In 59 of 66 wins, two distinct instances of a single card type each dealt damage during manual play on the same turn in a final boss fight. Only three wins had a manual play, redraw and manual replay of one instance on the same turn with damage on both plays. None of these three passed the high-score cutoff. This narrow audit misses delayed damage, defensive engines and automatic plays. [Audit implementation](spirejoy/balance_tempo.py)

The first four columns after the card report picks per offer. The [Spire Codex reference](spirejoy/V8_FORK_RESULTS.md) contains 30,624 Ironclad and 25,772 Silent runs, excluding shops. Simulation paths differ across arms. The last three columns describe training interventions only. ΔR compares the forced action with the mean of the other options on its menu in the same rollout stream. A single observation is too noisy to rank a card.

| Card | Community | Instinct | Win only | Pulse Balanced | Fork menus | Forced wins | Mean ΔR |
|---|---:|---:|---:|---:|---:|---:|---:|
| JUGGLING | 1571/14151 (11.1%) | 1/40 (2.5%) | 0/44 (0.0%) | 0/44 (0.0%) | 2 | 5/5 | +0.111 |
| THRASH | 2213/5572 (39.7%) | 3/15 (20.0%) | 2/16 (12.5%) | 2/15 (13.3%) | 1 | 1/1 | +0.138 |
| STOKE | 2782/5602 (49.7%) | 13/14 (92.9%) | 14/15 (93.3%) | 13/14 (92.9%) | 2 | 5/5 | +0.129 |
| BLOODLETTING | 7557/13184 (57.3%) | 10/41 (24.4%) | 7/35 (20.0%) | 13/37 (35.1%) | 1 | 1/1 | +0.411 |
| MASTER_PLANNER | 736/4847 (15.2%) | 0/20 (0.0%) | 0/20 (0.0%) | 0/19 (0.0%) | 1 | 1/1 | -0.120 |
| CORROSIVE_WAVE | 617/4748 (13.0%) | 0/14 (0.0%) | 0/16 (0.0%) | 0/16 (0.0%) | 2 | 2/2 | +0.104 |
| GRAND_FINALE | 183/4907 (3.7%) | 0/12 (0.0%) | 0/9 (0.0%) | 0/9 (0.0%) | 3 | 5/6 | +0.018 |
| ADRENALINE | 3707/4877 (76.0%) | 15/18 (83.3%) | 15/17 (88.2%) | 15/18 (83.3%) | 1 | 1/1 | -0.136 |
| ACROBATICS | 4977/11060 (45.0%) | 18/32 (56.2%) | 17/31 (54.8%) | 19/34 (55.9%) | 2 | 5/5 | +0.101 |
| PREPARED | 12205/32390 (37.7%) | 34/83 (41.0%) | 37/82 (45.1%) | 38/89 (42.7%) | 7 | 12/16 | +0.055 |
| ENVENOM | 1372/4886 (28.1%) | 4/12 (33.3%) | 7/14 (50.0%) | 5/10 (50.0%) | 1 | 1/1 | -0.064 |

## Network

Each bracket represents one example public token. Each forward pass takes one decision type. Both characters share the parameters. Policies use the current observation, including visible HP, upgrades, enchantments, relics and legal targets. The critic heads use the same public state during training.

```text
                         Public-state Transformer · 5.91M parameters

 BUILD    [Run] [Boss] [Deck A ×2] [Deck B+] [Relic] [Potion] [Map] ...
          [Offer A] [Offer B] [Offer C] [Skip]

 COMBAT   [Run] [Player] [Enemy 1] [Hand A] [Hand B] [Pile C] [Power] ...
          [Play A → Enemy 1] [Play B] [End turn]

                One token at a time, same embedding weights
        ┌─────────────────────────┐     ┌──────────────────────────────┐
        │ ID, category, section   │     │ 210 numeric + 48 prior slots │
        │ embedding lookup        │     │ symlog → 512 → SiLU → 256    │
        └───────────────┬─────────┘     └───────────┬──────────────────┘
                        └──────────── add ──────────┘
                                       │
                              [x₀] [x₁] ... [xₙ]
                               256 values each
                                       │
             ┌──── Shared Transformer block, repeated 3 times ────┐
             │  U = RMSNorm(X)                                   │
             │  Q = U Wq          K = U Wk          V = U Wv     │
             │  Y = X + SelfAttention(Q,K,V)       4 heads × 64  │
             │  Z = Y + SwiGLU(RMSNorm(Y))       256 → 704 → 256 │
             └─────────────────────────┬─────────────────────────┘
                                       │
                           Route by decision type
                   ┌───────────────────┴──────────────────┐
             BUILD TOWER                            COMBAT TOWER
          Block 4B → RMSNorm                     Block 4C → RMSNorm
              │        │                             │        │
          [options] [state]                      [options] [state]
              │        ├──────────┐                  │        ├──────────┐
         Policy B ◄────┤          │             Policy C ◄────┤          │
              │     V_W(B)     V_J(B)            │     V_W(C)     V_J(C)
           π_build      │          │              π_combat     │          │
         PPO + fork     └── MSE ───┘                PPO        └── MSE ───┘
           entropy                                 entropy
```

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected style score times win. Inference uses the shared encoder, the selected tower and its policy head. The value heads are used only in training.

## Terminal reward

Human gameplay informed the hypotheses. No ratings, player decisions, comments or community pick rates enter training. The reward has no trainable parameters. It ignores card names, player HP, deck size, skips, raw action counts and policy scores.

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, C is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 C + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
R     = W × (0.20 + 0.80 S)         where W = 1 on a win, 0 on a loss
```

Each style uses [frozen interpolation points](spirejoy/results/pulse-knots.json) mapping calibration quantiles 10%, 50% and 90% to 0.15, 0.50 and 0.85. The endpoints stay at 0 and 1. The matched control receives W. Both use undiscounted Monte Carlo advantages, PPO with a ratio clipped to [0.8, 1.2], a weighted value MSE coefficient of 0.5 and normalized entropy coefficient of 0.002. The auxiliary build loss favors actions in proportion to their centered return across legal alternatives. The [full equations](spirejoy/BALANCE.md) include the branch weighting.

## Coverage and training

A name-blind schedule uses equality of option identifiers to expand coverage on 32 additional starts per character. The schedule and an initial set of 16 runs together cover all 153 Ironclad and 156 Silent identifiers observed on those 64 main paths. This says nothing about covering every possible context. The 80 simulated starts contribute 167 menus and 671 legal classes including skips. Of those classes, 191 have four continuations each and 480 have one each. These 1,244 continuations share their parent prefixes.

The loader verifies each repeated prefix and retains one copy. Each character receives half the fork weight, each opening gets an equal share within its character, and its menus split that share. PPO samples 3,840 actions across characters, towers and main runs versus continuations. Forced picks never enter the PPO ratio. Both policies use three Adam updates on this batch at a learning rate of 0.00012.

## Reproduction

Use the [local setup and parent checkpoint](spirejoy/README.md#local-setup) for v0.111.0. From the spirejoy directory use empty run folders, one simulator binary and the committed calibration knots. The last diagnostics also need the [archived public fork screens](spirejoy/README.md#run-the-four-update-diagnostic) from v8_fork.py. Source footage, weights and individual trajectories stay local. The audit checks cached control counts against the archived development panel. Different builds or hardware may change individual trajectories.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python v9_collect.py
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked python pulse_fit.py collect --jobs 4
uv run --locked python -c 'from pulse_fit import ROOT,EVAL; from v9_collect import collect; from v8_collect import BASE; collect(ROOT/"eval-instinct",[BASE,BASE],EVAL,"eval",4)'
uv run --locked python pulse_schedule.py --jobs 4
uv run --locked --with torch python cover_trial.py fit
uv run --locked python coverage_fill.py gather --jobs 4
uv run --locked python coverage_fill.py verify
uv run --locked --with torch python balance_fit.py train
uv run --locked python balance_fit.py controls --jobs 4
uv run --locked python balance_fit.py win --jobs 4
uv run --locked python balance_fit.py pulse --jobs 4
uv run --locked python replica_probe.py collect --jobs 4
uv run --locked --with torch python balance_probe.py
uv run --locked python balance_report.py > runs/balance/report.json
uv run --locked python -m pytest -q test_balance.py
```

### Run one game

Use the build and combat files from one directory. Choose `pulse` for the rule policy or `win` for the control. These are simulator weights. No mod installation is included.

```sh
target/release/examples/v9 runs/balance/pulse/build.e2ew runs/balance/pulse/combat.e2ew Silent 96820000 eval - > runs/balance/game.json
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
