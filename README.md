# SpireJoy · Pulse

A 5.91M-parameter Transformer plays Ironclad and Silent on simulated solo A10. A fixed scoring function measures burst damage, recurring use of a card and combinations that convert resources into combat results. It pays once, at the end of the run. The two policy towers learn together from simulations using PPO and matched continuations.

[Results and pick rates in Chinese](spirejoy/PULSE.md) · [Five timestamped human gameplay excerpts](spirejoy/PULSE_VIDEO.md) · [Scorer](spirejoy/pulse_reward.py) · [Training](spirejoy/pulse_fit.py) · [Evaluation](spirejoy/pulse_report.py) · [Aggregate data](spirejoy/results/pulse.json)

## Evaluation

Instinct is the original frozen policy. The binary control and Pulse both start at V8-B, use the same simulated decisions and take three optimizer steps on one batch. Each policy plays the same 48 fresh development seeds per character greedily. Each high score is a win reaching a frozen threshold, the 75th percentile among separate calibration wins from 160 sampled starts per character. This is an internal diagnostic. Human enjoyment and ease of learning remain unmeasured.

| Character | Policy | Wins | High scores / wins | High scores / starts | Mean score on wins | Cards per win |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 40/48 (83.3%) | 12/40 (30.0%) | 12/48 (25.0%) | 0.633 | 33.00 |
| Ironclad | Binary control | 41/48 (85.4%) | 10/41 (24.4%) | 10/48 (20.8%) | 0.622 | 33.59 |
| Ironclad | Pulse | 39/48 (81.2%) | 12/39 (30.8%) | 12/48 (25.0%) | 0.644 | 33.67 |
| Silent | Instinct | 29/48 (60.4%) | 5/29 (17.2%) | 5/48 (10.4%) | 0.511 | 35.97 |
| Silent | Binary control | 35/48 (72.9%) | 3/35 (8.6%) | 3/48 (6.2%) | 0.502 | 36.89 |
| Silent | Pulse | 35/48 (72.9%) | 4/35 (11.4%) | 4/48 (8.3%) | 0.509 | 36.57 |

Across 96 starts Pulse produced 16 high scores in 74 wins. The control produced 13 in 76 and Instinct produced 17 in 69. The paired 95% bootstrap intervals for changes in high scores per start include zero for both characters. Pulse and the control chose differently on 27 of 2,054 fixed draft menus. In Silent wins, 57.8% of enemy HP loss could be traced to individual plays on average. Delayed damage and sparse exploration remain important limitations. This experimental checkpoint has not met the 70% target.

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

Each style uses [frozen interpolation points](spirejoy/results/pulse-knots.json) mapping calibration quantiles 10%, 50% and 90% to 0.15, 0.50 and 0.85. The endpoints stay at 0 and 1. The binary control receives W. PPO uses undiscounted Monte Carlo targets, clipped ratios in [0.8, 1.2], a 0.5 coefficient for the weighted value loss and a 0.002 normalized entropy bonus. At each sampled reward menu every legal action class gets a continuation. An additional term increases action log probabilities in proportion to their centered terminal return with a discount for few repeats. Forced actions are excluded from PPO.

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

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected score times win. Only the policy heads are needed at inference.

## Reproduction

Follow [setup and parent checkpoint](spirejoy/README.md#local-setup) with simulator v0.111.0. From the spirejoy directory use fresh output folders. Reuse the committed scoring knots. The report also needs the calibration logs and [historical fork screens](spirejoy/README.md#run-the-four-update-diagnostic). Training needs 16 natural runs with four continuations per option and 64 natural runs with a single continuation per option. In total 80 natural runs generated 1,024 dependent continuations. The study reused cached initial and calibration logs with matching parent actor hashes. The three evaluation groups share one simulator binary.

```sh
uv run --locked python v9_collect.py
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked python pulse_fit.py collect --jobs 5
uv run --locked --with torch python pulse_fit.py train
uv run --locked python pulse_fit.py win --jobs 3
uv run --locked python pulse_fit.py pulse --jobs 4
uv run --locked python -c 'from pulse_fit import ROOT,EVAL; from v9_collect import collect; from v8_collect import BASE; collect(ROOT/"eval-instinct",[BASE,BASE],EVAL,"eval",2)'
uv run --locked --with torch python pulse_report.py > runs/pulse/report.json
uv run --locked --with torch python -m pytest -q test_pulse.py
```

### Run one game

Keep the two policy files from the same checkpoint. The output includes the outcome, permanent deck, draft choices and the Act III boss logs. Checkpoints and raw trajectories stay local.

```sh
target/release/examples/v9 runs/pulse/pulse/build.e2ew runs/pulse/pulse/combat.e2ew Silent 96720000 eval - > runs/pulse/game.json
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
