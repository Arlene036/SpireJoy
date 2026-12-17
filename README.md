# SpireJoy · Pulse Cover

One 5.91M-parameter Transformer plays Ironclad and Silent on simulated solo A10. Its build and combat towers train jointly with PPO. A fixed reward measures burst damage, productive reuse and combinations that turn resources into combat results. Every run receives a single terminal reward.

[Results and pick rates in Chinese](spirejoy/COVER.md) · [Human play and delayed damage](spirejoy/COVER_TRACE.md) · [Five more gameplay excerpts](spirejoy/PULSE_VIDEO.md) · [Scorer](spirejoy/pulse_reward.py) · [Menu selection](spirejoy/pulse_schedule.py) · [Experiment](spirejoy/cover_trial.py) · [Aggregate results](spirejoy/results/cover.json)

## Evaluation

Instinct is a frozen reference. Cover and its binary control start from the same V8-B weights and Adam state. Both take three steps on the same simulated batch. All three use greedy play on the same 48 development starts per character. These starts have been used for model comparison before. Each high score requires a win and a score at or above the frozen 75th percentile of calibration wins, estimated from 160 separate starts per character. The thresholds are 0.7694 for Ironclad and 0.7559 for Silent. They do not enter the loss. Human enjoyment and ease of learning remain unmeasured.

| Character | Policy | Wins | High scores / wins | High scores / starts | Mean score on wins | Cards per win |
|---|---|---:|---:|---:|---:|---:|
| Ironclad | Instinct | 40/48 (83.3%) | 12/40 (30.0%) | 12/48 (25.0%) | 0.633 | 33.00 |
| Ironclad | Binary control | 38/48 (79.2%) | 8/38 (21.1%) | 8/48 (16.7%) | 0.586 | 32.92 |
| Ironclad | Cover | 39/48 (81.2%) | 12/39 (30.8%) | 12/48 (25.0%) | 0.640 | 33.31 |
| Silent | Instinct | 29/48 (60.4%) | 5/29 (17.2%) | 5/48 (10.4%) | 0.511 | 35.97 |
| Silent | Binary control | 30/48 (62.5%) | 6/30 (20.0%) | 6/48 (12.5%) | 0.534 | 36.50 |
| Silent | Cover | 33/48 (68.8%) | 7/33 (21.2%) | 7/48 (14.6%) | 0.574 | 36.73 |

Across 96 starts Cover earned 19 high scores in 72 wins (26.4%). The binary control earned 14 in 68 wins and Instinct earned 17 in 69. Cover and its control chose differently on 29 of 2,054 fixed draft menus. Both characters’ paired 95% bootstrap intervals for the change in high scores per start include zero against both references. The model remains below the 70% high-score target. [Fixed-state checks](spirejoy/results/cover-moves.json) examine both policy towers. [Delayed damage checks](spirejoy/results/cover-trace.json) found recurring matches between status amounts and damage in 12 of 15 sampled Silent wins, with no explicit player attribution for those applications. These matches do not enter the reward.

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

## Selecting interventions

For 64 training starts, each run contributes one complete draft menu. The scheduler preserves the number of legal action classes per run and prioritizes coverage of distinct option IDs across runs. It uses equality of IDs only. It has access to training trajectories offline. No future menus enter the policy. All 260 choices including skips are played through to the end. A separate set of 16 starts contributes 47 menus with four repetitions per option. This gives 1,024 correlated continuations. The comparison holds the sampled menus fixed across reward conditions. The optimizer uses 3,840 PPO rows plus within-menu return comparisons.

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

Follow [setup and parent checkpoint](spirejoy/README.md#local-setup) with simulator v0.111.0. Run the commands below from the spirejoy directory with fresh output folders and a single simulator build. Reuse the committed scoring knots. The report also needs the calibration logs and [historical fork screens](spirejoy/README.md#run-the-four-update-diagnostic). The full audit requires the random-menu control as well as both scheduled arms. The study reused cached initial and calibration logs with matching parent actor hashes. The three evaluation groups share one simulator binary.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python v9_collect.py
uv run --locked python vector_pilot.py collect --jobs 4
uv run --locked python pulse_fit.py collect --jobs 5
uv run --locked --with torch python pulse_fit.py train
uv run --locked python pulse_fit.py win --jobs 3
uv run --locked python pulse_fit.py pulse --jobs 4
uv run --locked python -c 'from pulse_fit import ROOT,EVAL; from v9_collect import collect; from v8_collect import BASE; collect(ROOT/"eval-instinct",[BASE,BASE],EVAL,"eval",2)'
uv run --locked --with torch python pulse_report.py > runs/pulse/report.json
uv run --locked python pulse_schedule.py --jobs 5
uv run --locked --with torch python cover_trial.py fit
uv run --locked python cover_trial.py win --jobs 3
uv run --locked python cover_trial.py pulse --jobs 4
uv run --locked --with torch python cover_trial.py report > runs/cover/report.json
uv run --locked python cover_moves.py probe --jobs 1
uv run --locked --with torch python cover_moves.py audit > runs/cover/moves.json
uv run --locked python pulse_trace.py probe --jobs 1
uv run --locked python pulse_trace.py audit > runs/cover/trace.json
uv run --locked --with torch python -m pytest -q test_pulse.py test_cover.py
```

### Run one game

Keep the two policy files from the same checkpoint. The output includes the outcome, permanent deck, draft choices and the Act III boss logs. Checkpoints and raw trajectories stay local.

```sh
target/release/examples/v9 runs/cover/pulse/build.e2ew runs/cover/pulse/combat.e2ew Silent 96720000 eval - > runs/cover/game.json
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
