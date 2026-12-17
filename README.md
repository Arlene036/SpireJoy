# SpireJoy · Pulse Cubic

A shared Transformer trains Ironclad and Silent in simulated solo A10. PPO updates deck building and combat together. Both receive one reward at the end of a run. The rule estimates burst, productive reuse and resource conversion. Recorded human play informs the hypotheses. Only simulator trajectories provide training targets.

[Full study in Chinese](spirejoy/CURVE.md) · [Observed human play](spirejoy/CURVE_VIDEO.md) · [Resource recovery](spirejoy/MATCH_VIDEO.md) · [Delayed effects](spirejoy/COVER_TRACE.md) · [Five other excerpts](spirejoy/PULSE_VIDEO.md) · [Reward](spirejoy/pulse_reward.py) · [Trainer](spirejoy/curve_trial.py) · [Fresh evaluation](spirejoy/curve_fresh.py) · [Fork probe](spirejoy/replica_probe.py)

## Evaluation

**Keep the original policy as the reference.** The primary cubic policy won 65 of 96 starts, including 17 high scores. Instinct won 72 with 20 high scores. The difference in high scores per start was −3.1 percentage points with a paired 95% bootstrap interval of −12.5 to +6.2 points. The secondary cubic policy had 18 high scores in 65 wins. Neither reached the 70% high-score share target or surpassed Instinct in high scores per start. The interval resamples both characters together by opening index and does not measure training variance.

All seven frozen policies played the same 48 fresh opening indices with both characters. Each policy took its highest-scoring legal action at every decision. A is the primary comparison. B is a secondary check that also matches the act of each sampled training menu. The two plans share training data. The last two columns show wins and high scores out of 48 starts each.

| Policy | Wins | High / wins | High / starts | Ironclad W · H | Silent W · H |
|---|---:|---:|---:|---:|---:|
| Instinct | 72/96 (75.0%) | 20/72 (27.8%) | 20/96 (20.8%) | 39 · 13 | 33 · 7 |
| A · win | 67/96 (69.8%) | 18/67 (26.9%) | 18/96 (18.8%) | 39 · 13 | 28 · 5 |
| A · linear | 65/96 (67.7%) | 18/65 (27.7%) | 18/96 (18.8%) | 35 · 12 | 30 · 6 |
| A · cubic | 65/96 (67.7%) | 17/65 (26.2%) | 17/96 (17.7%) | 37 · 11 | 28 · 6 |
| B · win | 67/96 (69.8%) | 17/67 (25.4%) | 17/96 (17.7%) | 36 · 12 | 31 · 5 |
| B · linear | 71/96 (74.0%) | 20/71 (28.2%) | 20/96 (20.8%) | 41 · 16 | 30 · 4 |
| B · cubic | 65/96 (67.7%) | 18/65 (27.7%) | 18/96 (18.8%) | 39 · 14 | 26 · 4 |

High means a win reaching the 75th percentile of calibration wins on 160 separate starts per character, using the untransformed score S. The frozen thresholds are 0.7694 for Ironclad and 0.7559 for Silent. They do not enter training. The study measures a rule-based proxy. Human enjoyment and learnability remain unmeasured.

[Primary results](spirejoy/results/curve_fresh.json) · [Secondary results](spirejoy/results/curve_supp.json) · [Training, developer panel and fixed menus](spirejoy/results/curve.json) · [Sequence checks](spirejoy/results/curve_alignment.json) · [New fork results](spirejoy/results/replica.json) · [Split-half reliability](spirejoy/results/replica_noise.json)

## Sampling and paired comparisons

Each joint policy starts from the same V8-B weights and Adam state. On 64 training starts, the [scheduler](spirejoy/pulse_schedule.py) selects one draft menu per start from the recorded main trajectory. It favors distinct options using equality of identifiers alone. Plan A matches the number of action classes in an initial random sample. Plan B matches both the number and the act. All 260 options including skips are played through to termination. Another 16 starts contribute 47 menus with four continuations for each of 191 options. Training draws 3,840 PPO rows across the main runs, 1,024 correlated branches, both towers and both characters. Each policy takes three Adam steps at learning rate 0.00012.

The separate transfer probe tests one pick at a time. Ten frozen build policies score new public menus, with predictions recorded before scoring their outcomes. The continuation policy is held fixed at V8-B. A comparison requires a strict advantage in three of four paired streams and a mean linear reward gap of at least 0.10. The [split-half check](spirejoy/replica_noise.py) selects comparisons using two streams and evaluates on the other two. Overlapping splits are dependent observations. On 87 new menus the cubic and linear policies chose identically under A and differed on one menu under B. Among comparisons with only wins in the two screening streams, the mean cubic reward advantage fell from 0.1802 to 0.0203 on the two hidden streams.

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

The policy scores each legal representative with a projection of the candidate, the state and the action kind, followed by SiLU and a scalar linear layer. The value heads estimate eventual win probability and expected cubed score times win. Inference uses the shared encoder, the selected tower and its policy head. The value heads are used only in training.

## Terminal reward

Human gameplay informed the hypotheses. No ratings, player decisions, comments or community pick rates enter training. The reward has no trainable parameters. It ignores card names, player HP, deck size, skips, raw action counts and policy scores.

Each Act III boss fight yields seven signals on [0,1]. B is peak damage, C is linked damage, U is productive reuse of a redrawn card instance, A is early linked damage, F is consecutive linked damage, P is the strongest two-turn conversion of resources into damage and spent block, and D requires a second non-overlapping conversion window. The scorer combines 65% of the higher fight and 35% of the lower fight on each axis.

```text
burst = 0.80 B + 0.20 P
cycle = 0.45 U + 0.35 P + 0.20 D
combo = 0.50 P + 0.25 C + 0.15 F + 0.10 A
s     = calibrate(character, [burst, cycle, combo])
S     = 0.70 max(s) + 0.10 sum(s)
R     = W × (0.20 + 0.80 S³)         where W = 1 on a win, 0 on a loss
```

Each style uses [frozen interpolation points](spirejoy/results/pulse-knots.json) mapping calibration quantiles 10%, 50% and 90% to 0.15, 0.50 and 0.85. The endpoints stay at 0 and 1. The binary control receives W. The linear control receives W × (0.20 + 0.80 S). Only the training target changes. All evaluations retain S and the same thresholds. PPO uses undiscounted Monte Carlo targets, clipped ratios in [0.8, 1.2], a 0.5 coefficient for the weighted value loss and a 0.002 normalized entropy bonus. At each sampled reward menu every legal action class gets a continuation. An additional term increases action log probabilities in proportion to their centered terminal return with a discount for few repeats. Forced actions are excluded from PPO.

## Reproduction

Follow [setup and parent checkpoint](spirejoy/README.md#local-setup) with simulator v0.111.0. Run the commands below from the spirejoy directory with fresh output folders and a single simulator build. Reuse the committed scoring knots. The report also needs the calibration logs and [historical fork screens](spirejoy/README.md#run-the-four-update-diagnostic). The audit uses the random and coverage reference runs below. The study reused cached initial and calibration logs with matching parent actor hashes. The comparisons reuse a single evaluation binary. The replication audit uses a second simulator executable. A fresh reproduction can use one build for all steps.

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
uv run --locked python match_trial.py collect --jobs 4
uv run --locked python match_trial.py confirm --jobs 4
uv run --locked --with torch python match_trial.py fit
uv run --locked python match_trial.py win --jobs 3
uv run --locked python match_trial.py pulse --jobs 4
uv run --locked --with torch python match_trial.py tune-win
uv run --locked --with torch python match_trial.py tune-pulse
for plan in cover matched
do
  uv run --locked --with torch python curve_trial.py fit "$plan"
  uv run --locked python curve_trial.py eval "$plan" --jobs 4
  uv run --locked python curve_fresh.py run --plan "$plan" --jobs 4
done
uv run --locked --with torch python curve_report.py > runs/curve/report.json
uv run --locked python curve_fresh.py report > runs/curve/main.json
uv run --locked python curve_fresh.py report --plan matched > runs/curve/secondary.json
uv run --locked python curve_alignment.py > runs/curve/checks.json
uv run --locked python replica_probe.py collect --jobs 5
uv run --locked --with torch python replica_probe.py predict
uv run --locked python replica_probe.py audit > runs/replica/audit.json
uv run --locked python replica_noise.py > runs/replica/noise.json
uv run --locked python coverage_fill.py gather --jobs 4
uv run --locked python coverage_fill.py verify > runs/fill/report.json
uv run --locked --with torch python -m pytest -q test_curve.py test_pulse.py
```

A separate [coverage audit](spirejoy/results/coverage_fill.json) runs every legal action in additional training menus needed to cover every observed candidate ID. Its trajectories are excluded from the reported checkpoints. The alignment check compares observed counts with the committed panels. The fork probe writes its answers once before comparing predictions with outcomes. Use fresh folders for a new split. The two ranking controls are frozen comparisons in the fork probe only.

### Run one game

Use the pair in `runs/curve/cover/pulse/` for A or `runs/curve/matched/pulse/` for B. Both policies run in the Rust v9 example. Output contains the outcome, permanent deck, draft decisions and Act III boss logs. The checkpoint pairs, source video and raw trajectories stay local. The simulator package does not install a game mod.

```sh
target/release/examples/v9 runs/curve/cover/pulse/build.e2ew runs/curve/cover/pulse/combat.e2ew Silent 96720000 eval - > runs/curve/game.json
```

## Provenance

Built on [Spire Mentor](https://github.com/tfriedel/spire-mentor) by Thomas Friedel. See the [upstream project](UPSTREAM.md), [license](LICENSE), [notices](NOTICE) and [weight documentation](weights/README.md). This independent project is unaffiliated with Mega Crit.
