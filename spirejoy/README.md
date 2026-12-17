# SpireJoy V9-3 · Reproduction

[Model card](../README.md) · [Report](V9_RESULTS.md) · [Reviewed design](V9_DESIGN.md)

## Local setup

Use the v0.111.0 Instinct all-character policy with the default simulator build. Leave `STS2_E2E_GAME_VERSION` unset. The commands run on CPU. Keep simulator files, checkpoints and raw trajectories local. Start at the repository root.

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked --example v8_rollout --example v9
uv sync --locked
uv run --locked --with torch python -m pytest -q test_v8.py test_v9.py
```

## Parent checkpoint

V9-3 needs both trainable weights and Adam state in `runs/v8b/joint.pt` and the matching Rust policy exports `build.e2ew` and `combat.e2ew`. Skip this section if all three already exist. The initialization uses 12 separate value-calibration starts and 16 complete PPO starts per character. The critic heads fit simulator outcomes on detached features. The joint policy takes two steps on the PPO panel.

```bash
uv run --locked python v8_collect.py warm warm2 train train2 --jobs 6
uv run --locked --with torch python -u v8_train.py
```

## Run the four-update diagnostic

Run the following commands in this directory. Use the same Rust executable for all groups. An existing run resumes at the first incomplete checkpoint. A lock prevents concurrent supervisors in the same directory.

```bash
uv run --locked --with torch python -u v9_run.py --jobs 8 --threads 3
uv run --locked python v9_audit.py
```

The default run preserves all four first-step checkpoints, continues only the main arm through update 4, and compares it with V8-B at updates 1 and 4. Use `--first-only` to stop after the first equal-budget update. The larger study is paused and requires an explicit `--full` flag. Progress and failures are recorded in `runs/v9/status.json`. The first rollout grid is shared because all four policies start with identical logits. Subsequent grids use each arm's own weights. Each update uses 8 natural starts per character. The complete state chain drives both GAE calculations. To bound memory, the sampler uniformly retains up to 128 rows per tower per natural trajectory and four per tower per suffix, plus every natural menu for ranking. The training step draws 4,096 weighted rows across character, tower and source strata. Short strata can reuse rows. Each step fits a single accumulated gradient, so clipping has little effect at the initial on-policy ratio. The KL in the training summary is measured **after** the step on the selected menus.

The calibration and paired diagnostic panels use 160 and 48 starts per character. The 1,000-start final split is reserved for the larger study. The evaluation also reads the three frozen reference policies and a fixed set of historical public menus. Rebuilding those local fixtures requires the parent setup above and the following commands. Skip these commands when the exports and screens already exist.

```bash
cargo +1.99.1 build --release --locked --example v8_fork --example v8_late
uv run --locked python -u v8_fork.py sample --jobs 8
uv run --locked --with torch python -u v8_fork_train.py practice
uv run --locked --with torch python -u v8_fork_train.py fit
uv run --locked --with torch python -u v8_fork_train.py balance
uv run --locked python -u v8_fork.py instinct parent ppo_only fork balanced --jobs 8
uv run --locked --with torch python -u v8_fork_audit.py --jobs 6
uv run --locked --with torch python -u v8_late.py --jobs 8
uv run --locked --with torch python -u v8_fork.py extended --jobs 8
```

Checkpoints live under `runs/v9/r{0,1,2}/{00..31}/{V9,W,P,F}/`. Each includes optimizer state, two actor exports and gradient statistics. Always pair the two files from the same checkpoint. For example, after the first update run one greedy game with

```bash
target/release/examples/v9 runs/v9/r0/00/V9/build.e2ew runs/v9/r0/00/V9/combat.e2ew Silent 96109999 eval -
```

The `quick-1` and `quick-4` folders contain paired outcome summaries, per-card offer and pick counts, and matched-menu diagnostics. Follow `runs/v9/progress.md` for local updates. Public aggregates omit raw trajectories. Training stops on incomplete grids, missing winning boss logs, invalid replay or non-finite gradients. Inspect the offending run before resuming. Rerunning with changed input hashes requires a separate experiment directory.

## Diagnose the fixed checkpoints

After the quick run, regenerate the tables in this order from the same local simulation files. The first three commands also work at the first checkpoint.

```sh
uv run --locked --with torch python v9_diagnose.py
uv run --locked --with torch python v9_stability.py
uv run --locked --with torch python v9_compare.py
uv run --locked --with torch python v9_blind.py
```

The quick run keeps sampled matrices from its four updates for before-and-after comparisons. The longer factorial run prunes later matrices. Stability checks compare matched continuations within each parent. Three unanimous repeats predict the held-out fourth, rotating the withheld index. The sign-swap comparison enumerates the 16 possible sign patterns per pair at fixed absolute differences. Its expectation is a noise diagnostic, not an estimated count of incorrect labels.

The local audit page is `runs/v9/blind/review.html`. It samples six wins from each policy per character, with disjoint randomized starting pools. Greedy replay recovers public menu tokens. Cards, battle events, purchases of removals and outcomes must match their stored records. The reviewer can leave notes and export ratings. Keep the key and ratings local. For a complete export, run `uv run --locked python v9_blind.py --score /path/to/spirejoy-v9-audit.json`. The score command reports the fractions at the predefined 3/5 and 4/5 thresholds. It never reads free text into the model. A 6-win group gives only a preliminary estimate.
