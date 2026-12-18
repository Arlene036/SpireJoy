# SpireJoy V9.34 · Reproduction

[Model card](../README.md) · [Report](V934_RESULTS.md) · [Reviewed design](V9_DESIGN.md)

## Local setup

Use the v0.111.0 Instinct all-character policy with the default simulator build. Leave `STS2_E2E_GAME_VERSION` unset. The commands run on CPU. Keep simulator files, checkpoints and raw trajectories local. Start at the repository root for a fresh build. If an evaluation binary is already frozen for paired comparisons, keep it intact and skip the initial build. Use separate target directories for new collectors.

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked --example v8_rollout --example v9
uv sync --locked
uv run --locked --with torch python -m pytest -q test_v8.py test_v9.py test_v91.py test_v92.py test_v93.py test_v94.py test_v95.py test_v96.py test_v97.py test_v98.py test_v99.py test_v910.py test_v911.py test_v912.py test_v913.py test_v914.py test_v9_usage.py test_v914_cross.py test_v915.py test_v916.py test_v917.py test_v918.py test_v919.py test_v920.py test_v921.py test_v922.py test_v923.py test_v924.py test_v925_history.py test_v926.py test_v927.py test_v928.py test_v929.py test_v930.py test_v931.py test_v932.py test_v933.py test_v934.py test_v935.py
```

## Joint training with productive redraws

Prepare the continuous-weight fit below and both sets of paired continuations. Compute the [connected-turn targets](V931_REWARD.md) and control before fitting the [first-choice comparison model](V932_FOCUS.md). Both share the same actor source, optimizer, PPO targets and ranking labels.

~~~bash
uv run --locked python v931_profile.py
uv run --locked --with torch python -u v931_run.py
uv run --locked python v932_focus.py
uv run --locked --with torch python -u v932_run.py
uv run --locked --with torch python v926_pairs.py --trial 32
uv run --locked --with torch python v928_audit.py --trial 32
uv run --locked --with torch python v928_margins.py --trial 32
uv run --locked --with torch python v928_after.py --trial 32
uv run --locked --with torch python v931_audit.py --trial 32
uv run --locked --with torch python v932_shift.py --trial 32
uv run --locked --with torch python -u v933_run.py
uv run --locked --with torch python v926_pairs.py --trial 33
uv run --locked --with torch python v928_audit.py --trial 33
uv run --locked --with torch python v928_margins.py --trial 33
uv run --locked --with torch python v928_after.py --trial 33
uv run --locked --with torch python v931_audit.py --trial 33
uv run --locked --with torch python v932_shift.py --trial 33
uv run --locked python v934_profile.py
uv run --locked --with torch python -u v934_run.py
uv run --locked --with torch python v926_pairs.py --trial 34
uv run --locked --with torch python v928_audit.py --trial 34
uv run --locked --with torch python v928_margins.py --trial 34
uv run --locked --with torch python v928_after.py --trial 34
uv run --locked --with torch python v931_audit.py --trial 34
uv run --locked --with torch python v932_shift.py --trial 34
uv run --locked --with torch python v934_cap.py --trial 34
~~~

The [productive redraw target](V934_REWARD.md) uses the same simulated outcomes and [contextual ranking](V933_CONTEXT.md) as the control. Check the [training labels](results/v934-weights.json), [realized score](results/v934-reuse.json), [redraw counts](results/v934-redraw-audit.json) and [saturation audit](results/v934-cap.json). The last command reconstructs the actual score increase from encounter lengths and turn sets.

The directional audit checks [training comparisons by direction](results/v934-shift.json) and [paired discard triggers](results/v934-paired-auto.json). Action kinds 17 and 18 mean taking a card and skipping. The first kind in each comparison has the higher simulated return.

Inspect [the common scale](results/v934-blend.json), [connected score](results/v934-chain.json), [duration check](results/v934-duration.json) and [ranking audit](results/v934-rank-audit.json). [Menu counts](results/v934-pooled.csv) measure reward choices. [Whole-run additions and voluntary plays](results/v934-Silent-decks.json) use a separate local observer. [Late-boss events](results/v934-usage.csv) cover the final encounters reached by each policy. [Participation](results/v934-participation.csv) counts distinct plays on qualifying paths in those encounters on wins only. A play can fill several positions. The total number of participating plays counts it once. Missing rows indicate no recorded play in that window. With the optional local observer output and the after.csv audit present, the participation audit also writes a [combined Silent table](results/v934-Silent-windows.csv). Reward columns count menu decisions, run columns count permanent additions and voluntary plays, boss columns cover final encounters reached, and won_boss columns restrict those events to wins. A pick and a manual play in one run do not prove that the exact copy selected was played.

## Joint training with continuous ranking weights

Prepare the eight-draw control below, then run the [weighted comparison](V929_RANKING.md) from this directory. Both runs use the same frozen continuations.

~~~bash
uv run --locked python v929_weight.py
uv run --locked --with torch python -u v929_run.py
uv run --locked --with torch python v926_pairs.py --trial 29
uv run --locked --with torch python v928_audit.py --trial 29
uv run --locked --with torch python v928_margins.py --trial 29
uv run --locked --with torch python v928_after.py --trial 29
~~~

Use [paired outcomes](results/v929-blend.json) and [community and policy counts](results/v929-pooled.csv) for evaluation. In [the ranking audit](results/v929-rank-audit.json), the actual group counts continuously weighted comparisons. The pooled and original groups keep fixed reference thresholds. The observer used for [full-run additions and plays](results/v929-Silent-decks.json) is local and separate from training and model selection. The final boss events in [usage.csv](results/v929-usage.csv) cover a shorter window.

## Joint training with eight paired draws

Prepare the blended-outcome control and the matched second set of four action streams. The [ranking specification](V928_RANKING.md) describes the split between ranking and PPO. Run the commands below from this directory.

```bash
test -x runs/v918/build/release/examples/v9 || cargo +1.99.1 build --release --locked --example v9 --target-dir runs/v918/build
uv run --locked --with torch python v918_collect.py
uv run --locked python v928_eight.py
uv run --locked --with torch python -u v928_run.py
uv run --locked --with torch python v926_pairs.py --trial 28
uv run --locked --with torch python v928_audit.py
uv run --locked --with torch python v928_margins.py
uv run --locked --with torch python v928_after.py
```

The eight-draw runner verifies cohort alignment, rewards, optimizer lineage and direct rank coverage. Use `runs/v928/blend.json` for evaluation, `rank-audit.json` for the actual four- and eight-draw labels and `margins.json` for changes to the skip score on fixed menus. The historical and common four-draw transfer comparisons are in `mean_blend-transfer.json`. The separate `after.csv` diagnostic checks for any subsequent draw in the same turn after a manual play finished in a recorded Act III boss fight. It does not assume the play caused the draw.

## Joint training with blended combat outcomes

Prepare the diminishing interaction control in the following section. The [reward specification](V927_REWARD.md) defines the single change to scoring.

```bash
uv run --locked --with torch python -u v927_run.py
uv run --locked --with torch python v926_pairs.py --trial 27
```

The runner checks the training labels, updates both towers, verifies all four checkpoints and evaluates the frozen actors. Use `runs/v927/blend.json` for paired metrics on both scales, `panels.json` for same-start diagnostics, `pooled.csv` for natural choices and `usage.csv` for late-fight usage. The local observer separately checks full-run plays and permanent additions. Keep raw games and weights local.

## Joint training with diminishing interaction credit

Prepare the matched persistent-interaction control and the same frozen A and B batches below. From this directory run

```bash
uv run --locked --with torch python -u v924_run.py
```

The runner uses the full-fight reward and reruns the comparison with decreasing increments. It verifies checkpoint lineage and label counts at all four steps. Use `runs/v924/curve.json` for the paired scores, `pooled.csv` for natural reward choices and `usage.csv` for late-fight usage. Full-run manual plays and permanent additions require a separate frozen observer. No training path reads observer outputs.

## Joint training with persistent interaction credit

Prepare the full-fight control below. For the separate credit audit, the two original training batches suffice. From this directory run

```bash
uv run --locked --with torch python -u v923_run.py
uv run --locked --with torch python v923_credit.py
```

The comparison runner checks matched updates and natural panels. Use `runs/v923/effects.json` for paired scores under both reward definitions and `runs/v923/credit.json` for the direct PPO advantage audit. The older `boss.json` table uses eight turns only. The [specification](V923_REWARD.md) describes observation limits and score sensitivity. Checkpoints, raw replays and private observations stay local.

## Full-fight reward

Prepare the matched control and frozen A and B batches using the setup sections below. Run from this directory.

```bash
uv run --locked --with torch python -u v922_run.py
```

The runner checks the four joint updates against the control, then audits both observation windows on the same trajectories. The two-boss full-fight scores are in `runs/v922/windows.json`. The older eight-turn reference remains in `boss.json`. Use `usage.csv` for boss-only plays. The separate whole-run replay summary is local-observer dependent. Keep checkpoints, trajectories and frozen binaries local.

## Fixed exploration adjustment

Prepare the matched control and both frozen exploration batches below. From `spirejoy/` run

```bash
uv run --locked --with torch python -u v914_run.py
uv run --locked --with torch python v9_usage.py runs/v914 V9.14 runs/v913 V9.13
```

Both policies start from the same original weights and optimizer. The runner checks the recorded menus, every simulated reward draw, the training budget, ranking counts and checkpoint lineage. It reuses the same two batches across four joint updates. The frozen model and optimizer are local in `runs/v914/V9/`. The `complete` marker covers the primary comparison. Rerunning resumes verified checkpoints.

The standalone audit reads both evaluation panels only after the models are frozen and checks reward counts against the pooled table. It writes `runs/v914/usage.csv` for every card. The suffix `_runs` counts distinct starts. Within combat, instance IDs are scoped to one Act III boss. Repeated manual play requires the same instance on at least two turns of one fight without an observed generation event. A reward choice and a later play on the same run do not prove the same copy was used.

For a separate diagnostic, use `uv run --locked --with torch python -u v914_cross.py`. It holds each full Build or Combat export fixed in turn while switching the other export. The two original arms reuse all 96 starts per character. Two additional arms replay the same starts without exploration. The standalone evaluation writes `runs/v914/cross/summary.json` and never updates model weights. Then run `uv run --locked --with torch python v914_splits.py` to verify the pooled contrasts, compare the disjoint panels and measure dependence on individual starts in `runs/v914/cross/splits.json`.

## Exploration on autonomous card rewards

Prepare the two-boss mean control and the two frozen training panels below. The setup sections list dependencies in reverse execution order. The collector needs the original reference executable under `runs/v97/build/` and the reference menu schedules. Keep all frozen binaries in place. Run from `spirejoy/`.

```bash
cargo +1.99.1 build --release --locked --example v9 --target-dir runs/v913/build
uv run --locked --with torch python -u v913_collect.py
uv run --locked --with torch python -u v913_run.py
uv run --locked --with torch python v913_sensitivity.py
```

The collector replays both matched schedules and verifies each autonomous reward action against the simulator random stream. Only post-fork autonomous reward menus use the compressed score gaps. The runner validates both panels, restores the original policy and optimizer, then performs four joint updates in A, B, A, B order. Rerun the commands to resume validated checkpoints. Evaluation keeps the original untempered greedy decisions.

The checkpoint and optimizer stay local in `runs/v913/V9/`. The marker `runs/v913/complete` covers training and evaluation. In that run directory, see `boss.json` for the two-encounter mean, `pooled.csv` for card counts, `combined.csv` for training coverage by parent, `mean-transfer.json` for ranking and `sensitivity.json` for local derivatives at equal odds. The last file comes from the separate sensitivity command. The detailed support tables include repeated menu visits within each parent run.

## Two-boss mean reward

Prepare the matched peak control and its frozen rollouts with the commands below. Run the following from `spirejoy/`.

```bash
uv run --locked --with torch python -u v911_run.py
uv run --locked --with torch python v911_audit.py
```

The runner verifies the control checkpoints and both training batches, then rebuilds all four joint updates from the original rollout checkpoint. It averages the two boss scores in the win-weighted target and the simulated pair comparisons. The terminal win indicator, calibration and sampled rows stay fixed. Rerunning resumes completed steps. The local checkpoint, optimizer and exports are in `runs/v911/V9/`. The marker `runs/v911/complete` covers training and evaluation. The separate audit writes `motion.json` and checks the decomposition of the Build head update against all four saved checkpoints.

In `runs/v911/`, use `boss.json` for the two-encounter mean, `pooled.json` for the historical peak metric and deck statistics, and `mean-transfer.json` for pair comparisons under the training reward. The unprefixed `transfer.json` evaluates both policies against the peak labels. Both actor exports and all trajectories stay local.

## Alternating joint updates

Prepare the complete four-update single-batch control below. Keep the collector binary built under `runs/v97/build/` and the frozen menu schedule. Run from `spirejoy/`.

```bash
uv run --locked --with torch python -u v910_collect.py
uv run --locked --with torch python -u v910_run.py
uv run --locked --with torch python v910_boss.py
```

Batch B uses the second prespecified group of eight training starts per character. The collector checks the natural trajectories and every legal branch. The runner reuses the control's identical first update and optimizer state, then takes three steps using B, A and B. It checks the complete checkpoint chain before paired evaluation. Batch A diagnostics go in `runs/v910/`, batch B diagnostics in `runs/v910/blockB/`, and the combined support table in `runs/v910/support.csv`. The two-encounter diagnostic leaves the training target unchanged. Local exports and optimizer state are in `runs/v910/V9/`.

## Ranking with a reference spread

Prepare the unscaled four-epoch control and its evaluation panels below. Run from `spirejoy/`.

```bash
uv run --locked --with torch python -u v99_run.py
```

The runner loads the same rollout source and optimizer, checks the batch against the saved action and value inputs, and repeats four joint updates. Only the pairwise ranking term uses normalized logits. The runner also checks agreement by comparison type on training and disjoint historical samples. The local checkpoint and policy exports are in `runs/v99/V9/`. Each completed epoch can be resumed with the same command.

## Four joint epochs

Prepare the one-epoch checkpoint, frozen source and paired panels described below. The archived disjoint rollout grid is needed for the transfer audit. These commands resume from validated intermediate checkpoints.

```bash
uv run --locked --with torch python -u v98_run.py
uv run --locked --with torch python v98_transfer.py
uv run --locked --with torch python v98_scale.py
uv run --locked --with torch python v98_pooled.py
uv run --locked --with torch python v98_support.py
```

The trainer reconstitutes the original batch, checks its source against the saved logits and hidden states, then restores the first epoch's optimizer. It keeps the same action support, advantages and rollout distributions in all four passes. Local exports and optimizer state are in `runs/v98/V9/`. The scale audit removes the per-menu mean before projecting the new logits onto the control. The pooled evaluation checks simulator and policy hashes on both panels before scoring.

## All autonomous continuation rewards

First prepare the continuation exploration control and its paired evaluations below. Run these commands from `spirejoy/`. The collector requires the same simulator version, source policies and training grid as the control.

```bash
cargo +1.99.1 build --release --locked --example v9 --target-dir runs/v97/build
uv run --locked --with torch python -u v97_collect.py
uv run --locked --with torch python -u v97_run.py
uv run --locked --with torch python v97_audit.py
uv run --locked --with torch python v97_optimizer.py
```

The replay checks the complete records, critic inputs and originally retained policy rows before training. The extra rows are used only to replace sampled continuation rewards at fixed total weight per parent. The audit compares untempered action probabilities on the same public states with both the rollout source and the subsampling control. Positive and negative groups use the sign of the normalized PPO advantage. Local policy exports and optimizer state are in `runs/v97/V9/`.

## Continuation exploration

Prepare the learning rate control below, including its paired repeat. Run these commands from `spirejoy/`. Keep the same greedy evaluation executable throughout. The separate release directory isolates the training collector.

```bash
cargo +1.99.1 build --release --locked --example v9 --target-dir runs/v96/build
uv run --locked --with torch python -u v96_run.py
uv run --locked --with torch python v96_audit.py
uv run --locked --with torch python v96_choices.py
uv run --locked --with torch python -u v96_repeat.py
```

The collector raises the sampling temperature to four on autonomous reward screens after an intervention. The audit checks both routes and their 256-dimensional state vectors through the first such screen. The coverage table counts autonomous choices and PPO draws separately, including choices on branches which ultimately won. Decisions sharing a parent can be highly correlated. The repeat reuses verified reference games from a separate validation panel. Local policy exports and optimizer state are in `runs/v96/V9/`.

## Build policy learning rate

Prepare the trace control and its prerequisites below. Use the same release executable for all evaluations. The separate audit binary allows local comparisons with a frozen evaluation executable.

```bash
uv run --locked --with torch python -u v95_run.py
uv run --locked --with torch python v95_transfer.py
cargo +1.99.1 build --release --locked --example v9 --target-dir runs/v95/trace-build
uv run --locked --with torch python -u v95_paths.py
uv run --locked --with torch python -u v95_repeat.py
```

The runner changes only the optimizer step on the Build policy head. It checks every other tensor against the control. Local weights and optimizer state are in `runs/v95/V9/`. The audit replays divergent records with a pair of hybrid policies. The repeat evaluates both policies and the baseline on 48 additional matched starts per character. Keep individual decision logs, including `switches.json`, local.

## Build trace experiment

After preparing the context sampling experiment and its prerequisites below, run these commands from `spirejoy/`.

```bash
uv run --locked python -u v94_verify.py
uv run --locked --with torch python -u v94_run.py
uv run --locked --with torch python v94_credit.py
uv run --locked --with torch python v94_switches.py
```

The reference replay checks all archived observations, picks, terminal states and recorded events. The learner verifies the frozen fork schedule, source weights, loss settings and ranking summaries. Only the Build GAE parameter changes. Checkpoints, paired evaluations, and the local-only inspection of changed menus live under `runs/v94/`. The runner checks file locks and reuses verified checkpoints and completed games. Keep `switches.json` local.

## Paired ranking experiment

Prepare the coverage experiment below through the source checkpoint and the training and confirmation grids. Run these commands from `spirejoy/`.

```bash
uv run --locked --with torch python -u v92_rank.py
uv run --locked --with torch python v92_report.py
```

The learner starts from the same four-update source as the coverage experiment. It repeats the PPO draw and verifies every PPO summary against the control. The only treatment is a new filter for the ranking objective. A single training start and all its forks stay together. Data from the confirmation grid, additional probes and human choices have no role in learning or checkpoint selection. The fixed-menu and paired reports compare V9.2 to V9.1. The second menu table uses V8-B as its reference. The two policy exports and optimizer state are under `runs/v92/V9`.

## Context sampling experiment

This experimental runner uses the same loss and source weights in two arms. Install the prerequisites above and prepare the source checkpoints, calibration, historical training logs and V9.2 evaluation panel as described here. Run from `spirejoy/`.

```bash
uv run --locked python v93_profiles.py
uv run --locked --with torch python v93_schedule.py
uv run --locked --with torch python -u v93_run.py
uv run --locked --with torch python v93_audit.py
```

The scanner tags cards by co-occurrence with extra draws, discards, energy gains and exhausts of other cards during a logged play in historical simulator training runs. The observations can include passive triggers. A tag requires at least two distinct training parents with the card played, with at least half of those parents recording the event on at least half of the plays. Only the sampler uses the tags. Deck fractions are binned at 5%, 10% and 15%. A contrast counts once per block, character, act and offered identity if two distinct parents differ by at least two band steps in total. Upgraded copies share their base identity in this diagnostic.

The screen covers four independent blocks of eight starts per character. The paired training pilot always uses the first block. Each arm reuses the source model and the same training starts and per-act option counts. The context sampler optimizes contrasts while preserving at least the count of previously untried identities. Individual identities may differ. To recover an interrupted pilot, check `runs/v93/progress.json` and the process first, then rerun `v93_run.py`. A file lock guards the paired runner. Completed inputs, models and evaluations stay in separate directories under `runs/v93/`. The paired comparison uses ID as its control.

## Coverage experiment

First prepare the parent, four-update source checkpoint, paired evaluation panels and historical screens described below. Use the same simulator, calibration and source policy throughout. Keep the local source executable as `runs/v9/actor` before rebuilding if resuming an older collection recorded with that executable. The collector checks the recorded hash.

Run from `spirejoy/` after the prerequisites are present.

```bash
uv run --locked python -u v91_collect.py
uv run --locked python -u v91_probe.py
uv run --locked --with torch python -u v91_run.py
uv run --locked python v91_audit.py
uv run --locked python v91_replay.py Silent MASTER_PLANNER CORROSIVE_WAVE
uv run --locked --with torch python v91_cases.py
uv run --locked --with torch python v91_report.py
uv run --locked --with torch python v91_control.py
```

The collector first records natural menus, then fixes a schedule from exposure counts alone. It reproduces the previous sampler's menu and action counts within each character, parent and act. It replays the resulting schedule and checks every action, repeat and natural trajectory. Twelve presampled menus use new action randomness for a second measurement. Five additional menus cover the remaining unseen offers for diagnosis. Both checks are excluded from learning. Only `runs/v91/train` contributes to the update. The training and assessment command can start once `runs/v91/train.complete` exists.

The checkpoint is in `runs/v91/V9`. Its arm key V9 denotes the same objective as the source. In the public tables V9 is the source and V9.1 is the updated model. Use the two matching exports for inference.

```bash
target/release/examples/v9 runs/v91/V9/build.e2ew runs/v91/V9/combat.e2ew Silent 96109999 eval -
```

The optional replay command above audits two cases requested by the player after training. It reconstructs the original action streams, verifies the stored reward choices, end states and boss event logs, and counts shop removals and turns with a legal play. The card arguments filter the report only. Open `runs/v91/cases.html` locally to browse full states and branches by card name. The reports in `results/v91-*` contain aggregates only. The control reuses the identical PPO sample, checks the full update against its saved weights and omits only the current ranking gradient. It runs on the frozen menus and has no separate win-rate evaluation. Pre-existing training and evaluation splits remain disjoint. Repeated use of the 48-start diagnostic panel limits inference. The 1,000-start test split remains reserved.

## Parent checkpoint

V9-3 needs both trainable weights and Adam state in `runs/v8b/joint.pt` and the matching Rust policy exports `build.e2ew` and `combat.e2ew`. Skip this section if all three already exist. The initialization uses 12 separate value-calibration starts and 16 complete PPO starts per character. The critic heads fit simulator outcomes on detached features. The joint policy takes two steps on the PPO panel.

```bash
uv run --locked python v8_collect.py warm warm2 train train2 --jobs 6
uv run --locked --with torch python -u v8_train.py
```

## Prepare the fixed source checkpoint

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
