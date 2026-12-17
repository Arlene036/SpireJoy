# SpireJoy V8-B · Reproduce the pilot

[Model card](../README.md) · [Full design in Chinese](V8_REVIEW.md) · [Joint network](v8_model.py) · [Collector](v8_collect.py) · [PPO](v8_train.py) · [Evaluation](v8_eval.py)

## Run locally

Use the v0.111.0 Instinct all-character policy and the simulator's default build. Leave STS2_E2E_GAME_VERSION unset. Start at the repository root. The pilot uses CPU inference and training. Keep checkpoints, trajectories and game files local.

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked --example v8_rollout
uv sync --locked
uv run --locked --with torch python -m pytest -q test_v8.py
uv run --locked python v8_collect.py warm warm2 train train2 baseline --jobs 6
uv run --locked --with torch python -u v8_train.py
uv run --locked python v8_collect.py joint --jobs 6
uv run --locked python v8_eval.py
```

The local output directory is **runs/v8b/**. The joint training checkpoint is **joint.pt**. The Rust simulator uses **build.e2ew** for out-of-combat decisions and **combat.e2ew** for combat. These files are two exports of one optimization run. To play one greedy simulated run and save its terminal record, use the following command from this directory.

```bash
target/release/examples/v8_rollout runs/v8b/build.e2ew runs/v8b/combat.e2ew Silent 88140001 greedy > runs/v8b/example.json
```

Use a fresh output directory for each experiment. The collector resumes completed files only under a matching policy, simulator binary, seed range and sampling mode. One training invocation starts from the base policy and performs two full-batch steps on one fixed panel. A further PPO iteration requires fresh trajectories from the updated policy.

## Sampling and objective

Both characters use the same weights. Each character has 12 calibration starts (88110000–88110011), 16 PPO starts (88120000–88120015) and 16 evaluation starts (88130000–88130015). The extra calibration block follows an initial eight wins in eight runs. Every initial run was retained. Policy training uses every recorded decision across entire runs. The standard softmax samples both routes at temperature 1. Evaluation uses the highest-scoring legal action. No human choices, ratings, card-specific search, future draw order or privileged value inputs enter training.

Two sigmoid value heads learn from the public state token. Before PPO they fit terminal outcomes at up to 24 evenly spaced observations per tower per calibration run, with 15 Adam steps at 0.003 on detached features. The terminal reward is one for a win and zero otherwise. Build advantages connect consecutive out-of-combat decisions. Combat advantages follow consecutive combat decisions and bootstrap from the next out-of-combat value at the boundary. The discount is one. The GAE factors are 0.97 and 0.95 respectively.

Within each character and tower, normalize advantages over genuine choices. Compute clipped PPO at 0.2 plus half the mean squared value error minus 0.002 times entropy normalized by log legal action count. A forced choice contributes only value error. Each of the four groups has weight 0.25. Accumulate gradients in length-sorted microbatches of up to 24, then clip the global norm to 0.5. Adam uses learning rate 0.00001 and epsilon 0.00001. No baseline logits are added at inference.

## Checks and boundaries

The trainer rejects mismatched action masks, initial top-choice changes or absolute logit errors above 0.003. It records gradients separately for both final blocks and both policy heads. Exported tensors must survive an exact readback. The [aggregate report](results/v8b-pilot.json) includes replay errors, decision counts, policy changes on training states, paired evaluation outcomes and card use. The [offer table](results/v8b-pilot.csv) includes all cards observed on at least one evaluation reward menu and the predefined reporting subset.

The [mechanism encoder](v8_features.py) and [annotation table](v8_archetypes.tsv) are offline design checks. Each multi-label field has unit norm when nonempty and a separate presence bit. A row must match the game build and have verified status before it can be used outside review mode. The B policy never loads this table. History, plan transfer, event prediction, counterfactual losses and synergy rewards remain proposed experiments.
