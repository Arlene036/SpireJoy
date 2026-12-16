# SpireJoy V5

SpireJoy learns to build decks for Ironclad and Silent on Ascension 10 in an offline Slay the Spire 2 simulator. The construction policy can choose any legal card, skip, shop, remove, upgrade, or select a relic. Frozen Instinct plays the fights. Training uses simulator outcomes only. Community records and blind ratings stay outside the training pipeline.

[Results and model card](../README.md) · [Architecture](V5_ARCHITECTURE.svg) · [Network](v5_model.py) · [Training](v5_train.py) · [Evaluation](v5_eval.py)

## Run locally

Use Rust 1.99.1 and uv. The simulator and the frozen checkpoint target game version 0.111.0. The rule extractor needs your local copy of the game. See the [import guide](../docs/bring-your-own-game.md) and [weight documentation](../weights/README.md). Leave `STS2_E2E_GAME_VERSION` unset. The numbers in the model card come from an Apple Silicon CPU run.

Start at the repository root in a fresh checkout. This is a research harness. Local checkpoints and private run logs stay in the working directory.

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked --examples
uv sync --locked
uv run --with torch --with dnfile --with dncil python -m pytest -q
```

Build the frozen feature table, generate simulator forks and train the policy. The feature extractor uses the local v0.115.0 assembly. Use the version checks in the scripts to catch incompatible game installs. Version differences can cause missing or incorrect mechanic flags.

```bash
uv run --with dnfile --with dncil python extract_effects.py
uv run --locked python collect_effects.py
uv run --with torch python effect_train.py
uv run --with torch python v2_net.py
uv run --with torch python v4_data.py
uv run --with torch python v5_train.py --jobs 2
uv run --with torch python v5_play.py Silent 29221001
```

The checkpoint lives at `runs/v4/train/v5/policy.pt` under the simulation-only training directory. The actor checks the model fingerprint, frozen feature hashes, Instinct checkpoint and local simulator binary. Different compilers or numerical kernels can change rollouts. Use a fresh run directory when changing the protocol.

## Paired evaluation

The benchmark requires a local shallow attention control to supply the paired Instinct rollouts. It does not initialize the V5 policy. Use the same sample count for the three commands. Reduce the worker counts if needed.

```bash
uv run --with torch python v4_train.py
uv run --with torch python v4_eval.py --count 1000 --jobs 8
uv run --with torch python v5_eval.py --count 1000 --jobs 6
uv run --with torch python v5_audit.py --count 1000 --probe 96
uv run --with torch python v5_late.py --count 96 --jobs 2
uv run --with torch python v4_blind.py --version V5
```

Full runs are stored under the model fingerprint. If a cached trajectory matches every construction decision under the new policy, the same deterministic events are reused. Any disagreement triggers a new run from the start. The benchmark keeps losses and reports paired intervals by resampling starts. It uses the first 96 Instinct starts for fixed-state probes. These diagnostics hold the public state constant, including the other legal choices.

The late fork test takes the first standard Act 3 reward at floor 39 or later on each eligible start. It rolls every legal option out with the frozen policy, including skip. A single winning continuation cannot establish that the deck is complete.

The local blind page samples 12 wins per agent per character, randomizes display order and hides the policy identity. Exported scores and notes are for evaluation only. Rate a run from 0 to 5, with 3 or more counting as an enjoyable win. Use `uv run --with torch python v4_blind.py --version V5 path/to/export.json` to score the export locally. A small rating panel cannot certify a population target.

## Data boundaries and losses

Each visible row combines entity ID features, numerical card attributes, partial rule encodings and simulation measurements with local history and resource interactions. Distinct upgrade and enchantment groups receive separate deck tokens. Duplicate counts are preserved. There are no future draws or human decision labels. The policy does not receive a human build plan.

The shared candidate projection produces a policy correction and three auxiliary predictions. Only the correction enters action selection. Instinct logits are compressed by `1.45 asinh((B − max B) / 2.5)` with an additional factor of 0.55 on card reward menus. The policy adds `3.5 tanh(Δ)` to the compressed scores.

- Warm-up uses future play and hand retention rates plus win and return regression. The policy head learns a pairwise ranking weighted by the difference in simulator returns at a fork. Warm-up uses the base quality score below.
- Four batches of 32 new runs use the current stochastic build policy. About a third of training starts allow occasional lower-scoring legal plays during combat. Evaluation uses greedy combat.
- All build decisions within a run receive the same undiscounted terminal return, with inverse run-length weighting. Extra actions in a long combo do not incur a per-action discount.

```text
base     = .30 repeat + .25 pace + .25 peak + .20 hand_use
quality  = .75 base + .25 chain
return   = win × (.16 + .84 quality³)
loss     = PPOclip(.15) + .40 MSE(value) + .025 KL(policy || scaled Instinct)
         − .006 entropy + .12 MSE(usage) + .20 BCE(events)
```

[Base quality](v2_signal.py) measures repeated play pairs, play volume with damage, peak visible damage and cards remaining unused in hand. [Chain](v4_signal.py) uses the first six turns of Act 2–3 elite and boss fights. It tracks a discard followed by a matching automatic play, or extra draw or net energy gain followed by another play. Credit is capped by visible enemy HP reduction. A match cannot establish causality. The last action before combat ends can be missing.

The auxiliary event head predicts the frequency of eight events in up to three subsequent fights. They cover effect draws, net energy gains, discard prompts, eligible cards, cards selected, matched automatic plays, exhausts and player power flashes. The model gets no explicit bonus for a card name, a skip, a small deck, remaining HP, or agreement with a person.

## Optional evaluation tools

The public comparison streams the [Spire Codex export](https://github.com/ptrlrd/spire-codex) and retains aggregate counts only. Use a shell with pipeline error checks. This is a large download.

```bash
set -o pipefail
mkdir -p runs/v5
curl -fLsS https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz | uv run --with orjson python community_eval.py
uv run --locked python v5_compare.py runs/v5/paired-1000.json
uv run --with torch python v5_review.py --count 1000
```

The local `runs/v5/review.html` page shows examples with the actual deck, options, relics and later play counts. It is unblinded. Use the blind page first to preserve independent ratings.

For the separate event-prediction and early fork diagnostics, run the following after the benchmark. The predictors use simulated choices and future events. Their predictions do not change the deployed policy.

```bash
uv run --with torch python v4_forecast.py
uv run --with torch python v4_forecast_eval.py
uv run --with torch python capacity.py
uv run --with torch python capacity_eval.py
uv run --with torch python v4_explore.py
uv run --with torch python v4_contrast.py
uv run --with torch python v5_fork_probe.py
```
