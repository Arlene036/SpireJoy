# SpireJoy V6-R

SpireJoy is a research policy for deck construction in the Slay the Spire 2 simulator. It plays Ironclad and Silent on Ascension 10. It learns to rank card rewards, skip, shopping, removals, upgrades and relic options. Frozen Instinct handles combat, including discard targets. Only simulation data enters training.

[Model card](../README.md) · [Architecture](V6_ARCHITECTURE.svg) · [Draft scorer](v6_model.py) · [Training](v6_train.py) · [Scale calibration](v6_scale.py) · [Evaluation](v6_eval.py)

## Run locally

Use Rust 1.99.1 and uv. Start at the project root in a fresh checkout. See the [game import guide](../docs/bring-your-own-game.md) and [weights documentation](../weights/README.md). Leave `STS2_E2E_GAME_VERSION` unset. The simulator and Instinct weights target v0.111.0. The local effect extractor uses a v0.115.0 game install, so some mechanism flags may be incomplete or inaccurate. This experiment ran on Apple Silicon with CPU inference.

```bash
rustup toolchain install 1.99.1 --profile minimal
uv run --no-project scripts/fetch_weights.py --net allchar
cd spirejoy
cp ../sts2-pycli/data/e2e/allchar_e2e_d11000_ema0999.e2ew net.e2ew
cargo +1.99.1 build --release --locked --examples
uv sync --locked
uv run --with torch --with dnfile --with dncil python -m pytest -q
```

Generate structured rule features, action probes and training forks. Train the independent draft head, calibrate the frozen score scale and play one paired start.

```bash
uv run --with dnfile --with dncil python extract_effects.py
uv run --locked python collect_effects.py
uv run --with torch python effect_train.py
uv run --with torch python v2_net.py
uv run --with torch python v4_data.py
uv run --with torch python v6_train.py --jobs 2
uv run --with torch python v6_scale.py
uv run --with torch python v5_play.py Silent 29221001 --version V6-R
```

Both `policy.pt` and `scales.json` under `runs/v4/train/v6/` are needed for the calibrated policy. Local files include hashes of the simulator, Instinct weights and feature tables. Different binaries or numerical kernels can change a trajectory. Keep experiment directories separate when changing the training protocol. Raw trajectories, game files, local checkpoints and blind reviews stay on your machine.

## Data boundaries and losses

Every construction choice receives the visible state. Typed tokens cover context, cards with upgrade and modifier information, copy counts, relics, potions, the boss and legal actions. Each row has 656 features. The entity block contains a frozen 256-dimensional identity, 48 static features, a 32-dimensional rule encoding and nine probe statistics. The remaining inputs include visible numerical values, history, resource supply and pairwise products. The [feature builder](v4_net.py) encodes partial mechanics. There is no future draw order or human plan.

Two pre-norm Transformer blocks contextualize the rows. A single-head candidate cross-attention layer reads the resulting set. Each legal action receives a learned score from the same projection. Auxiliary heads predict the win and return, subsequent play and retention, and eight event frequencies in the next one to three fights. The actor uses only the policy head and the applicable frozen contribution.

- Warm-up uses 64 simulator starts, including 61 reward screens with all 247 alternatives rolled out. It fits usage and value on 5,238 simulator targets. The policy head learns pairwise rankings weighted by simulated return differences, with the frozen score subtracted before ranking. Warm-up uses the base quality score.
- Four on-policy batches of 32 runs sample construction actions. About one third of starts permit occasional lower-scoring combat moves. Terminal returns are undiscounted, with inverse trajectory-length weighting. The card-reward menu includes skip. All actions on that menu use zero frozen score and zero reference KL during PPO.
- Inference scales the frozen contribution on reward screens by the ratio of the median within-menu score ranges across 1,438 original warm-up menus. The ratio is shared across characters. It uses no outcome, human choice or evaluation statistic. Other construction menus keep the original contribution throughout.

```text
base     = .30 repeat + .25 pace + .25 peak + .20 hand_use
quality  = .75 base + .25 chain
return   = win × (.16 + .84 quality³)
loss     = PPOclip(.15) + .40 MSE(value) + .025 I(other menu) KL(policy || reference)
         − .006 entropy + .12 MSE(usage) + .20 BCE(events)
prior    = 1.45 asinh((B − max B) / 2.5)
score    = 3.5 tanh(Δ) + α × .55 prior       on reward screens
         = 3.5 tanh(Δ) + prior               on other construction menus
α        = 0 during PPO, 0.2031066 at evaluation for this checkpoint
```

[Base quality](v2_signal.py) measures repeated play pairs, play volume with damage, peak visible damage and cards left unused in hand. [Chain](v4_signal.py) measures damage alongside discard and automatic play matches or extra draw or net energy gain followed by another play. It covers the first six turns of Act 2 and 3 elite and boss fights. Matches cannot establish causation. The final action in a fight can be missing. There are no rewards for specific cards, small decks, skipping, remaining HP, changing the reference policy or matching human choices.

## Paired evaluation

The benchmark uses cached Instinct trajectories and a residual control. Generate those independently if absent. These checkpoints do not initialize the trainable draft network. Use the same simulator and test panel throughout.

```bash
uv run --with torch python v4_train.py
uv run --with torch python v4_eval.py --count 1000 --jobs 8
uv run --with torch python v5_train.py --jobs 4
uv run --with torch python v5_eval.py --count 1000 --jobs 6
uv run --with torch python v6_eval.py --count 1000 --jobs 8
uv run --with torch python v6_eval.py --cross --count 96 --jobs 4
uv run --with torch python v6_audit.py --count 1000 --probe 96
uv run --with torch python v6_matched.py
uv run --with torch python v6_exposure.py
uv run --with torch python v5_late.py --version V6-R --count 96 --jobs 2
```

The paired panel runs both the independent and calibrated scoring rules from the start with greedy combat. The crossed controls swap scoring rules between training regimes. The fixed-state audit uses the first 96 Instinct runs per character. The matched card analysis evaluates all relevant Instinct reward menus after training. The late fork rolls every alternative forward at the first standard Act 3 card reward on floor 39 or later. One run per option cannot establish the best choice under other draws.

Two optional initialization controls remove warm-up or replace frozen ID embeddings with stable random vectors. Both use the independent scoring rule. Run these commands after generating the paired panel.

```bash
uv run --with torch python v6_train.py --regime cold --jobs 2
uv run --with torch python v6_train.py --regime fresh_id --jobs 2
uv run --with torch python v6_controls.py --count 96 --jobs 2
```

## Optional reviews

The local blind page samples 12 wins per agent per character from disjoint, randomly assigned starts. It hides model identity. Scores of 3–5 count as enjoyable. Use `uv run --with torch python v4_blind.py --version V6-R path/to/export.json` to summarize an export. These ratings and notes stay outside training. A small panel cannot certify the population target. Complete the blind review before opening the labeled case viewer.

```bash
uv run --with torch python v4_blind.py --version V6-R
```

The [Spire Codex](https://github.com/ptrlrd/spire-codex) comparison streams a large public archive and keeps aggregate counts. The local viewer includes actual decks, relics, options and subsequent plays.

```bash
set -o pipefail
mkdir -p runs/v5
curl -fLsS https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz | uv run --with orjson python community_eval.py
uv run --locked python v5_compare.py runs/v6/paired-1000.json
uv run --with torch python v5_review.py --version V6-R --count 1000
uv run --with torch python v5_review.py --version V6 --count 1000
```

Open `runs/v6/blind.html` or `runs/v6/review.html` in a local browser. The slider recomputes one decision with a different reference coefficient while preserving the recorded continuation. The linked independent view includes every Master Planner pick in panel order.
