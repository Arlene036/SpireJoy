# SpireJoy V7

One shared construction policy plays Ironclad and Silent on Ascension 10. A public-state Transformer supplies action embeddings and draft scores. A smaller trainable Transformer estimates the marginal return of each option, including skip. Frozen Instinct handles combat and combat discard targets.

[Model card](https://github.com/Arlene036/SpireJoy/blob/a2d2b65deb8bbdd74e4bd80c78bc68c321b91dc5/README.md) · [Architecture](V7_ARCHITECTURE.svg) · [Policy](v7_model.py) · [Exploration](v7_data.py) · [Training](v7_train.py) · [Benchmark](v7_eval.py)

[Six-page guide to a real decision](output/pdf/SpireJoy-V7.pdf) · [All input tokens](V7_TOKENS.png) · [LaTeX source](V7_MODEL.tex)

The guide follows V7i from a 31-card deck to the final score and all four loss terms. To rebuild it, run `xelatex -jobname=SpireJoy-V7 -output-directory=output/pdf V7_MODEL.tex` twice with XeCJK, Fandol and TeX Gyre installed.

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

Prepare the effect features, the frozen construction encoder and the simulator-only branch data. The two existing training panels supply the initial representation and a set of early continuations. The final fit only updates the action Transformer. Use the same executable and inputs for all steps.

```bash
uv run --with dnfile --with dncil python extract_effects.py
uv run --locked python collect_effects.py
uv run --with torch python effect_train.py
uv run --with torch python v2_net.py
uv run --with torch python v4_data.py
uv run --with torch python v4_train.py
uv run --with torch python v4_explore.py
uv run --with torch python v6_train.py --jobs 8
uv run --with torch python v6_scale.py
uv run --with torch python v7_data.py --jobs 9
uv run --with torch python v7_train.py
uv run --with torch python v5_play.py Silent 29221001 --version V7
uv run --with torch python v5_play.py Ironclad 29221001 --version V7i
```

The joint checkpoint is `runs/v4/train/v7/policy.pt`. Both scoring modes load these parameters. The loader checks the simulator, policy, Instinct weights and feature tables. Raw trajectories, personal reviews and game-derived files stay local. Other numerical libraries and binaries may change a trajectory. Keep caches separate across builds.

## Data boundaries and losses

[Model and gradient paths](V7_ARCHITECTURE.svg) · [Objective diagram](V7_LOSS.svg) · [Reward and loss code](v7_objective.py) · [Worked example and audit in Chinese](V7_OBJECTIVE.md)

The [encoder](v4_net.py) uses typed objects for the visible state, card identity, upgrade, modifiers, copy counts, relics, potions, boss and legal actions. Each row contains 656 fields. The entity block has 256 frozen identity dimensions, 48 static features, a 32-dimensional partial effect encoding and nine simulation measurements. It is joined with 210 numerical fields, five per-object features, eight global values and 88 mechanism and interaction features. Section and action type have separate lookups. At reward screens the effect block of every token is scaled radially. If the original length is r and m is the median nonzero unupgraded entity length, the transformed length is m × asinh(r/m) / asinh(1). Zeros stay zero. This preserves direction and norm order while reducing dependence on outliers. No per-card coefficient is fitted. The encoder sees past plays and cards left in hand. It has no future draw order.

- Two pre-norm blocks with four heads each encode the set of objects. Single-head cross-attention maps each candidate to a 48-dimensional embedding. The frozen draft head was fitted by simulator-only warm-up and PPO with no reference logits or KL on reward screens.
- The [action Transformer](v7_model.py) receives one 168-dimensional row per option. This combines the embedding, nine probes, five per-object features, eight global values, 88 mechanism features, two usage predictions and eight event predictions. A linear projection feeds one pre-norm block with four 8-dimensional heads and a 96-unit feed-forward layer. Both roles share all weights.
- One panel includes all 128 earlier training menus sampled by relative rarity of mechanic combinations. On a separate panel we preassign eight floor thresholds across 96 starts per character. At the first eligible reward we branch on every option. The same frozen continuation policy plays all arms once greedily and once with matched Gumbel perturbations after the split. Temperatures are 0.23 for rewards and 0.42 otherwise. About one third of these starts also allow occasional combat errors. Starts that never reach the target menu supply no examples. Both roles from the last 16 starts are held out. All arms of a state stay together.
- Only post-decision observations determine the targets. Engine measures damage-linked resource use, repeated play pairs and hand use. Ceiling measures visible peak damage and play volume with progress. Both cover the first six turns of remaining Act 2 and 3 elite and boss fights. Missing terminal hits and incomplete mechanics limit these proxies. A centered scalar head learns the return differences. Three auxiliary forecasts share the hidden state. Each menu contributes once, using the mean of each arm's observed targets.

```text
E = .40 chain + .35 min(1, 4 repeat) + .25 hand_use
C = .55 peak + .45 pace
U = win × (.16 + .84 ((E + C) / 2)³)
G = linear(h) − menu_mean(linear(h))
L = MSE(forecasts, [win, E, C]) + MSE(G, U − menu_mean(U))
    + .5 mean_ij(max(Ui − Uj, 0) × softplus(Gj − Gi)) + .08 mean(G²)
P = .55 × 1.45 × asinh((B − max B) / 2.5)
V7i reward score = D + G
V7  reward score = D + G + .2031066 × tanh(P − menu_mean(P))
```

D is the frozen independent draft logit, B the frozen Instinct score. The coefficient uses the median score ranges on training menus. V7i excludes B on rewards at inference. Its training continuations still depend on the reference policy. Other build actions retain the earlier frozen reference and draft terms. The final 12-epoch fit uses AdamW. The actor always takes the highest evaluation score.

Human gameplay, reviews, community rates, favorite-card lists and benchmark trajectories never enter the fit. The mechanism dictionary uses names to identify effects. No reward or decision override depends on a specific name, small decks, skipping, HP remaining, changing the reference choice or matching human frequencies.

The evaluation-only [binary highlight](metrics.py) includes thresholds and a named exhaust list. The label never enters the fit. The [event summary](v4_signal.py) and [turn statistics](v2_signal.py) supply partially overlapping continuous measures. The final gain objective never scores the combined decision logits. This distinction is important when interpreting skip rates.

## Paired evaluation

The benchmark checks existing control caches and plays both scoring modes on identical starts. A previous trajectory can be reused only if recomputing every construction decision with the new policy gives the same action. The two 96-start controls remove the continuation adjustment and then the radial rescaling with the same bounded reference term. The fixed-state test uses 96 starts per character for all menus, plus the full panel for selected card diagnostics. Late comparisons replay a fixed set of existing test forks, with the original continuation after one changed action.

```bash
uv run --with torch python v4_eval.py --count 1000 --jobs 8
uv run --with torch python v5_train.py --jobs 4
uv run --with torch python v5_eval.py --count 1000 --jobs 8
uv run --with torch python v6_eval.py --count 1000 --jobs 8
uv run --with torch python v5_late.py --version V6-R --count 96 --jobs 4
uv run --with torch python v7_eval.py --count 1000 --jobs 10
uv run --with torch python v7_eval.py --ablate --count 96 --jobs 8
uv run --with torch python v7_audit.py fixed
uv run --with torch python v7_audit.py natural
uv run --with torch python v7_reliability.py
```

The [community comparison](community_eval.py) streams the Spire Codex export and saves aggregates only. Run this after training.

```bash
set -o pipefail
mkdir -p runs/v5
curl -fLsS https://spire-codex.com/exports/runs-v0.111.0.jsonl.gz | uv run --with orjson python community_eval.py
uv run --locked python v5_compare.py runs/v7/paired-1000.json
uv run --with torch python v4_blind.py --version V7
uv run --with torch python v4_blind.py --version V7i
uv run --with torch python v5_review.py --version V7 --count 1000
uv run --with torch python v5_review.py --version V7i --count 1000
```

Open `runs/v7/independent/blind.html` for V7i or `runs/v7/blind.html` for V7 before looking at the labeled viewers. Each sample has 12 wins per role and policy, comparing one scoring mode with Instinct. The V7i sample excludes all starts in the V7 sample. Scores of at least 3/5 count as enjoyable. Summarize an export using `uv run --with torch python v4_blind.py --version V7i path/to/export.json` or select `--version V7` for the other sample. Scores and notes are for evaluation only. These small samples cannot establish the population target.

## Reproduce the normalization control and loss audit

After the paired evaluation, fit the same action layer with per-token L2 normalization of the 32 effect dimensions on reward screens. This separate checkpoint lives in `runs/v4/train/v7/unit/`. The state encoder retains its original weights. Replaying the frozen checkpoints on the same Instinct menus isolates scoring changes from differences in which offers were reached.

```bash
uv run --with torch python v7_train.py --unit
uv run --with torch python v7_eval.py --unit --count 96 --jobs 8
uv run --with torch python v7_history.py --recover
uv run --with torch python v7_loss_audit.py
uv run --with torch python v5_play.py Ironclad 29221001 --version V7i-L2
```

[Training manifest](results/v7-unit-training.json) · [Paired control](results/v7-unit-96.json) · [Score decomposition](results/v7-loss-audit.json)
