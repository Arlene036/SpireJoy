# Reproducing the paired terminal-return experiments

Run from `spirejoy`. Start with the [local research setup](README.md#local-setup), the pinned v0.111.0 simulator and the two verified [parent policies](SPAN.md). This is a local checkpoint experiment. A fresh Git clone lacks those files, the base weights, replay caches and the original fixed-menu audit panel. The published summaries provide hashes for matching a local checkout. Each inference archive can be used without the training cache if the matching simulator, code and calibration files are available.

## Run one game

Unpack the local Relay or Flux archive into the corresponding `unpacked` directory. Use the three weights together. The first command builds the ordinary research simulator. A full trace contains the action log and skips the additional scoring pass.

```sh
cargo +1.99.1 build --release --locked --example v9
uv run --locked python relay_views.py play Silent 97070000 --folder runs/relay/unpacked/relay
uv run --locked python relay_views.py play Ironclad 97070000 --folder runs/relay/unpacked/binary
uv run --locked python flux_views.py play Silent 97070000 --folder runs/flux/unpacked/flux --full
```

For the short Flux summary, the replay observer must be available under the local Horizon build tree. In that environment, run `uv run --locked python -c 'from relay_trace import build; build()'` once, then omit `--full`. The observer validates the ordinary log before measuring delayed credit. Neither observer is needed to select an action.

## Training and evaluation

Each command checks the required local inputs. Keep raw logs, snapshots, optimizer states and model files under the ignored `runs` tree. Never combine runs from different builds. The evaluation seeds differ from the training and final test seeds.

```sh
for src in binary span; do
    uv run --locked python axis_rollout.py "$src" --jobs 3
    uv run --locked --with torch python relay_cache.py "$src"
    uv run --locked --with torch python relay_fit.py "$src"
    uv run --locked python relay_coverage.py "$src"
done
uv run --locked python relay_trial.py instinct parent prev_rule relay binary continued --jobs 4
uv run --locked --with torch python relay_views.py choices
uv run --locked python relay_views.py report
uv run --locked python relay_views.py review
uv run --locked python relay_views.py package
```

For the delayed-credit experiment, use the same training batch as the win-only arm. The data collector also needs the generated Prism training example and a local build tree matching the hashes. The [observer](flux_observe.py) checks each replay against the original trajectory, action tensor and hidden states. The [fit](flux_fit.py) checks that the sample fingerprint matches Relay.

```sh
uv run --locked python -c 'from relay_trace import build; build()'
uv run --locked python flux_observe.py --build --jobs 2
uv run --locked --with torch python flux_fit.py
uv run --locked python flux_trial.py --jobs 3
uv run --locked python flux_eval.py relay binary flux --jobs 2
uv run --locked --with torch python flux_views.py choices
uv run --locked python flux_views.py report
uv run --locked python flux_views.py review
uv run --locked python flux_views.py package
```

Both packaging steps check the inference files against the published actor hashes, extract the archive and reproduce a complete win per character for every bundled policy. The offline pages compare [real rollout decisions](RELAY_USAGE.md) and fixed menus. The [context probe](RELAY_CONTEXT.md) and [exploration trials](RELAY_EXPLORATION.md) are separate post-training analyses. The code never imports those diagnostics into the loss.

## Compare summaries

The published results omit the optimizer seed. The local training manifest retains it. Run after generating the reports, before packaging a matched reproduction.

```sh
uv run --locked python - <<'PY'
import json
from pathlib import Path
from horizon_report import public_training

for tag in ("relay", "flux"):
    d = json.loads(Path(f"runs/{tag}/report.json").read_text())
    d["training"] = public_training(d["training"])
    assert d == json.loads(Path(f"results/{tag}.json").read_text())
PY
```
