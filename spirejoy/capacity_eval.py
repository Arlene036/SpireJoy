"""Compare frozen predictors on identical independent simulator trajectories."""

import json

import numpy as np
import torch

from capacity import DEST, INIT, VARIANTS, Probe, examples
from v2_env import ROLES, load
from v2_train import digest
from v4_data import TEST, D
from v4_forecast import PATH, predict, projection
from v4_signal import TARGETS
from v4_train import AGENT
from v5_eval import ROOT


def difference(a, b):
    delta = a - b
    rng = np.random.default_rng(561)
    i = rng.integers(len(delta), size=(5000, len(delta)))
    return {
        "delta": float(delta.mean()),
        "bootstrap95": np.quantile(delta[i].mean(1), [0.025, 0.975]).tolist(),
    }


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    log = json.loads((DEST / "train.json").read_text())
    log.update(first_index=96, per_role=96)
    stamp = json.loads((D / "training.json").read_text())["fingerprint"]
    sim = digest(AGENT)
    models = {}
    for name in VARIANTS:
        models[name] = []
        for seed in INIT:
            net = Probe(name)
            net.load_state_dict(
                torch.load(DEST / f"{name}_{seed}.pt", weights_only=True)
            )
            models[name].append(net.eval())
    params = np.load(PATH)
    for c in ROLES:
        errors = []
        for s in TEST[96:192]:
            d = load(D / "paired" / stamp / f"{c}-{s}.gz")
            if (d["agent"], d["policy"], d["role"], d["seed"]) != (sim, stamp, c, s):
                raise ValueError("Unexpected data")
            rows = list(examples(d))
            y = torch.stack([r[-1] for r in rows]).numpy()
            x = np.stack(
                [
                    projection(p, p["selected"])
                    for p in d["path"]
                    if p["type"] == 10 and p["seen"] < len(d["trace"])
                ]
            )
            if len(x) != len(y):
                raise ValueError("Mismatched horizons")
            row = {
                "constant": np.square(params[c + "_base"] - y).mean(0),
                "afterstate": np.square(predict(x, params[c]) - y).mean(0),
            }
            for name, group in models.items():
                # Average the losses of the three fits, not the predictions.
                row[name] = np.mean(
                    [
                        np.square(m(rows)[0].sigmoid().numpy() - y).mean(0)
                        for m in group
                    ],
                    axis=0,
                )
            errors.append(row)
        means = {k: np.stack([r[k] for r in errors]) for k in errors[0]}
        out = {
            k: {
                "mean": float(e.mean()),
                "events": dict(zip(TARGETS, e.mean(0).tolist(), strict=True)),
            }
            for k, e in means.items()
        }
        out["transformer_minus_mlp"] = difference(
            means["transformer"].mean(1), means["mlp_pool"].mean(1)
        )
        log[c] = out
        print(c, {k: row.get("mean", row) for k, row in out.items()}, flush=True)
    (ROOT / "capacity.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
