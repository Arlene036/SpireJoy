"""Frozen event predictions on the next 64 seeds after the initial 32-run diagnosis."""

import json

import numpy as np
import torch

from v2_env import ROLES, load
from v2_train import digest
from v4_audit import labels
from v4_data import TEST, D
from v4_forecast import PATH, predict, projection
from v4_signal import TARGETS
from v4_train import fingerprint, restore, sample


@torch.inference_mode()
def report():
    torch.set_num_threads(1)
    model = restore()
    stamp = fingerprint(model)
    params = np.load(PATH)
    out = {"policy": stamp, "forecast": digest(PATH), "first_index": 32, "per_role": 64}
    for c in ROLES:
        rows = []
        for s in TEST[32:96]:
            d = load(D / "paired" / stamp / f"{c}-{s}.gz")
            if d["policy"] != stamp or (d["role"], d["seed"]) != (c, s):
                raise ValueError("Wrong policy or panel")
            game = []
            for j, y in labels(d):
                p = d["path"][j]
                a = p["selected"]
                old = model(sample(d, j))[-1][a].sigmoid().numpy()
                new = predict(projection(p, a), params[c])
                game.append(np.square(np.array([params[c + "_base"], old, new]) - y))
            if not game:
                raise ValueError("No eligible choices")
            rows.append(np.mean(game, axis=0))
        errors = np.array(rows)
        avg = errors.mean(0)
        # Resample seeds, not highly correlated choices within a run.
        rng = np.random.default_rng(472919)
        delta = errors[:, 2] - errors[:, 1]
        ci = np.quantile(
            delta[rng.integers(len(rows), size=(5000, len(rows)))].mean(1),
            [0.025, 0.975],
            axis=0,
        )
        out[c] = {
            "penalty": float(params[c + "_penalty"]),
            "mse": {
                name: {
                    "constant": avg[0, i],
                    "v4": avg[1, i],
                    "forecast": avg[2, i],
                    "delta_vs_v4_95": ci[:, i].tolist(),
                }
                for i, name in enumerate(TARGETS)
            },
        }
        print(c, avg.mean(1), avg[:, 2:6], flush=True)
    (D / "forecast.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    report()
