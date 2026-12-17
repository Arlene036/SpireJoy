"""How much of a change in menu logits can one uniform rescaling explain?"""

import gzip
import json

import numpy as np
import torch

from v8_fork import TEST, path
from v8_fork_replay import screens
from v8_model import pack, read_policy
from v9_collect import ROLES, weights
from v98_run import CONTROL, MODEL, OUT


def measure(pairs):
    centered = []
    for pair in pairs:
        z = np.asarray(pair, dtype=np.float64)
        if z.ndim != 2 or z.shape[0] != 2 or not np.isfinite(z).all() or not z.shape[1]:
            raise ValueError("expected two finite menus of identical support")
        centered.append(z - z.mean(axis=1, keepdims=True))
    x, y = np.concatenate(centered, axis=1)
    if x @ x == 0:
        raise ValueError("reference menus have no spread")
    a = float((x @ y) / (x @ x))
    diff = y - x
    residual = y - a * x
    return {
        "menus": len(centered),
        "actions": x.size,
        "scale": a,
        "delta_rms": float(np.sqrt(np.mean(diff**2))),
        "residual_rms": float(np.sqrt(np.mean(residual**2))),
        "scale_share_of_squared_change": 1 - float(residual @ residual / (diff @ diff))
        if diff @ diff
        else None,
        "lead_changes": sum(int(t[0].argmax() != t[1].argmax()) for t in centered),
    }


@torch.no_grad()
def run(before=CONTROL, after=MODEL, root=OUT, label="V9.8"):
    nets = [read_policy(weights(m)[0])[0].eval() for m in (before, after)]
    report = {}
    for role in ROLES:
        rows, pairs = [], []
        for seed in TEST:
            f = path("fork", role, seed)
            with gzip.open(f) as g:
                rows.extend(screens(f.with_suffix(".screens.gz"), json.load(g)))
        rows.sort(key=lambda r: r["n_tok"])
        for i in range(0, len(rows), 24):
            part = rows[i : i + 24]
            b = pack(part)
            z = torch.stack([net.policy(b) for net in nets]).numpy()
            for j, r in enumerate(part):
                pairs.append(z[:, j, : r["n_classes"]])
        report[role] = measure(pairs)
        summary = json.loads((root / "menus.json").read_text())[role]["policies"]
        if (report[role]["menus"], report[role]["lead_changes"]) != (
            summary[label]["menus"],
            summary[label]["changed"],
        ):
            raise ValueError("inconsistent reference menus")
    (root / "scale.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
