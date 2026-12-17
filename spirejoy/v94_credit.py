"""Measure direct terminal credit before PPO normalization, for diagnostics only."""

import json
from collections import defaultdict

import numpy as np

from v9_collect import ROOT, read
from v9_data import load_parent
from v9_train import restore, targets
from v91_collect import SOURCE
from v94_run import OUT, training_grid


def audit():
    import torch

    torch.set_num_threads(1)
    model, _ = restore(SOURCE)
    calibration = json.loads((ROOT / "calibration.json").read_text())
    records = defaultdict(list)
    checked = {"build": 0, "combat": 0}
    for task in training_grid():
        role, _, path = task
        states, rows, episodes, _ = load_parent(task, calibration)
        build = states["tower"] == 0
        old, a = targets(model, states, episodes)
        new, b = targets(model, states, episodes, lam=1.0)
        if not np.array_equal(old[~build], new[~build]) or not np.array_equal(
            a[~build], b[~build]
        ):
            raise ValueError("combat changed")
        for start, end, w, j, _ in episodes:
            received = new[start:end][build[start:end]]
            if not np.allclose(received, [w, j], rtol=0, atol=1e-10):
                raise ValueError("incomplete terminal credit")
        checked["build"] += int(build.sum())
        checked["combat"] += int((~build).sum())
        future = np.cumsum(build[: episodes[0][1]][::-1])[::-1] - 1
        for act, _, _, _, i in read(path)[0]["picks"]:
            if not build[i] or rows[i]["dtype"] != 10:
                raise ValueError("expected reward menu")
            before, after = np.stack([a[i], b[i]]) @ np.array([0.2, 0.8])
            records[role, act].append(
                [
                    future[i],
                    0.97 ** int(future[i]),
                    before * after < 0,
                    abs(before - after),
                ]
            )
    report = {"checked": checked, "natural_reward_menus": {}}
    for (role, act), items in sorted(records.items()):
        n, k, flip, diff = np.asarray(items).T
        report["natural_reward_menus"].setdefault(role, {})[act] = {
            "menus": len(items),
            "median_remaining_build_decisions": float(np.median(n)),
            "median_direct_weight_at_097": float(np.median(k)),
            "unscaled_advantage_sign_changes": int(flip.sum()),
            "mean_absolute_change": float(diff.mean()),
        }
    return report


if __name__ == "__main__":
    result = audit()
    (OUT / "credit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
