"""Reconstruct paired choices on unseen roots for offline inspection."""

import json
from pathlib import Path

import numpy as np

from delta_audit import grids
from delta_collect import FRESH, ROOT, verify
from delta_data import returns
from delta_trial import POLICIES, weights
from pulse_reward import Pulse
from switch_review import describe, display_menu
from v9_collect import ROLES, digest, read


def render(items):
    payload = json.dumps(
        items, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return (
        Path("delta_forks.html")
        .read_text()
        .replace("__DATA__", payload.replace("<", r"\u003c"))
    )


def generate():
    import torch

    from v8_fork_replay import predict
    from v8_model import N, read_policy

    torch.set_num_threads(2)
    verify()
    meta = json.loads((ROOT / "audit.json").read_text())
    models = {}
    for k in POLICIES:
        p = weights(k)[-1]
        if digest(p) != meta["weights"][k]:
            raise ValueError("unmatched model")
        models[k] = read_policy(p)[0].eval()
    items = []
    for role in ROLES:
        rule = Pulse(role)
        count = 0
        for seed in FRESH:
            main, *rollouts = read(ROOT / "train" / f"{role}-{seed}.gz")
            floors = {i: (act, floor) for act, floor, _, _, i in main["picks"]}
            for row, grid in grids(role, seed):
                i = row["index"]
                act, floor = floors[i]
                predict(models, [row])
                deck, relics, opts = display_menu(row, N.C)
                decision = {k: row[k] for k in models}
                branches = [[None] * 4 for _ in opts]
                scores = returns(grid[:, :, :3], False)
                for g in rollouts:
                    root, _, rep, a, _ = g["fork"]
                    if root != i:
                        continue
                    record = describe(g, rule, detailed=True)
                    if (
                        record["high"] != bool(grid[rep, a, 4])
                        or branches[a][rep] is not None
                    ):
                        raise ValueError("missing comparison")
                    record["value"] = round(float(scores[rep, a]), 5)
                    branches[a][rep] = record
                    count += 1
                if any(v is None for b in branches for v in b):
                    raise ValueError("incomplete menu")
                items.append(
                    {
                        "role": role,
                        "seed": seed,
                        "act": act,
                        "floor": floor,
                        "deck": list(deck.items()),
                        "relics": relics,
                        "options": opts,
                        "pick": decision,
                        "prob": {k: row[k + "_p"] for k in models},
                        "branches": branches,
                        "mean": np.round(scores.mean(0), 5).tolist(),
                    }
                )
        if meta["roles"][role]["counts"]["branches"] != count:
            raise ValueError("wrong branch count")
    (ROOT / "forks.html").write_text(render(items))
    print("menus", len(items), "branches", sum(4 * len(x["options"]) for x in items))


if __name__ == "__main__":
    generate()
