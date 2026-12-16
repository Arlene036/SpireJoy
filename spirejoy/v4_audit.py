"""Post-training diagnostic only. No parameter updates or seed selection."""

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from v2_env import ROLES, load
from v2_signal import V, opt
from v4_data import FORK, TEST, TRAIN, D
from v4_net import EXTRA, WIDTH
from v4_signal import TARGETS, fights, later
from v4_train import BATCH, fingerprint, restore, sample


def options(p):
    return [
        V[opt(p, i)][1] if k == 17 else f"other_{k}" for i, k in enumerate(p["kinds"])
    ]


def counts(ds, split_only=False):
    offers = Counter()
    takes = Counter()
    floors = defaultdict(list)
    for d in ds:
        for p in d["path"]:
            if p["type"] != 10 or split_only and not p.get("saved"):
                continue
            names = options(p)
            offers.update(set(names))
            chosen = names if split_only else [names[p["selected"]]]
            takes.update(chosen)
            for k in chosen:
                floors[k].append(p["floor"])
    return {
        k: {
            "taken": takes[k],
            "offered": offers[k],
            "before_floor_17": sum(f < 17 for f in floors[k]),
        }
        for k in sorted(offers)
    }


def labels(d):
    timeline = fights(d)
    for j, p in enumerate(d["path"]):
        z = later(timeline, p["seen"])
        if p["type"] == 10 and z is not None:
            yield j, z


@torch.inference_mode()
def diagnostic(model, train, group):
    reference = np.mean([z for d in train for _, z in labels(d)], axis=0)
    observed = []
    predicted = []
    changed = Counter()
    for d in group:
        for j, z in labels(d):
            p = d["path"][j]
            item = sample(d, j)
            scores, *_, event_logits = model(item)
            if not torch.allclose(scores, torch.tensor(p["new"]), atol=1e-5):
                raise ValueError("Saved policy differs")
            a = p["selected"]
            observed.append(z)
            predicted.append(event_logits[a].sigmoid().numpy())
            changed["vs_instinct"] += int(a != p["teacher"])
            for name, n in [
                ("without_products", WIDTH**2),
                ("without_new_features", EXTRA),
            ]:
                x = item[0].clone()
                x[:, -n:] = 0
                changed[name] += int(a != int(model((x, *item[1:]))[0].argmax()))
    y, pred = np.array(observed), np.array(predicted)
    return {
        "screens": len(y),
        "top1_changes": dict(changed),
        "forecast_mse": {
            name: {
                "mean": float(y[:, i].mean()),
                "predicted": float(pred[:, i].mean()),
                "v4": float(np.square(y[:, i] - pred[:, i]).mean()),
                "constant": float(np.square(y[:, i] - reference[i]).mean()),
            }
            for i, name in enumerate(TARGETS)
        },
    }


def audit(n=32):
    torch.set_num_threads(1)
    model = restore()
    meta = json.loads((D / "training.json").read_text())
    assert meta["fingerprint"] == fingerprint(model)
    result = {"policy": fingerprint(model), "per_role": n}
    for c in ROLES:
        train = [
            load(D / "train" / meta["ppo"][i // BATCH]["producer"] / f"{c}-{s}.gz")
            for i, s in enumerate(TRAIN)
        ]
        base = (load(D / "fork" / f"{c}-{s}.gz") for s in FORK)
        group = (
            load(D / "paired" / fingerprint(model) / f"{c}-{s}.gz") for s in TEST[:n]
        )
        result[c] = {
            "training_rewards": counts(train),
            "warm_fork_screens": counts(base, True),
            "held_out": diagnostic(model, train, group),
        }
        print(c, result[c]["held_out"], flush=True)
    (D / f"audit-{n}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    audit()
