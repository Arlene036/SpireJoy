"""Post-fit distribution audit. Interventions never change the deployed advisor."""

import argparse
from collections import defaultdict
from itertools import combinations

import numpy as np

import horizon_choices
import tandem_probe
from axis_rollout import OPENINGS
from joy16_audit import weights as base
from joy16_temperature import MODES, TRIAL, N, summarize
from joy17_eval import ALL, ROOT, actors
from junction_data import write
from relay_cache import model_for, paths
from span_data import unpack
from v9_collect import ROLES, digest
from weave_checks import context


def weights(label):
    if label == "rules":
        return actors("joy17")
    return actors(label) if label in ALL else base(label)


def menus():
    labels = {
        "rules": "Joy17",
        "win17": "纯胜负 + 熵",
        "joy16": "Joy16",
        "binary": "纯胜负",
        "instinct": "原版 Instinct",
        "parent": "训练起点",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in labels}, labels=labels
    )
    write(
        ROOT / "context.json",
        {
            k: context(k, get_weights=weights)
            for k in ("rules", "win17", "joy16", "binary")
        },
    )
    tandem_probe.main(ROOT, weights)


def samples():
    result = defaultdict(list)
    for role in ROLES:
        for s in OPENINGS[:N]:
            f = paths("binary", role, s)[1]
            with np.load(f, allow_pickle=False) as data:
                route = data["route"]
            for k, row in zip(
                route, unpack(f, np.zeros(len(route)), np.ones(len(route))), strict=True
            ):
                if len(row["z"]) >= 2:
                    row["route"] = int(k)
                    result[int(k)].append(row)
    return result


def distribution():
    import torch

    from loom_batches import collate
    from loom_net import forward

    torch.set_num_threads(2)
    data = samples()
    model = model_for("binary")
    versions = {}
    stats = {}
    top = defaultdict(dict)
    with torch.no_grad():
        for label in ("parent", *ALL):
            if label != "parent":
                files = actors(label)
                versions[label] = list(map(digest, files))
                p = files[-1].parent / "joint.pt"
                model.load_state_dict(
                    torch.load(p, map_location="cpu", weights_only=True)["model"]
                )
            stats[label] = {}
            for k, items in data.items():
                collection = defaultdict(list)
                items.sort(key=lambda r: len(r["x"]))
                for i in range(0, len(items), 48):
                    b = collate(items[i : i + 48], None)
                    z, _ = forward(model, b)
                    if label == "parent" and (z - b["z"]).abs().max() > 0.003:
                        raise ValueError("unreconstructed parent")
                    temp = b["temp"].double().numpy()[:, None]
                    raw = z.double().numpy() * temp
                    legal = b["legal"].sum(1).numpy()
                    collection["first"].append(raw.argmax(1))
                    for name, t in [
                        ("unit", 1.0),
                        ("trial", TRIAL[k]),
                        ("sampling", temp),
                    ]:
                        collection[name].append(summarize(raw, legal, t))
                stop = MODES[k]
                top[stop][label] = np.concatenate(collection.pop("first"))
                stats[label][stop] = {}
                for mode, parts in collection.items():
                    x = np.concatenate(parts)
                    stats[label][stop][mode] = {
                        "rows": len(x),
                        "actions": int(x[:, 0].sum()),
                        "extreme": int(x[:, 2].sum()),
                        "rounded_four": int(x[:, 3].sum()),
                        "below_one": int(x[:, 4].sum()),
                        "entropy": float(x[:, 5].mean()),
                        "tv": float(x[:, 6].mean()),
                    }
    change = {
        mode: {a + "_" + b: int((x[a] != x[b]).sum()) for a, b in combinations(ALL, 2)}
        for mode, x in top.items()
    }
    write(
        ROOT / "temperature.json",
        {
            "first_per_role": N,
            "trial": dict(zip(MODES, TRIAL, strict=True)),
            "stats": stats,
            "changed": change,
            "actors": versions,
        },
    )
    print(change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["menus", "distribution"])
    {"menus": menus, "distribution": distribution}[parser.parse_args().mode]()
