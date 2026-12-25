"""Did identical second menus move toward higher returns or toward graph neighbors?

In-sample diagnostic. Each choice is scored on its saved greedy continuation
with the initial towers frozen. No new trajectory or policy update is made.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_probe import network
from g15_probe import choices
from g21_batches import pack
from g21_collect import BASE, ROLES, ROOT, TRAIN, write
from g22_reward import SCORES, scores
from g24_data import groups, validate
from g24_run import ACTORS, OUT, relation
from g24_sample import DATA
from v9_data import decode


def collect():
    validate()
    reg = graph()
    links = defaultdict(set)
    for k, v in reg["sources"].items():
        for n in set().union(*v):
            links[k].add(n)
            links[n].add(k)

    def lookup(o):
        return reg["targets"].get(str(o[1])) if o[0] == 17 else None

    ref = json.loads((OUT / "returns.json").read_text())
    table = json.loads(SCORES.read_text())
    menu, outcome, items = {}, {}, []
    for h in ROLES:
        for s in TRAIN:
            file = DATA / f"{h}-{s}.gz"
            receipts = ref[file.stem]
            for root, a, _, ds, sub in groups(file):
                src = lookup(root[2][a])
                for d, (p, y, _) in sub.items():
                    _, ys = receipts[str(root[-1])][a][2][str(d)]
                    key = (file.stem, p[-1])
                    menu[key] = (y[1], p[2], p[0])
                    connected = {
                        j
                        for j, o in enumerate(p[2])
                        if src
                        and src in y[1]
                        and lookup(o) != src
                        and lookup(o) in links[src]
                    }
                    outlet = (
                        "shared"
                        if ds[0] == ds[1]
                        else ("guide" if ds[1] == d else "random")
                    )
                    outcome[key] = (h, outlet, connected, p[3], scores(ys, table[h]))
            for r in decode(file.with_suffix(".tail")):
                items.append(
                    {
                        "key": file.stem,
                        "route": 0,
                        "adv": 0.0,
                        "weight": 0.0,
                        "raw": r,
                        "bias": np.zeros_like(r["logits"]),
                    }
                )
    observed = {(r["key"], r["raw"]["index"]): r["raw"]["logits"] for r in items}
    batches = pack(network(BASE)[0], items, menu)
    keys = []
    for b in batches:
        keys.extend(b["ids"])
        b["ids"] = list(range(len(keys) - len(b["ids"]), len(keys)))
    if (
        not len(items) == len(keys) == len(set(keys))
        or not set(keys) == observed.keys() == outcome.keys()
    ):
        raise ValueError("mixed or incomplete menus")
    return (batches, keys), [observed[k] for k in keys], [outcome[k] for k in keys]


def summarize(records, predictions):
    groups = defaultdict(lambda: defaultdict(list))
    for i, (hero, bucket, partners, old, values) in enumerate(records):
        if predictions["parent"][i].argmax() != old:
            raise ValueError("factual choice mismatch")
        for panel in ("all", hero):
            for category in (bucket, "any"):
                for name, z in predictions.items():
                    a = int(z[i].argmax())
                    if len(z[i]) != len(values):
                        raise ValueError("wrong action mask")
                    groups[panel, category][name].append(
                        [
                            int(a != old),
                            int(bool(partners)),
                            int(a in partners),
                            *values[a],
                        ]
                    )
    out = defaultdict(dict)
    for (panel, category), entries in groups.items():
        totals = {}
        for name, rows in entries.items():
            n, m, linked, wins, reward, utility = np.sum(rows, axis=0)
            totals[name] = {
                "menus": len(rows),
                "changed": int(n),
                "opportunities": int(m),
                "linked": int(linked),
                "wins": int(wins),
                "mean_reward": float(reward / len(rows)),
                "mean_utility": float(utility / len(rows)),
            }
        out[panel][category] = totals
    return out


def main():
    import torch

    torch.set_num_threads(2)
    pair, observed, records = collect()
    predictions = {}
    for k in ["parent", "guide", "win", "random", "off", "randomOff", "winOff"]:
        name = k.removesuffix("Off")
        spec = (
            json.loads((ROOT / BASE / "relation.json").read_text())
            if k == "parent"
            else relation(name)
        )
        if k != name:
            spec = {**spec, "scale": 0.0, "gain": 0.0, "lambda": 0.0}
        predictions[k] = choices(
            pair, name, ["full"], actors={**ACTORS, "parent": BASE}, relation=spec
        )["full"]
    err = max(
        float(np.max(np.abs(a - b)))
        for a, b in zip(observed, predictions["parent"], strict=True)
    )
    if err > 0.003:
        raise ValueError("greedy replay mismatch")
    result = summarize(records, predictions)
    write(Path("results/graph24-learning.json"), {"max_error": err, "panels": result})


if __name__ == "__main__":
    main()
