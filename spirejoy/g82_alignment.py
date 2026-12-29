"""Does the network agree with graph priorities without the inference bias?

Equal-weight graph leaders versus remaining cards. Skip never participates.
Score every checkpoint on identical menus and separate the graph's associations
with two-stream returns from its effect on the sampled policy.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g81_alignment import agreement, leaders, mass, score
from g82_play import BASE, KEYS, home
from joyrm.continuation82 import consecutive
from v8_collect import digest


def reward_pairs():
    from g82_play import PRE, STEPS

    path = BASE / "full/train.jsonl"
    batches = list(map(json.loads, path.read_text().splitlines()))
    if len(batches) != STEPS:
        raise ValueError("training incomplete")
    sums = {
        h: {t: Counter() for t in ("consecutive", "engine", "local")} for h in HEROES
    }
    for batch in batches[PRE:]:
        for r in batch["outcomes"]:
            v = np.reshape(r["values"], (2, r["options"], 6)).copy()
            v[:, :, 2] = [[consecutive(a[5], a[0]) for a in group] for group in v]
            for j, k in ((2, "consecutive"), (3, "engine"), (5, "local")):
                sums[r["hero"]][k].update(agreement(v, j))
    return {"history": digest(path), "heroes": sums}


def main():
    import torch

    from g82_gate import panel, predict
    from g82_train import SAVES, read_net

    torch.set_num_threads(1)
    source = Path("results/graph82-panel.json")
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(source),
        "heroes": {},
        "sources": {},
    }
    out["training_pairs"] = reward_pairs()
    for h in HEROES:
        data = panel(h)
        masks = [leaders(r["bias"], r["take"]) for r, _ in data]
        points = [score(r) for r, _ in data]
        cohorts = {}
        for arm in KEYS:
            cohorts[arm] = {}
            for step in SAVES:
                root = home(arm) / f"step{step}"
                out["sources"][arm + str(step)] = digest(root / "scratch.pt")
                net = read_net(root)
                net.edges.zero_()
                p = predict(net, data)
                cohorts[arm][step] = np.array(
                    [mass(t, r, v) for (t, r), v in zip(masks, p, strict=True)]
                )
        if any(
            not np.allclose(w[0], cohorts["full"][0], rtol=0, atol=1e-6)
            for w in cohorts.values()
        ):
            raise ValueError("unmatched initialization")
        out["heroes"][h] = {
            "n": len(data),
            "rollouts": {k: paired([z[k] for z in points]) for k in points[0]},
            "alignment": {
                arm: {str(i): paired(v) for i, v in xs.items()}
                for arm, xs in cohorts.items()
            },
            "vs_bare": {
                str(i): paired(cohorts["full"][i] - cohorts["bare"][i]) for i in SAVES
            },
        }
    Path("results/graph82-alignment.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
