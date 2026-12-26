"""A kill opportunity is defined in one rollout and verified on the other one."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g45_fixed import infer
from g45_train import FIGHT, dataset


def probe(rows, pred):
    seen = 0
    danger = 0
    opp = 0
    pref = 0
    grid = defaultdict(list)
    for r, z in zip(rows, pred, strict=True):
        future = np.asarray(r["returns"])
        immediate = future[0, :, 5]
        if immediate.min() == immediate.max():
            continue
        p = prob(r["baseline"].astype(float))
        q = prob(z)
        seen += 1
        exposed = r["cont"][:, 39].max() > 0
        danger += int(exposed)
        confirm = future[1, :, 5]
        win = future[1, :, 0]
        y = np.array([p @ confirm, q @ confirm, (q - p) @ confirm, (q - p) @ win])
        grid[r["case"]].append(y)
        if exposed:
            opp += int(p.argmax() != q.argmax())
            pref += int(immediate[q.argmax()] < immediate[p.argmax()])
    return {
        "n": seen,
        "threat": danger,
        "changed_in_threat": opp,
        "missed_first_stream": pref,
        "roots": len(grid),
        "mean_by_root": [
            interval([np.mean(x, 0)[j] for x in grid.values()]) for j in range(4)
        ],
    }


def main():
    data, _ = dataset("panel", "turn")
    result = {}
    for hero in HEROES:
        rows = [x for x in data if x["hero"] == hero]
        result[hero] = {k: probe(rows, infer(rows, k)) for k in FIGHT}
        print(hero, result[hero]["tactical"], flush=True)
    Path("results/graph45-finish.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
