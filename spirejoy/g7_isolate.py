"""Hold every visible tensor constant. Change only the graph-side deck."""

from pathlib import Path

import numpy as np

from g6_probe import complete, conditional
from g7_high import HIGH
from g7_probe import network, prepare, scores
from kg_monitor import contexts
from kg_panel import fixed
from kg_run import ROLES, write

DEST = Path("results/graph7-isolate.json")


def main():
    import torch

    torch.set_num_threads(2)
    meta, indices, pairs = contexts()
    rows = list(fixed())
    k = np.stack([v for _, v in meta])
    full = complete(rows, indices, pairs, k)
    for h in ROLES:
        for i, j, _, _ in pairs[h]:
            meta[j] = meta[i]
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(full, meta, strict=True)
    ]
    clean = prepare(meta, menus, False)
    rotated = prepare(meta, menus, True)
    result = {}
    for name, label, gain, view in [
        ("bare", "embed7", 0, clean),
        ("unit", "embed7", 1, clean),
        ("active", "embed7", 2, clean),
        ("double", "embed7", 4, clean),
        ("misplaced", "embed7", 2, rotated),
        ("fixed", HIGH, 4, clean),
        ("rotate", "noise7", 2, rotated),
    ]:
        net, w = network(label)
        x = np.stack(scores(view, net, w, gain))
        best = x.argmax(1)
        cell = result[name] = {}
        for h in ROLES:
            a, b, u, v = np.asarray(pairs[h]).T
            if not gain and not np.allclose(x[a], x[b], atol=1e-4, rtol=0):
                raise ValueError("policy changed when disabled")
            # Require separation from floating point noise even for a tie.
            m = x[a, u] - x[a, v] - x[b, u] + x[b, v]
            cell[h] = {
                **conditional(x, pairs[h]),
                "positive": int((m > 1e-4).sum()),
                "negative": int((m < -1e-4).sum()),
                "changed": int((best[a] != best[b]).sum()),
                "reversed": int(((best[a] == v) & (best[b] == u)).sum()),
            }
        print(name, cell, flush=True)
    write(DEST, result)


if __name__ == "__main__":
    main()
